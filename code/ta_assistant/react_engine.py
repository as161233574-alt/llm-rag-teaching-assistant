from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .chat_service import ChatService, ReplyOptions
    from .llm import GenerateParams

_logger = logging.getLogger(__name__)

MAX_STEPS = 3

# 检测模型输出的模板/元指令文本（而非真正回答）
_GARBAGE_PATTERNS = (
    "在此写出",
    "你的完整回答",
    "不要只写",
    "请在此处",
    "在这里写出",
    "填写你的",
    "在此输入",
    "写出你的回答",
    "请写出完整",
)


def _is_garbage_output(text: str) -> bool:
    """检测输出是否是模板/元指令文本而非有效回答。"""
    text = (text or "").strip()
    if len(text) < 8:
        return True
    return any(p in text for p in _GARBAGE_PATTERNS)


# ReAct 系统提示词（中文）
REACT_SYSTEM_PROMPT = """你是一个智能体助教，使用 ReAct 推理框架逐步解决问题。

每轮你必须按以下格式输出（严格遵守）：
Thought: <你的推理过程>
Action: <行动类型>[<行动参数>]

可用行动：
- Search[查询关键词]：在本地知识库中搜索相关资料
- Verify[待验证的陈述]：验证某个陈述是否有资料支撑
- Answer[done]：当你有足够信息可以回答时，使用此行动结束推理

规则：
1. 每次只能有一个 Action
2. 当 Action 是 Answer 时，推理结束，系统会要求你给出完整回答
3. 如果搜索结果不够，可以换关键词重新搜索
4. 如果你已经知道答案不需要搜索，可以直接使用 Answer[done]
"""

# 解析 Action 的正则：匹配 Action: Type[param]
_ACTION_RE = re.compile(r"Action\s*:\s*(\w+)\[([^\]]*)\]", re.IGNORECASE)
# Answer 专用正则：贪婪捕获方括号内全部内容（允许含 ] 以外的任意字符，最后一个 ] 结束）
_ANSWER_RE = re.compile(r"Action\s*:\s*Answer\s*\[(.+)\]\s*$", re.IGNORECASE | re.DOTALL)
# 检测 Action 行是否已闭合（无需完整解析，仅判断是否可以提前截断）
_ACTION_CLOSED_RE = re.compile(r"Action\s*:\s*\w+\[[^\]]*\]", re.IGNORECASE)


class ReactEngine:
    """ReAct 循环推理引擎，由 ChatService 在启用 enable_react 时调用。"""

    def __init__(self, service: "ChatService") -> None:
        self._service = service

    def run(
        self,
        conversation_id: str,
        query: str,
        options: "ReplyOptions",
        params: "GenerateParams | None",
    ) -> Iterable[str]:
        """
        运行 ReAct 循环，流式 yield 最终 Answer 的 token。

        Thought/Action/Observation 阶段不向调用方 yield，
        只有解析到 Answer 动作后才开始流式输出。
        最终 assistant 消息保存到数据库。
        """
        from .llm import GenerateParams as GP

        # 获取对话历史（用于构造初始消息列表）
        recent = self._service._repo.list_recent_messages(
            conversation_id, limit=options.context_limit
        )
        latest_user = next((m for m in reversed(recent) if m.role == "user"), None)

        # 简单问候/短查询直接跳过 ReAct，走普通回答路径
        if self._is_trivial_query(query):
            _logger.info("检测到简单查询，跳过 ReAct 直接回答")
            yield from self._service.stream_assistant_reply(
                conversation_id=conversation_id,
                params=params or GP(max_new_tokens=1024, temperature=0.7, top_p=0.9),
                options=options,
            )
            return

        # 构造初始消息列表：系统提示 + 历史 + 当前用户问题
        messages: list[dict] = [{"role": "system", "content": REACT_SYSTEM_PROMPT}]
        for msg in recent:
            if msg.role not in {"user", "assistant"}:
                continue
            messages.append({"role": msg.role, "content": msg.content})

        # 用于累积推理过程（便于在步骤超限时构造后备提示）
        step_context: list[dict] = []
        final_answer: str | None = None

        # ReAct 步骤只需输出 Thought + Action 短行，256 tokens 足够；最终回答用用户指定的上限
        react_params = GP(max_new_tokens=256, temperature=0.7, top_p=0.9)
        answer_params = params or GP(max_new_tokens=1024, temperature=0.7, top_p=0.9)

        for step in range(MAX_STEPS):
            yield f"⏳ ReAct 步骤 {step + 1}/{MAX_STEPS}..."
            # 调用 LLM 生成下一步推理（stop_after_action 在检测到 Action[...] 闭合后截断）
            llm_output = self._service._generate_once(messages, react_params, stop_after_action=True)

            # 尝试解析 Action
            parsed = self._parse_action(llm_output)

            if parsed is None:
                # LLM 没有按格式输出，调用 _force_answer 生成正式回答
                for chunk in self._force_answer(conversation_id, query, step_context, options, answer_params):
                    yield chunk
                    final_answer = (final_answer or "") + chunk
                break

            action_type, action_param = parsed

            if action_type.lower() == "answer":
                for chunk in self._force_answer(conversation_id, query, step_context, options, answer_params):
                    yield chunk
                    final_answer = (final_answer or "") + chunk
                break

            # 执行行动，获取 Observation
            observation, hits = self._execute_action(action_type, action_param, options)

            # 将本轮 Thought+Action 追加到 step_context（记录）
            step_context.append(
                {
                    "step": step + 1,
                    "llm_output": llm_output,
                    "action_type": action_type,
                    "action_param": action_param,
                    "observation": observation,
                    "_hits": hits,
                }
            )

            # 将本轮输出（含 Observation 填充）追加回消息，供下轮使用
            # assistant 部分：LLM 输出的 Thought + Action
            assistant_turn = llm_output.rstrip()
            # 追加 Observation（系统填入）
            observation_turn = f"Observation: {observation}"
            messages.append({"role": "assistant", "content": assistant_turn})
            messages.append({"role": "user", "content": observation_turn})

        # 步骤耗尽仍未得到 Answer，则用积累的上下文做一次强制收尾
        if final_answer is None:
            collected = ""
            for chunk in self._force_answer(conversation_id, query, step_context, options, answer_params):
                collected += chunk
            final_answer = collected

        # 先保存 assistant 消息到数据库，再 yield
        # （避免调用方提前关闭生成器时丢失消息和来源记录）
        assistant_msg = self._service._repo.add_message(
            conversation_id, "assistant", final_answer
        )

        # 收集 ReAct 各步骤检索到的 sources，写入数据库供前端展示引用
        sources: list[dict] = []
        label_index = 1
        for ctx in step_context:
            hits = ctx.get("_hits", [])
            for hit in hits:
                label = f"S{label_index}"
                label_index += 1
                sources.append({
                    "citation_label": label,
                    "source_type": "document_chunk",
                    "document_id": hit.document.id if hit.document else None,
                    "chunk_id": hit.chunk.id,
                    "title": hit.document.title if hit.document else "未知文档",
                    "snippet": hit.chunk.content[:200] if hit.chunk.content else "",
                    "score": hit.score,
                    "metadata": hit.chunk.metadata,
                })
        # ReAct 步骤检索到的来源相关度不够时，降级到联网搜索补充
        used_web = False
        web_hit_count = 0
        top_score = max(
            (ctx.get("_hits", [None])[0].score if ctx.get("_hits") else 0.0 for ctx in step_context),
            default=0.0,
        )
        if top_score < options.web_fallback_min_score and options.enable_web_search:
            fallback = self._service._prepare_retrieval(query, options)
            if fallback.sources:
                sources = fallback.sources
            used_web = fallback.used_web
            web_hit_count = len(fallback.web_results)

        if sources:
            self._service._repo.add_sources(
                conversation_id=conversation_id,
                message_id=assistant_msg.id,
                items=sources,
            )

        # 记录检索日志
        self._service._repo.add_retrieval_log(
            conversation_id=conversation_id,
            user_message_id=latest_user.id if latest_user is not None else None,
            assistant_message_id=assistant_msg.id,
            query_text=query,
            response_mode=options.response_mode,
            local_hit_count=sum(len(ctx.get("_hits", [])) for ctx in step_context),
            web_hit_count=web_hit_count,
            used_web=used_web,
            payload={
                "mode": "react",
                "steps": len(step_context),
                "step_context": [
                    {
                        "step": ctx["step"],
                        "action_type": ctx["action_type"],
                        "action_param": ctx["action_param"],
                    }
                    for ctx in step_context
                ],
            },
        )

        # 最后 yield，确保数据库写入已完成
        yield final_answer

    @staticmethod
    def _is_trivial_query(query: str) -> bool:
        """简单问候/短句跳过 ReAct，直接回答，节约推理开销。"""
        q = (query or "").strip()
        if len(q) < 8:
            return True
        greetings = ("你好", "您好", "嗨", "在吗", "在不在", "谢谢", "感谢", "再见", "拜拜", "hello", "hi", "hey", "thanks")
        if q.lower() in greetings:
            return True
        return False

    def _parse_action(self, text: str) -> tuple[str, str] | None:
        """
        从 LLM 输出中解析 Action 行。
        Answer 优先使用宽松正则（允许内容含 ]），其余用严格正则。
        """
        answer_match = _ANSWER_RE.search(text)
        if answer_match is not None:
            return "Answer", answer_match.group(1).rstrip()
        match = _ACTION_RE.search(text)
        if match is None:
            return None
        return match.group(1), match.group(2)

    def _execute_action(
        self,
        action_type: str,
        action_param: str,
        options: "ReplyOptions",
    ) -> tuple[str, list]:
        """
        执行行动并返回 (Observation 字符串, hits 列表)。

        - Search[query]：在知识库中搜索，格式化结果
        - Verify[statement]：同 Search，检查是否有支撑材料
        - Answer[content]：不应进入此方法（由调用方处理）
        """
        action_lower = action_type.lower()

        if action_lower in ("search", "verify"):
            query = action_param.strip()
            if not query or self._service._knowledge_base is None:
                return "知识库不可用或查询为空，无法检索。", []

            hits = self._service._knowledge_base.search(
                query,
                top_k=3,
                score_threshold=options.retrieval_score_threshold,
                strategy=options.retrieval_strategy,
            )

            if not hits:
                if action_lower == "verify":
                    return f"未找到支撑「{query}」的相关资料。", []
                return "知识库中未找到相关资料，请尝试换用其他关键词。", []

            lines: list[str] = []
            for idx, hit in enumerate(hits, start=1):
                title = hit.document.title if hit.document else "未知文档"
                score = f"{hit.score:.3f}" if hit.score is not None else "N/A"
                content = (hit.chunk.content or "").strip()
                # 截断超长内容，避免上下文膨胀
                if len(content) > 300:
                    content = content[:300] + "…"
                lines.append(f"[S{idx}] 来源：{title}（相关度 {score}）")
                lines.append(content)
                lines.append("")

            if action_lower == "verify":
                lines.insert(0, f"关于「{query}」，找到以下支撑材料：")

            return "\n".join(lines).strip(), hits

        # 未知行动类型，返回提示
        return f"未知行动类型：{action_type}，请使用 Search、Verify 或 Answer。", []

    def _force_answer(
        self,
        conversation_id: str,
        query: str,
        step_context: list[dict],
        options: "ReplyOptions",
        params: "GenerateParams",
    ) -> Iterable[str]:
        """
        将已积累的推理上下文汇总，生成最终答案。
        无检索上下文时直接回答用户问题。
        Yields intermediate text chunks for progressive output.
        """
        if step_context:
            summary_lines = [f"用户问题：{query}", "", "已检索到的相关信息："]
            for ctx in step_context:
                summary_lines.append(
                    f"（第{ctx['step']}步 {ctx['action_type']}[{ctx['action_param']}]）"
                )
                summary_lines.append(ctx.get("observation", ""))
                summary_lines.append("")
            system_content = (
                "你是本地计算机课程助教。"
                "请根据以下已检索到的信息，给出最终的、准确的回答。"
                "引用资料时使用 [S1]、[S2] 等标签。"
                "如果信息不足，请基于你自己的知识回答。"
                "直接输出回答正文，禁止输出提示语、模板文字或指令性语句。"
            )
            user_content = "\n".join(summary_lines).strip()
        else:
            system_content = (
                "你是本地计算机课程助教，掌握数据结构、算法、编程语言、数据库、框架等计算机科学知识。"
                "请直接回答用户的问题，给出详细、准确、有条理的回答。"
                "直接输出回答正文，禁止输出提示语、模板文字或指令性语句。"
            )
            user_content = query

        force_messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        result_chunks: list[str] = []
        for chunk in self._service.stream_assistant_reply(
            conversation_id=conversation_id,
            params=params,
            options=replace(options, enable_react=False),
            _save_message=False,
        ):
            result_chunks.append(chunk)
            yield chunk
        result = "".join(result_chunks).strip()

        if not result or _is_garbage_output(result):
            retry_messages = [
                {"role": "system", "content": "你是计算机课程助教，请用中文回答。直接给出答案，禁止输出\"在此写出\"等元指令。"},
                {"role": "user", "content": query},
            ]
            retry_chunks: list[str] = []
            retry_options = replace(options, enable_react=False)
            for chunk in self._service.stream_assistant_reply(
                conversation_id=conversation_id,
                params=params,
                options=retry_options,
                _save_message=False,
            ):
                retry_chunks.append(chunk)
                yield chunk
            result = "".join(retry_chunks).strip()

        if not result or _is_garbage_output(result):
            yield "抱歉，未能生成有效回答，请尝试重新提问。"
