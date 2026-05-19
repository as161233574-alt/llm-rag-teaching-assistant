from __future__ import annotations

import logging
import re
from dataclasses import replace, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

from .embeddings import LocalTextEmbedder
from .knowledge_base import KnowledgeBaseService, RetrievedChunk, RetrievalStrategy
from .llm import GenerateParams, MiniMaxChat, QwenLocalChat
from .ocr import MiniMaxVision, OcrParams, PaddleOcrVl, TesseractOcr
from .query_rewrite import RuleBasedQueryRewriter
from .repository import Repository
from .web_search import DdgsWebSearch, WebSearchResult

_logger = logging.getLogger(__name__)


MODE_ANSWER = "answer"
MODE_HINT = "hint"

# 匹配一个完整的 OCR 段落：[OCR:xxx] 标签行 + 后续内容，直到下一个双换行为止
# 格式：[OCR:filename]\nOCR内容\n\n（段落间以 \n\n 分隔）
_OCR_BLOCK_RE = re.compile(r"\[OCR:[^\]]*\](?:[^\n]*)?\n(?:(?!\n).)*(?:\n(?!\n)(?:(?!\n).)*)*", re.DOTALL)
_OCR_TAG_RE = re.compile(r"\[OCR:[^\]]*\](?:\s*failed:[^\n]*)?\n?")
_MAX_QUERY_LEN = 512
# 选项行识别：A. / A、/ A) / (A) 等常见格式
_OPTION_RE = re.compile(r"(?<!\n)(?=[A-Da-d][.、)）])")


def _dedup_repeating_lines(text: str, max_repeat: int = 3) -> str:
    """检测并截断重复行循环。

    若同一行连续出现超过 max_repeat 次，截取到第一次重复结束前的内容。
    用于处理模型陷入 repetition loop 的情况。
    """
    lines = text.splitlines()
    result: list[str] = []
    repeat_count = 1
    for i, line in enumerate(lines):
        if i > 0 and line == lines[i - 1]:
            repeat_count += 1
            if repeat_count > max_repeat:
                break  # 截断后续重复内容
        else:
            repeat_count = 1
        result.append(line)
    return "\n".join(result)


def _postprocess_ocr(text: str) -> str:
    """对 OCR 原始文本做后处理：去重复 + 选项分行 + 压缩空行 + 质量校验。

    返回清洗后的文本；若内容质量过低则返回空字符串。
    """
    text = (text or "").strip()
    if not text:
        return ""
    # 截断重复行循环（模型 repetition loop 兜底）
    text = _dedup_repeating_lines(text)
    # 在 A./B./C./D. 等选项前插入换行，保证选项各占一行
    text = _OPTION_RE.sub("\n", text)
    # 压缩连续空行为最多一个空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    # 质量校验：有效字符（汉字+字母+数字）少于 5 个视为识别失败
    valid_chars = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text)
    if len(valid_chars) < 5:
        return ""
    return text


def _extract_retrieval_query(content: str) -> str:
    """从可能含 OCR 块的用户消息中提取检索 query。

    - 若消息含用户自己输入的文字（OCR 块之外），拼接用户文字 + 完整 OCR 文本作为 query
    - 若用户只上传图片没有输入，用完整 OCR 文本作为 query
    - 无 OCR 内容时原样返回
    """
    content = (content or "").strip()
    if not content or "[OCR:" not in content:
        return content
    user_text = _OCR_BLOCK_RE.sub("", content)
    user_text = _OCR_TAG_RE.sub("", user_text).strip()
    # 拼接所有 OCR 块的完整文本（去掉标签行）
    ocr_parts = []
    for match in _OCR_BLOCK_RE.finditer(content):
        ocr_body = _OCR_TAG_RE.sub("", match.group(0)).strip()
        if ocr_body:
            ocr_parts.append(ocr_body)
    ocr_full = "\n".join(ocr_parts).strip()
    if user_text and ocr_full:
        return (user_text + "\n" + ocr_full)[:_MAX_QUERY_LEN]
    return (ocr_full or user_text or content)[:_MAX_QUERY_LEN]


@dataclass(frozen=True)
class RetrievalResult:
    local_hits: list[RetrievedChunk]
    web_results: list[WebSearchResult]
    used_web: bool
    sources: list[dict]
    context_text: str
    web_summary_document_id: str | None
    top_local_score: float | None


@dataclass(frozen=True)
class AppModels:
    llm: MiniMaxChat | QwenLocalChat | None = None
    ocr: PaddleOcrVl | TesseractOcr | MiniMaxVision | None = None
    embedder: LocalTextEmbedder | None = None


@dataclass(frozen=True)
class ReplyOptions:
    response_mode: str = "answer"  # answer | hint
    context_limit: int = 20
    retrieval_top_k: int = 4
    retrieval_score_threshold: float = 0.25
    retrieval_strategy: RetrievalStrategy = "hybrid"
    rewrite_followup_queries: bool = True
    enable_web_search: bool = True
    web_max_results: int = 5
    web_fallback_min_score: float = 0.6
    enable_react: bool = True
    mmr_diversity: float = 0.5  # MMR 多样性参数，0.0=纯相关，1.0=纯多样


class ChatService:
    def __init__(
        self,
        repo: Repository,
        models: AppModels,
        *,
        knowledge_base: KnowledgeBaseService | None = None,
        web_search: DdgsWebSearch | None = None,
        query_rewriter: RuleBasedQueryRewriter | None = None,
    ):
        self._repo = repo
        self._models = models
        self._knowledge_base = knowledge_base
        self._web_search = web_search
        self._query_rewriter = query_rewriter or RuleBasedQueryRewriter()

    def create_conversation(self, title: str = "新对话") -> str:
        conv = self._repo.create_conversation(title=title)
        return conv.id

    def get_conversation(self, conversation_id: str):
        return self._repo.get_conversation(conversation_id)

    def list_conversations(self):
        return self._repo.list_conversations()

    def rename_conversation(self, conversation_id: str, title: str) -> None:
        self._repo.rename_conversation(conversation_id, title)

    def count_all_messages(self) -> int:
        return self._repo.count_all_messages()

    def get_status(self) -> dict:
        kb = self._knowledge_base
        models = self._models
        doc_count = 0
        if kb is not None:
            try:
                doc_count = len(self.list_documents())
            except Exception:
                doc_count = 0
        return {
            "ok": True,
            "llm_ready": models.llm is not None,
            "kb_ready": kb is not None,
            "ocr_ready": models.ocr is not None,
            "document_count": doc_count,
        }

    def get_stats(self) -> dict:
        convs = self.list_conversations()
        docs = self.list_documents()
        return {
            "conversation_count": len(convs),
            "document_count": len(docs),
            "message_count": self.count_all_messages(),
        }

    def clear_cache(self) -> None:
        kb = self._knowledge_base
        if kb is not None:
            cache = getattr(kb, "_cache", None)
            if cache is not None and hasattr(cache, "invalidate_all"):
                cache.invalidate_all()

    def load_messages(self, conversation_id: str):
        return self._repo.list_messages(conversation_id)

    def delete_conversation(self, conversation_id: str) -> None:
        self._repo.delete_conversation(conversation_id)

    def list_images_for_message(self, message_id: str):
        return self._repo.list_images_for_message(message_id)

    def list_sources_for_message(self, message_id: str):
        return self._repo.list_sources_for_message(message_id)

    def list_documents(self):
        if self._knowledge_base is None:
            return []
        return self._knowledge_base.list_documents()

    def ingest_knowledge_files(self, paths: list[Path]):
        if self._knowledge_base is None:
            raise RuntimeError("knowledge base is not configured")
        return self._knowledge_base.ingest_files(paths)

    def delete_document(self, document_id: str) -> None:
        if self._knowledge_base is None:
            raise RuntimeError("knowledge base is not configured")
        self._knowledge_base.delete_document(document_id)

    def rebuild_knowledge_index(self) -> None:
        if self._knowledge_base is None:
            raise RuntimeError("knowledge base is not configured")
        self._knowledge_base.rebuild_index()

    def record_retrieval_feedback(self, chunk_id: str, positive: bool) -> None:
        """外部调用：对某个检索结果 chunk 给出反馈。"""
        if self._knowledge_base is not None:
            self._knowledge_base.record_feedback(chunk_id, positive)

    def send_user_message(
        self,
        *,
        conversation_id: str,
        text: str,
        image_paths: list[Path] | None = None,
        run_ocr: bool = False,
    ) -> str:
        existing = self._repo.count_messages(conversation_id)
        is_first_message = existing == 0

        image_paths = image_paths or []
        extracted = []
        image_ids = []

        for p in image_paths:
            data = p.read_bytes()
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                w = h = None
            img = self._repo.add_image(
                conversation_id=conversation_id,
                message_id=None,
                filename=p.name,
                mime_type=None,
                data=data,
                width=w,
                height=h,
            )
            image_ids.append(img.id)

            if run_ocr and self._models.ocr is not None:
                try:
                    with Image.open(p) as im:
                        ocr_text = self._models.ocr.ocr(im, OcrParams(task="ocr"))
                    ocr_text = _postprocess_ocr(ocr_text)
                    if not ocr_text:
                        self._repo.update_image_ocr(img.id, "", "failed")
                        extracted.append(f"[OCR:{p.name}] failed: 图片识别内容过少，请确认截图清晰度")
                    else:
                        self._repo.update_image_ocr(img.id, ocr_text, "done")
                        extracted.append(f"[OCR:{p.name}]\n{ocr_text}")

                    # 将 OCR 文本入库，供后续语义检索使用
                    if ocr_text.strip() and self._knowledge_base is not None:
                        self._knowledge_base.ingest_generated_document(
                            title=f"聊天图片OCR: {p.name}",
                            text=ocr_text,
                            source_type="chat_ocr",
                            source_uri=f"chat-ocr://{conversation_id}/{img.id}",
                            metadata={
                                "filename": p.name,
                                "conversation_id": conversation_id,
                                "image_id": img.id,
                            },
                            rebuild=False,
                        )
                except Exception as e:
                    self._repo.update_image_ocr(img.id, f"OCR failed: {e}", "failed")
                    extracted.append(f"[OCR:{p.name}] failed: {e}")
            elif run_ocr:
                self._repo.update_image_ocr(img.id, "", "skipped")

        # 所有图片处理完后统一重建索引（避免 N 次重建）
        if extracted and self._knowledge_base is not None:
            try:
                self._knowledge_base.rebuild_index()
            except Exception:
                _logger.warning("rebuild_index failed after OCR ingest", exc_info=True)

        content = text.strip()
        if extracted:
            content = (content + "\n\n" if content else "") + "\n\n".join(extracted)

        msg = self._repo.add_message(conversation_id, "user", content if content else "(已上传图片)")
        if image_ids:
            self._repo.attach_images_to_message(image_ids, msg.id)

        if is_first_message:
            title_source = (content or "").strip()
            if not title_source and image_paths:
                title = "图片对话"
            else:
                title = (title_source.splitlines()[0] if title_source else "新对话").strip()
            if title:
                title = title[:32]
                self._repo.rename_conversation(conversation_id, title)
        return msg.id

    def stream_assistant_reply(
        self,
        *,
        conversation_id: str,
        params: GenerateParams | None = None,
        options: ReplyOptions | None = None,
        context_limit: int | None = None,
        # When False, skips message/source saving (used by _force_answer to let caller handle saving)
        _save_message: bool = True,
    ) -> Iterable[str]:
        options = options or ReplyOptions()
        if context_limit is not None:
            options = replace(options, context_limit=context_limit)
        recent = self._repo.list_recent_messages(conversation_id, limit=options.context_limit)
        latest_user = next((m for m in reversed(recent) if m.role == "user"), None)
        query_text = (latest_user.content if latest_user is not None else "").strip()
        retrieval_query = _extract_retrieval_query(query_text)
        rewritten_query = None
        if options.rewrite_followup_queries and query_text and self._query_rewriter is not None:
            prior_history = [m for m in recent[:-1] if m.role in {"user", "assistant"}]
            candidate = self._query_rewriter.rewrite(prior_history, query_text).strip()
            if candidate and candidate != query_text:
                rewritten_query = candidate
                retrieval_query = candidate

        if options.enable_react and self._knowledge_base is not None:
            from .react_engine import ReactEngine
            engine = ReactEngine(self)
            yield from engine.run(conversation_id, retrieval_query, options, params)
            return

        retrieval = self._prepare_retrieval(retrieval_query, options)
        messages = self._build_prompt_messages(recent, retrieval, options)

        full: list[str] = []
        try:
            for piece in self._models.llm.stream_chat(messages, params=params):
                full.append(piece)
                yield piece
        finally:
            if not _save_message:
                return
            text = "".join(full).strip()
            assistant_id: str | None = None
            if text:
                assistant = self._repo.add_message(conversation_id, "assistant", text)
                assistant_id = assistant.id
                if retrieval.sources:
                    self._repo.add_sources(
                        conversation_id=conversation_id,
                        message_id=assistant_id,
                        items=retrieval.sources,
                    )
            # 无论是否有回复内容，都记录检索日志（便于排查空回复问题）
            self._repo.add_retrieval_log(
                conversation_id=conversation_id,
                user_message_id=latest_user.id if latest_user is not None else None,
                assistant_message_id=assistant_id,
                query_text=query_text,
                response_mode=options.response_mode,
                local_hit_count=len(retrieval.local_hits),
                web_hit_count=len(retrieval.web_results),
                used_web=retrieval.used_web,
                payload={
                    "retrieval_strategy": options.retrieval_strategy,
                    "rewritten_query": rewritten_query,
                    "retrieval_query": retrieval_query,
                    "empty_reply": not bool(text),
                    "local_hits": [
                        {
                            "document_id": hit.document.id,
                            "title": hit.document.title,
                            "chunk_id": hit.chunk.id,
                            "score": hit.score,
                            "metadata": hit.chunk.metadata,
                        }
                        for hit in retrieval.local_hits
                    ],
                    "web_results": [
                        {"title": item.title, "url": item.url, "snippet": item.snippet}
                        for item in retrieval.web_results
                    ],
                    "web_summary_document_id": retrieval.web_summary_document_id,
                },
            )

    def _prepare_retrieval(self, query_text: str, options: ReplyOptions) -> RetrievalResult:
        local_hits = []
        if self._knowledge_base is not None and query_text:
            # 不设 score_threshold，拿到所有候选分后统一用 web_fallback_min_score 过滤
            local_hits = self._knowledge_base.search(
                query_text,
                top_k=options.retrieval_top_k,
                score_threshold=0.0,
                strategy=options.retrieval_strategy,
                diversity=options.mmr_diversity,
            )

        # 打招呼/纯闲聊类 query 不触发联网搜索
        _greeting_patterns = (
            r"^(hi|hello|hey|你好|您好|嗨|你好呀|您好啊|在吗|在不在|帮忙|请问)\s*$",
            r"^[\s\d.]+$",  # pure numbers/dots
        )
        is_greeting = bool(
            query_text
            and len(query_text.strip()) < 20
            and any(re.match(p, query_text.strip().lower()) for p in _greeting_patterns)
        )

        # 在本地候选中筛出超过 web_fallback_min_score 的高质量命中
        high_quality_hits = [h for h in local_hits if h.score >= options.web_fallback_min_score]
        top_local_score = local_hits[0].score if local_hits else 0.0

        # 有高质量命中 → 本地足够；命中为空且知识库存在 → 知识库为空，不触发联网
        local_enough = bool(high_quality_hits)

        used_web = False
        web_results: list[WebSearchResult] = []
        web_summary_document_id: str | None = None

        if not local_enough and options.enable_web_search and self._web_search is not None and query_text and not is_greeting:
            try:
                web_results = self._web_search.search(query_text, max_results=options.web_max_results)
            except Exception as e:
                _logger.warning("联网搜索失败，跳过: %s", e)
                web_results = []
            used_web = bool(web_results)
            # 网络搜索结果不导入知识库，仅用作上下文

        sources = []
        context_blocks = []
        label_index = 1

        # 只使用高质量命中作为来源
        for hit in high_quality_hits:
            label = f"S{label_index}"
            label_index += 1
            metadata = hit.chunk.metadata
            page_part = f" 第{metadata.get('page')}页" if metadata.get("page") else ""
            context_blocks.append(f"[{label}] 本地资料《{hit.document.title}》{page_part}\n{hit.chunk.content}")
            sources.append(
                {
                    "citation_label": label,
                    "source_type": "document_chunk",
                    "document_id": hit.document.id,
                    "chunk_id": hit.chunk.id,
                    "title": hit.document.title,
                    "snippet": hit.chunk.content,
                    "score": hit.score,
                    "metadata": metadata,
                }
            )

        for item in web_results:
            label = f"S{label_index}"
            label_index += 1
            context_blocks.append(f"[{label}] 网络来源：{item.title}\n链接：{item.url}\n摘要：{item.snippet}")
            sources.append(
                {
                    "citation_label": label,
                    "source_type": "web",
                    "url": item.url,
                    "title": item.title,
                    "snippet": item.snippet,
                    "score": None,
                    "metadata": {"query": query_text},
                }
            )

        return RetrievalResult(
            local_hits=local_hits,
            web_results=web_results,
            used_web=used_web,
            sources=sources,
            context_text="\n\n".join(context_blocks).strip(),
            web_summary_document_id=web_summary_document_id,
            top_local_score=top_local_score,
        )

    # 代码关键词：触发"关注代码逻辑"提示
    _CODE_KEYWORDS = frozenset({"def", "class", "import", "function", "代码", "程序", "bug"})
    # 解释型关键词：触发"详细解释"提示
    _EXPLAIN_KEYWORDS = frozenset({"为什么", "原因", "解释", "explain", "why"})

    def _build_prompt_messages(self, history, retrieval: RetrievalResult, options: ReplyOptions) -> list[dict]:
        if options.response_mode == MODE_HINT:
            mode_instruction = "以分步提示和思路引导为主，不要直接给出完整答案或整段最终代码，除非用户明确要求。"
        else:
            mode_instruction = "给出准确、简洁的回答；若是编程问题，优先解释关键思路与实现要点。"

        # 统计有效对话轮数（user+assistant 各算一条消息，轮数 = user 消息数）
        user_messages = [m for m in history if m.role == "user"]
        turn_count = len(user_messages)

        # 取最后一条用户消息文本，用于关键词检测
        last_user_text = user_messages[-1].content.lower() if user_messages else ""

        # 自适应附加说明（最多 1-2 句）
        adaptive_hints: list[str] = []
        if turn_count > 1:
            adaptive_hints.append("请注意前面的对话上下文，保持连贯性。")
        if any(kw in last_user_text for kw in self._CODE_KEYWORDS):
            adaptive_hints.append("重点关注代码逻辑和实现细节。")
        if any(kw in last_user_text for kw in self._EXPLAIN_KEYWORDS):
            adaptive_hints.append("请提供详细解释和推导过程。")

        adaptive_text = " ".join(adaptive_hints)

        has_context = bool(retrieval.context_text)
        if has_context:
            context_section = f"\n\n以下是检索到的参考资料，可辅助回答：\n{retrieval.context_text}"
        else:
            context_section = ""

        system_prompt = (
            "你是计算机课程助教，掌握数据结构、算法、编程语言、操作系统等计算机科学知识。\n"
            "直接回答用户问题，给出准确完整的解释。\n"
            "禁止在回答末尾添加任何免责声明、\"注意\"、\"根据规则\"、\"无法依据资料\"等废话，直接给出答案即可。\n"
            + ("回答时必须引用检索到的资料，使用 [S1]、[S2] 等编号标注来源。\n" if has_context else "")
            + f"{mode_instruction}"
            + (f" {adaptive_text}" if adaptive_text else "")
            + context_section
            + "\n\n你是一个专业的代码生成助手，输出必须严格遵守以下格式规范：\n"
            "1. 任何代码都必须使用```语言名 ```代码块包裹，必须指定准确的编程语言\n"
            "2. 代码块必须独立成行，前后各空一行\n"
            "3. 代码必须符合行业标准编码规范，缩进正确，命名规范\n"
            "4. 每个代码块必须有一个清晰的标题，格式为：**[功能描述]**\n"
            "5. 代码内部关键位置必须添加注释，注释清晰易懂\n"
            "6. 对于多文件项目，每个文件的代码必须放在独立的代码块中，并在代码块前注明文件名\n"
            "7. 普通说明文字使用自然语言，禁止使用任何代码格式\n"
            "8. 绝对禁止将代码和普通文本混合在同一行\n"
            "9. 输出结构必须为：问题分析 → 解决方案 → 代码实现 → 使用说明"
        )
        messages = [{"role": "system", "content": system_prompt}]
        for msg in history:
            if msg.role not in {"user", "assistant"}:
                continue
            messages.append({"role": msg.role, "content": msg.content})
        return messages

    def _summarize_web_results(self, query_text: str, results: list[WebSearchResult]) -> str:
        """直接拼接搜索结果，不再调用 LLM 生成摘要（避免多一次完整推理延迟）。"""
        lines = [f"查询：{query_text}", "", "搜索结果摘要："]
        for idx, item in enumerate(results, start=1):
            lines.append(f"{idx}. {item.title}")
            lines.append(f"链接：{item.url}")
            lines.append(f"摘要：{item.snippet}")
            lines.append("")
        return "\n".join(lines).strip()

    def _generate_once(self, messages: list[dict], params: GenerateParams, *, stop_after_action: bool = False) -> str:
        """调用 LLM 并收集完整响应。

        stop_after_action=True 时，检测到 Action[...] 闭合并沉淀 3 个 token
        后立即截断，缩短 ReAct 步骤等待时间。
        """
        import re as _re
        parts: list[str] = []
        stable_count = 0
        for piece in self._models.llm.stream_chat(messages, params=params):
            parts.append(piece)
            if stop_after_action:
                full = "".join(parts)
                if _re.search(r"Action\s*:\s*\w+\[[^\]]*\]", full, _re.IGNORECASE):
                    stable_count += 1
                    if stable_count >= 3:
                        break
        return "".join(parts)
