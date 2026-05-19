from __future__ import annotations

import re
from typing import Any, Sequence


_FOLLOW_UP_PREFIX_RE = re.compile(r"^(那它|那么它|那这个|那么这个|那么|那|此外|另外|然后)")
_TOPIC_SPLIT_RE = re.compile(r"(?:的|是|有何|有什么|有哪些|为何|为什么|如何|怎么|能否|是否|适用于|复杂度|原理|特点)")
_PRONOUNS = ("它", "该算法", "该方法", "这个方法", "这种方法", "这类方法", "该结构", "该数据结构")

# 短于此字符数的查询视为追问（缺少完整主语）
_SHORT_QUERY_THRESHOLD = 14

# 疑问词：出现在分隔符前时，主题在分隔符后（如"什么是快速排序"→"快速排序"）
_QUESTION_WORDS = frozenset({"什么", "哪", "哪些", "哪个", "谁", "为何", "为什么", "怎么", "如何"})

# 动词前缀（问题开头的礼貌用语/动词短语），提取主题前先剥除
_OPENER_RE = re.compile(
    r"^(请问|请教|想问下|我想问|能说下|能解释下"
    r"|请介绍一下|请介绍|帮我介绍一下|帮我介绍|帮忙介绍一下|帮忙介绍"
    r"|介绍一下|介绍|解释一下|解释|讲解一下|讲解|说说|说明一下|说明"
    r"|详细介绍|简单介绍|简要介绍)"
)


def _message_content(item) -> str:
    if isinstance(item, dict):
        return str(item.get("content") or "")
    return str(getattr(item, "content", "") or "")


def _message_role(item) -> str:
    if isinstance(item, dict):
        return str(item.get("role") or "")
    return str(getattr(item, "role", "") or "")


class RuleBasedQueryRewriter:
    def rewrite(self, history: Sequence[Any], query: str) -> str:
        """根据对话历史推断主题，对指代不明的 query 进行改写。

        Args:
            history: 对话历史，每个元素须有 'role' 和 'content' 字段。
            query: 当前用户输入。
        """
        query = (query or "").strip()
        if not query:
            return query
        if len(query) < 5:
            return query

        topic = self._infer_topic(history)
        if not topic:
            return query

        rewritten = query
        replaced = False
        for pronoun in _PRONOUNS:
            if pronoun in rewritten:
                rewritten = rewritten.replace(pronoun, topic)
                replaced = True

        if rewritten.startswith("其"):
            rewritten = topic + rewritten[1:]
            replaced = True

        if replaced:
            # 代词替换完成后，剥除句首多余的追问前缀（如"那么它"→替换后"那么X"→"X"）
            rewritten = _FOLLOW_UP_PREFIX_RE.sub("", rewritten).strip(" ，,。；;：:")
            return rewritten

        if self._looks_follow_up(query) and topic not in rewritten:
            # query 里若有独立的具名主题（非代词），不强行拼接历史主题，避免污染
            if self._has_independent_topic(rewritten, topic):
                return query
            tail = _FOLLOW_UP_PREFIX_RE.sub("", rewritten).strip(" ，,。；;：:")
            if tail:
                return f"{topic}，{tail}"
            return topic

        return query

    def _infer_topic(self, history: Sequence[Any]) -> str:
        for item in reversed(history):
            if _message_role(item) != "user":
                continue
            content = _message_content(item).strip()
            if not content:
                continue
            topic = self._extract_topic(content)
            if topic:
                return topic
        return ""

    def _extract_topic(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        text = re.sub(r"[？?！!。；;，,：:\s]+", " ", text).strip()
        if not text:
            return ""

        # 先剥除动词前缀（"帮我介绍一下链表" → "链表"）
        text = _OPENER_RE.sub("", text).strip()
        if not text:
            return ""

        parts = _TOPIC_SPLIT_RE.split(text, maxsplit=1)
        topic = parts[0].strip()
        # 若分隔符前是疑问词（"什么是快速排序" → parts[0]="什么"），取分隔符后的部分
        if topic in _QUESTION_WORDS and len(parts) > 1:
            topic = parts[1].strip()
        if 1 < len(topic) <= 24:
            return topic

        shortened = text.split(" ", 1)[0].strip()
        return shortened[:24]

    def _has_independent_topic(self, query: str, history_topic: str) -> bool:
        """判断 query 里是否含有与历史主题不同的具名主题。

        检测策略：query 在剥除追问前缀后，若能从自身提取出一个与 history_topic
        不同的 topic（长度 > 1），则认为 query 已有独立主题，无需拼接。
        """
        candidate = self._extract_topic(query)
        if not candidate:
            return False
        # 太短的候选（≤2字）往往是复合词的前缀修饰词（如"时间复杂度"→"时间"），
        # 不足以作为独立主题，视为无主题
        if len(candidate) < 3:
            return False
        # 候选主题与历史主题明显不同（不是子串关系）
        if candidate == history_topic:
            return False
        if candidate in history_topic or history_topic in candidate:
            return False
        # 候选主题不能是代词
        if candidate in _PRONOUNS:
            return False
        return True

    def _looks_follow_up(self, query: str) -> bool:
        query = (query or "").strip()
        if not query:
            return False
        if _FOLLOW_UP_PREFIX_RE.match(query):
            return True
        return any(pronoun in query for pronoun in _PRONOUNS) or len(query) <= _SHORT_QUERY_THRESHOLD
