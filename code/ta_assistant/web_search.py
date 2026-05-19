from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    url: str
    snippet: str


# 默认屏蔽的域名（垃圾内容、低质量来源）
DEFAULT_BLOCKED_DOMAINS = (
    # 搜索引擎/门户（低质量来源）
    "baidu.com",
    "360.cn",
    "sina.com.cn",
    "ifeng.com",
    "yandex.com",
    "mail.ru",
    # 社交媒体
    "youtube.com",
    "twitter.com",
    "facebook.com",
    "instagram.com",
    "reddit.com",
    "tiktok.com",
    "weibo.com",
    # 垃圾/不相关域名
    "calculatorov.ru",
    "eenadu.net",
    "afkaristudio.com",
    "edureka.co",
    "jagran.com",
    "ndtv.com",
    "hindustantimes.com",
)

# 技术内容白名单（可选启用）
TECH_DOMAINS = (
    "juejin.cn",
    "csdn.net",
    "github.com",
    "stackoverflow.com",
    "cnblogs.com",
    "segmentfault.com",
    "leetcode.cn",
    "zhihu.com",
    "bilibili.com",
)


class DdgsWebSearch:
    def __init__(
        self,
        *,
        regions: tuple[str, ...] = ("cn-zh", "us-en"),
        timeout: int = 20,
        max_results: int = 5,
        backend: str = "auto",
        allowed_domains: tuple[str, ...] | None = None,
        blocked_domains: tuple[str, ...] | None = None,
    ):
        self._regions = regions
        self._timeout = timeout
        self._max_results = max_results
        self._backend = backend
        self._allowed_domains = allowed_domains
        self._blocked_domains = blocked_domains or DEFAULT_BLOCKED_DOMAINS

    def search(self, query: str, *, max_results: int | None = None, timelimit: str | None = None) -> list[WebSearchResult]:
        query = query.strip()
        if not query:
            return []

        max_results = max_results or self._max_results
        last_error: Exception | None = None
        for region in self._regions:
            try:
                from ddgs import DDGS

                raw = DDGS(timeout=self._timeout).text(
                    query,
                    region=region,
                    safesearch="moderate",
                    timelimit=timelimit,
                    max_results=max_results * 2,
                    backend=self._backend,
                )
            except Exception as exc:
                last_error = exc
                logger.warning("Web search failed for region %s: %s", region, exc)
                continue

            results: list[WebSearchResult] = []
            seen_urls: set[str] = set()
            for item in raw:
                url = (item.get("href") or item.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                parsed = urlparse(url)
                if parsed.scheme not in ("http", "https"):
                    continue

                domain = parsed.netloc.lower()
                if any(blocked in domain for blocked in self._blocked_domains):
                    continue
                if self._allowed_domains and not any(allowed in domain for allowed in self._allowed_domains):
                    continue

                title = (item.get("title") or "").strip() or url
                # 简单的质量检测：标题中不含任何查询关键词且URL是主域名则跳过
                # 这类通常是门户首页或通用页面，不是具体内容
                if query.strip():
                    query_words = set(query.lower().split())
                    title_lower = title.lower()
                    # 如果标题太短（<10字符）且URL是主域名，大概率是垃圾
                    path = parsed.path.strip("/")
                    if len(title) < 15 and not path:
                        continue
                    # 如果标题全是标点/数字也跳过
                    if not any(c.isalpha() for c in title):
                        continue

                seen_urls.add(url)
                snippet = (item.get("body") or item.get("snippet") or "").strip()
                results.append(WebSearchResult(title=title, url=url, snippet=snippet))
                if len(results) >= max_results:
                    break
            if results:
                return results

        if last_error is not None:
            raise last_error
        return []