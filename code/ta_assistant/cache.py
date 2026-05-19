from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import OrderedDict

_logger = logging.getLogger(__name__)


class CacheManager:
    """查询结果缓存管理器。

    Redis 可用时使用 Redis；不可用时自动降级为内存 LRU 字典，
    系统其余部分无感知。
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        ttl: int = 600,
        max_memory_entries: int = 256,
    ) -> None:
        self._ttl = ttl
        self._max_memory_entries = max_memory_entries
        self._redis_client = None
        self._redis_available = False

        # 内存 LRU 降级缓存：OrderedDict，最近访问的移到末尾
        self._memory_cache: OrderedDict[str, str] = OrderedDict()
        self._mem_lock = threading.Lock()

        # 尝试连接 Redis
        try:
            import redis  # type: ignore

            pool = redis.ConnectionPool(
                host=host,
                port=port,
                db=db,
                socket_connect_timeout=2,
                socket_timeout=2,
                decode_responses=True,
            )
            client = redis.Redis(connection_pool=pool)
            # 发送 PING 验证连通性
            client.ping()
            self._redis_client = client
            self._redis_available = True
            _logger.info("Redis 缓存已启用（%s:%d db=%d）", host, port, db)
        except Exception as exc:
            _logger.warning(
                "Redis 不可用，已降级为内存 LRU 缓存（原因: %s）", exc
            )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def is_redis_available(self) -> bool:
        """返回当前是否使用 Redis 缓存。"""
        return self._redis_available

    def make_search_key(
        self,
        query: str,
        strategy: str,
        top_k: int,
        threshold: float,
    ) -> str:
        """生成 SHA-256 缓存键，避免碰撞。

        格式：``kb_search:{strategy}:{top_k}:{threshold}:{sha256(query)}``
        """
        query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()
        return f"kb_search:{strategy}:{top_k}:{threshold:.4f}:{query_hash}"

    def get_search_cache(self, key: str) -> list | None:
        """取缓存。命中返回反序列化后的列表，未命中返回 None。"""
        raw = self._get_raw(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception as exc:
            _logger.warning("缓存反序列化失败，丢弃条目（key=%s, err=%s）", key, exc)
            return None

    def set_search_cache(self, key: str, value: list) -> None:
        """将 value 序列化后存入缓存。"""
        try:
            raw = json.dumps(value, ensure_ascii=False)
        except Exception as exc:
            _logger.warning("缓存序列化失败，跳过存储（key=%s, err=%s）", key, exc)
            return
        self._set_raw(key, raw)

    def invalidate_all(self) -> None:
        """清空所有缓存（知识库重建后调用）。"""
        if self._redis_available and self._redis_client is not None:
            try:
                # 仅删除本模块写入的键，避免影响其他 Redis 数据
                cursor = 0
                pattern = "kb_search:*"
                while True:
                    cursor, keys = self._redis_client.scan(
                        cursor=cursor, match=pattern, count=200
                    )
                    if keys:
                        self._redis_client.delete(*keys)
                    if cursor == 0:
                        break
                _logger.info("Redis 缓存已清空（pattern=%s）", pattern)
                # 同时清空内存缓存（Redis 写入失败时可能有降级写入的旧条目）
                with self._mem_lock:
                    self._memory_cache.clear()
                return
            except Exception as exc:
                _logger.warning("Redis 清空失败，回退到内存缓存清空（err=%s）", exc)

        # 内存缓存清空
        with self._mem_lock:
            self._memory_cache.clear()
        _logger.info("内存缓存已清空")

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _get_raw(self, key: str) -> str | None:
        """从 Redis 或内存缓存读取原始字符串。"""
        if self._redis_available and self._redis_client is not None:
            try:
                value = self._redis_client.get(key)
                return value  # decode_responses=True，已是 str | None
            except Exception as exc:
                _logger.warning(
                    "Redis 读取失败，降级到内存缓存（key=%s, err=%s）", key, exc
                )
                # 本次请求回退到内存缓存，但不修改 _redis_available 标志
                # （Redis 可能只是瞬时故障，下次仍尝试）

        # 内存缓存读取（LRU：命中时移到末尾）
        with self._mem_lock:
            value = self._memory_cache.get(key)
            if value is not None:
                self._memory_cache.move_to_end(key)
        return value

    def _set_raw(self, key: str, raw: str) -> None:
        """将原始字符串写入 Redis 或内存缓存。"""
        if self._redis_available and self._redis_client is not None:
            try:
                self._redis_client.set(key, raw, ex=self._ttl)
                return
            except Exception as exc:
                _logger.warning(
                    "Redis 写入失败，降级到内存缓存（key=%s, err=%s）", key, exc
                )

        # 内存缓存写入（LRU 淘汰最旧条目）
        with self._mem_lock:
            if key in self._memory_cache:
                self._memory_cache.move_to_end(key)
            self._memory_cache[key] = raw
            while len(self._memory_cache) > self._max_memory_entries:
                self._memory_cache.popitem(last=False)  # 淘汰最旧（最早访问）的条目
