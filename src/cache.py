"""
sentinelai/src/cache.py
------------------------
Redis caching layer for deduplicating transaction score requests.
Falls back to an in-memory dict if Redis is unavailable.
"""

import os
import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", 300))   # 5 minutes default
REDIS_URL  = os.getenv("REDIS_URL", "redis://localhost:6379/0")


class RedisCache:
    def __init__(self):
        try:
            import redis
            self._client = redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=1)
            self._client.ping()
            self._available = True
            logger.info("Redis cache connected.")
        except Exception as e:
            logger.warning(f"Redis unavailable ({e}). Falling back to in-memory cache.")
            self._available = False
            self._mem: dict = {}

    def get(self, key: str) -> Optional[dict]:
        if self._available:
            try:
                val = self._client.get(f"sentinel:{key}")
                return json.loads(val) if val else None
            except Exception:
                return None
        return self._mem.get(key)

    def set(self, key: str, value: dict):
        if self._available:
            try:
                self._client.setex(f"sentinel:{key}", CACHE_TTL, json.dumps(value))
            except Exception:
                pass
        else:
            self._mem[key] = value

    def delete(self, key: str):
        if self._available:
            try:
                self._client.delete(f"sentinel:{key}")
            except Exception:
                pass
        else:
            self._mem.pop(key, None)


_cache_instance: RedisCache | None = None


def get_cache() -> RedisCache:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = RedisCache()
    return _cache_instance
