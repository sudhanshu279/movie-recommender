"""Redis caching for active sessions and recommendation results."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Protocol


class CacheBackend(Protocol):
    def get_json(self, key: str) -> Any | None: ...
    def set_json(self, key: str, value: Any, ttl_sec: int = 300) -> None: ...
    def delete(self, key: str) -> None: ...
    def delete_prefix(self, prefix: str) -> int: ...
    def ping(self) -> bool: ...


class InMemoryCache:
    """TTL-aware in-memory cache fallback used in unit tests and offline dev."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[float, str]] = {}

    def get_json(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, raw = entry
        if expires_at < time.monotonic():
            self._store.pop(key, None)
            return None
        return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_sec: int = 300) -> None:
        self._store[key] = (time.monotonic() + ttl_sec, json.dumps(value))

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def delete_prefix(self, prefix: str) -> int:
        keys = [k for k in self._store if k.startswith(prefix)]
        for k in keys:
            self._store.pop(k, None)
        return len(keys)

    def ping(self) -> bool:
        return True


class RedisCache:
    """Redis-backed JSON cache with prefix invalidation via SCAN."""

    def __init__(self, redis_url: str) -> None:
        import redis

        self.redis_url = redis_url
        self._client = redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )

    def get_json(self, key: str) -> Any | None:
        raw = self._client.get(key)
        return json.loads(raw) if raw is not None else None

    def set_json(self, key: str, value: Any, ttl_sec: int = 300) -> None:
        self._client.setex(key, ttl_sec, json.dumps(value))

    def delete(self, key: str) -> None:
        self._client.delete(key)

    def delete_prefix(self, prefix: str) -> int:
        deleted = 0
        pattern = f"{prefix}*"
        batch: list[str] = []
        for key in self._client.scan_iter(match=pattern, count=100):
            batch.append(key)
            if len(batch) >= 100:
                deleted += int(self._client.delete(*batch))
                batch.clear()
        if batch:
            deleted += int(self._client.delete(*batch))
        return deleted

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False


class SessionCache:
    """Domain-specific cache for active sessions and recommendation responses."""

    def __init__(
        self,
        backend: CacheBackend | None = None,
        session_ttl_sec: int = 1800,
        recs_ttl_sec: int = 300,
    ) -> None:
        self.backend: CacheBackend = backend if backend is not None else InMemoryCache()
        self.session_ttl_sec = session_ttl_sec
        self.recs_ttl_sec = recs_ttl_sec

    @staticmethod
    def session_state_key(session_id: str) -> str:
        return f"session:{session_id}:state"

    @staticmethod
    def session_recs_prefix(session_id: str) -> str:
        return f"session:{session_id}:recs:"

    @staticmethod
    def session_recs_key(session_id: str, k: int) -> str:
        return f"session:{session_id}:recs:{k}"

    @staticmethod
    def user_recs_key(user_id: int, k: int) -> str:
        return f"user:{user_id}:recs:{k}"

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        return self.backend.get_json(self.session_state_key(session_id))

    def set_session(self, session_id: str, data: dict[str, Any]) -> None:
        self.backend.set_json(
            self.session_state_key(session_id), data, ttl_sec=self.session_ttl_sec
        )

    def get_session_recs(self, session_id: str, k: int) -> dict[str, Any] | None:
        return self.backend.get_json(self.session_recs_key(session_id, k))

    def set_session_recs(
        self, session_id: str, k: int, payload: dict[str, Any]
    ) -> None:
        self.backend.set_json(
            self.session_recs_key(session_id, k), payload, ttl_sec=self.recs_ttl_sec
        )

    def get_user_recs(self, user_id: int, k: int) -> dict[str, Any] | None:
        return self.backend.get_json(self.user_recs_key(user_id, k))

    def set_user_recs(self, user_id: int, k: int, payload: dict[str, Any]) -> None:
        self.backend.set_json(
            self.user_recs_key(user_id, k), payload, ttl_sec=self.recs_ttl_sec
        )

    def invalidate_session(self, session_id: str) -> int:
        """Invalidate both cached session state and all cached recommendations."""
        self.backend.delete(self.session_state_key(session_id))
        return self.backend.delete_prefix(self.session_recs_prefix(session_id))

    def invalidate_user(self, user_id: int) -> int:
        """Invalidate cached recommendations for a user."""
        return self.backend.delete_prefix(f"user:{user_id}:recs:")


def build_cache_from_env() -> SessionCache:
    """Create a ``SessionCache`` backed by Redis when ``REDIS_URL`` is reachable."""
    redis_url = os.getenv("REDIS_URL")
    if redis_url:
        try:
            backend = RedisCache(redis_url)
            if backend.ping():
                return SessionCache(backend=backend)
        except Exception:
            pass
    return SessionCache(backend=InMemoryCache())
