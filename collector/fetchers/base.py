from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from collector.models import SourceSnapshot
from collector.normalizer import ModelNormalizer

try:
    import httpx  # type: ignore
except ImportError:
    httpx = None

logger = logging.getLogger("collector")


class HttpClient:
    """Session-cached HTTP client ensuring every unique upstream URL is requested at most once."""

    def __init__(self, timeout: float = 25.0, max_retries: int = 2) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self._cache: Dict[str, bytes] = {}
        self.network_requests_made: int = 0
        self.cache_hits: int = 0

    def get_text(self, url: str, headers: Optional[Dict[str, str]] = None) -> str:
        return self.get_bytes(url, headers=headers).decode("utf-8", errors="replace")

    def get_json(self, url: str, headers: Optional[Dict[str, str]] = None) -> Any:
        return json.loads(self.get_text(url, headers=headers))

    def get_bytes(self, url: str, headers: Optional[Dict[str, str]] = None) -> bytes:
        cache_key = url
        if cache_key in self._cache:
            self.cache_hits += 1
            logger.debug("Cache hit (0 network requests): %s", url)
            return self._cache[cache_key]

        if httpx is None:
            raise RuntimeError(
                "Missing dependency 'httpx'. Run: pip install -r collector/requirements.txt"
            )
        req_headers = {"Accept": "application/json, text/csv, text/html, */*"}
        if headers:
            req_headers.update(headers)

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(
                    timeout=self.timeout, follow_redirects=True, headers=req_headers
                ) as client:
                    self.network_requests_made += 1
                    resp = client.get(url)
                    resp.raise_for_status()
                    content = resp.content
                    self._cache[cache_key] = content
                    return content
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
        assert last_err is not None
        raise last_err


class BaseFetcher(ABC):
    def __init__(
        self,
        source_meta: Dict[str, Any],
        normalizer: ModelNormalizer,
        http: Optional[HttpClient] = None,
    ) -> None:
        self.meta = source_meta
        self.normalizer = normalizer
        self.http = http or HttpClient()

    @abstractmethod
    def fetch(self) -> SourceSnapshot:
        """Fetch and normalize upstream data into a SourceSnapshot."""
        raise NotImplementedError
