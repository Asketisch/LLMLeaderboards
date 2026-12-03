from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class LeaderboardEntry:
    rank: int
    model_name: str
    canonical_id: str
    provider: str
    score: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    confidence_interval: Optional[str] = None
    votes: Optional[int] = None
    release_date: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return {k: v for k, v in data.items() if v is not None}


@dataclass
class SourceSnapshot:
    source_id: str
    name: str
    name_zh: str
    category: str
    metric_name: str
    metric_unit: str
    higher_is_better: bool
    upstream_url: str
    dataset_url: str
    license_note: str
    published_at: Optional[str]
    fetched_at: str
    status: str
    entries: List[LeaderboardEntry] = field(default_factory=list)
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "source_id": self.source_id,
            "name": self.name,
            "name_zh": self.name_zh,
            "category": self.category,
            "metric_name": self.metric_name,
            "metric_unit": self.metric_unit,
            "higher_is_better": self.higher_is_better,
            "upstream_url": self.upstream_url,
            "dataset_url": self.dataset_url,
            "license_note": self.license_note,
            "published_at": self.published_at,
            "fetched_at": self.fetched_at,
            "status": self.status,
            "row_count": len(self.entries),
            "entries": [entry.to_dict() for entry in self.entries],
        }
        if self.error_message:
            payload["error_message"] = self.error_message
        return payload
