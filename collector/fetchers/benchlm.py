from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from collector.fetchers.base import BaseFetcher, HttpClient
from collector.models import LeaderboardEntry, SourceSnapshot, utc_now_iso
from collector.normalizer import ModelNormalizer


class BenchLMFetcher(BaseFetcher):
    """Fetches BenchLM public CC BY-NC 4.0 static export via manifest.json (no API key required)."""

    def __init__(
        self,
        source_meta: Dict[str, Any],
        normalizer: ModelNormalizer,
        http: Optional[HttpClient] = None,
        snapshot_file: Optional[Path] = None,
    ) -> None:
        super().__init__(source_meta, normalizer, http=http)
        self.snapshot_file = snapshot_file

    def fetch(self) -> SourceSnapshot:
        used_url = str(self.meta["dataset_url"])
        if self.snapshot_file and self.snapshot_file.exists():
            payload = json.loads(self.snapshot_file.read_text(encoding="utf-8"))
        else:
            manifest = self.http.get_json(used_url)
            lb_url = self._find_leaderboard_url(manifest)
            if not lb_url:
                raise RuntimeError(f"leaderboard.json not listed in {used_url}")
            used_url = lb_url
            payload = self.http.get_json(lb_url)

        entries, published_at = self.parse_payload(payload)
        return SourceSnapshot(
            source_id=str(self.meta["id"]),
            name=str(self.meta["name"]),
            name_zh=str(self.meta["name_zh"]),
            category=str(self.meta["category"]),
            metric_name=str(self.meta["metric_name"]),
            metric_unit=str(self.meta["metric_unit"]),
            higher_is_better=True,
            upstream_url=str(self.meta["upstream_url"]),
            dataset_url=used_url,
            license_note=str(self.meta["license_note"]),
            published_at=published_at,
            fetched_at=utc_now_iso(),
            status="ok" if entries else "empty",
            entries=entries,
        )

    @staticmethod
    def _find_leaderboard_url(manifest: Any) -> Optional[str]:
        if not isinstance(manifest, dict):
            return None
        for f in manifest.get("files", []):
            if isinstance(f, dict) and f.get("name") == "leaderboard.json":
                return str(f.get("canonicalUrl") or "") or None
        return None

    def parse_payload(self, payload: Any) -> tuple[List[LeaderboardEntry], Optional[str]]:
        if not isinstance(payload, dict):
            return [], None

        published_at = str(
            payload.get("sourceLastUpdated")
            or payload.get("scoring_date")
            or payload.get("generatedAt")
            or ""
        ) or None

        raw_items: List[Dict[str, Any]] = []
        if isinstance(payload.get("items"), list):
            # Keep overall rows (category is None)
            raw_items = [
                r
                for r in payload["items"]
                if isinstance(r, dict) and r.get("category") is None
            ]
        elif isinstance(payload.get("rows"), list):
            raw_items = [r for r in payload["rows"] if isinstance(r, dict)]

        by_cid: Dict[str, LeaderboardEntry] = {}
        for item in raw_items:
            model_name = str(
                item.get("model") or item.get("model_name") or item.get("name") or ""
            ).strip()
            raw_score = (
                item.get("displayScore")
                if item.get("displayScore") is not None
                else item.get("score")
            )
            if not model_name or not isinstance(raw_score, (int, float)):
                continue

            score = round(float(raw_score), 2)
            cid, provider = self.normalizer.normalize(
                model_name, str(item.get("creator") or item.get("provider") or "")
            )

            ci_str: Optional[str] = None
            ci90 = item.get("scoreInterval90")
            if isinstance(ci90, dict):
                lo, hi = ci90.get("lower"), ci90.get("upper")
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                    ci_str = f"+{round(float(hi) - score, 1)}/-{round(score - float(lo), 1)}"

            metrics: Dict[str, Any] = {}
            if item.get("trustedBenchmarkCount") is not None:
                metrics["benchmarks_used"] = int(item["trustedBenchmarkCount"])
            if item.get("contextWindow"):
                metrics["context"] = str(item["contextWindow"])

            prev = by_cid.get(cid)
            if prev is None or score > prev.score:
                by_cid[cid] = LeaderboardEntry(
                    rank=0,
                    model_name=model_name,
                    canonical_id=cid,
                    provider=provider,
                    score=score,
                    metrics=metrics,
                    confidence_interval=ci_str,
                )

        entries = sorted(by_cid.values(), key=lambda e: (-e.score, e.model_name))
        for idx, entry in enumerate(entries, start=1):
            entry.rank = idx
        return entries, published_at
