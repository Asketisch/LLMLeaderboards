from __future__ import annotations

import io
import urllib.parse
from typing import Any, Dict, List, Optional

from collector.fetchers.base import BaseFetcher
from collector.models import LeaderboardEntry, SourceSnapshot, utc_now_iso

ARENA_SUBSET_MAP: Dict[str, str] = {
    "arena_text": "text_style_control",
    "arena_coding": "webdev",
    "arena_vision": "vision_style_control",
    "arena_agent": "agent",
}

HF_DATASET = "lmarena-ai/leaderboard-dataset"


class ArenaHuggingFaceFetcher(BaseFetcher):
    """Fetches Arena leaderboards directly from Hugging Face static Parquet files."""

    def fetch(self) -> SourceSnapshot:
        source_id = str(self.meta["id"])
        subset = ARENA_SUBSET_MAP.get(source_id, "text_style_control")

        rows: List[Dict[str, Any]] = []
        published_at: Optional[str] = None

        # Primary: Direct CDN resolve URL (bypasses Hugging Face datasets-server 503 queue)
        try:
            rows, published_at = self._fetch_direct_parquet(subset)
        except Exception:
            rows = []

        # Fallback: Hugging Face datasets-server JSON rows endpoint
        if not rows:
            rows, published_at = self._fetch_via_rows_api(subset)

        entries = self._parse_rows(rows)
        return SourceSnapshot(
            source_id=source_id,
            name=str(self.meta["name"]),
            name_zh=str(self.meta["name_zh"]),
            category=str(self.meta["category"]),
            metric_name=str(self.meta["metric_name"]),
            metric_unit=str(self.meta["metric_unit"]),
            higher_is_better=bool(self.meta.get("higher_is_better", True)),
            upstream_url=str(self.meta["upstream_url"]),
            dataset_url=f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{subset}/latest-00000-of-00001.parquet",
            license_note=str(self.meta["license_note"]),
            published_at=published_at,
            fetched_at=utc_now_iso(),
            status="ok" if entries else "empty",
            entries=entries,
        )

    def _fetch_direct_parquet(
        self, subset: str
    ) -> tuple[List[Dict[str, Any]], Optional[str]]:
        import pyarrow.parquet as pq  # type: ignore

        direct_url = (
            f"https://huggingface.co/datasets/{HF_DATASET}"
            f"/resolve/main/{subset}/latest-00000-of-00001.parquet"
        )
        raw_bytes = self.http.get_bytes(direct_url)
        table = pq.read_table(io.BytesIO(raw_bytes))
        rows = table.to_pylist()

        published_at: Optional[str] = None
        for row in rows:
            pub = row.get("leaderboard_publish_date") or row.get("date")
            if pub:
                published_at = str(pub)
                break
        return rows, published_at

    def _fetch_via_rows_api(self, subset: str) -> tuple[List[Dict[str, Any]], Optional[str]]:
        collected: List[Dict[str, Any]] = []
        offset = 0
        page_size = 100
        published_at: Optional[str] = None

        while offset < 1000:
            params = urllib.parse.urlencode(
                {
                    "dataset": HF_DATASET,
                    "config": subset,
                    "split": "latest",
                    "offset": offset,
                    "length": page_size,
                }
            )
            url = f"https://datasets-server.huggingface.co/rows?{params}"
            payload = self.http.get_json(url)
            batch = payload.get("rows", [])
            if not batch:
                break
            for item in batch:
                row = item.get("row", item)
                if isinstance(row, dict):
                    collected.append(row)
                    if not published_at and row.get("leaderboard_publish_date"):
                        published_at = str(row["leaderboard_publish_date"])
            if len(batch) < page_size:
                break
            offset += page_size

        return collected, published_at

    def _parse_rows(self, rows: List[Dict[str, Any]]) -> List[LeaderboardEntry]:
        has_overall = any(str(r.get("category", "")).lower() == "overall" for r in rows)
        filtered = [
            r
            for r in rows
            if not has_overall or str(r.get("category", "overall")).lower() == "overall"
        ]

        parsed: List[LeaderboardEntry] = []
        seen_models = set()
        for row in filtered:
            model_name = str(
                row.get("model_name") or row.get("model") or row.get("key") or ""
            ).strip()
            if not model_name or model_name in seen_models:
                continue

            raw_score = row.get("rating") or row.get("elo") or row.get("score")
            if raw_score is None:
                continue
            try:
                score = round(float(raw_score), 2)
            except (TypeError, ValueError):
                continue

            seen_models.add(model_name)
            provider_hint = str(
                row.get("organization") or row.get("model_organization") or row.get("provider") or ""
            )
            canonical_id, provider = self.normalizer.normalize(model_name, provider_hint)

            votes_val = row.get("num_battles") or row.get("votes") or row.get("count")
            votes = int(votes_val) if isinstance(votes_val, (int, float)) else None

            ci_str: Optional[str] = None
            ci_upper = row.get("rating_q975") or row.get("rating_upper") or row.get("ci_upper")
            ci_lower = row.get("rating_q025") or row.get("rating_lower") or row.get("ci_lower")
            if isinstance(ci_upper, (int, float)) and isinstance(ci_lower, (int, float)):
                plus = round(float(ci_upper) - score, 1)
                minus = round(score - float(ci_lower), 1)
                ci_str = f"+{plus}/-{minus}"

            extra_metrics: Dict[str, Any] = {}
            if row.get("license"):
                extra_metrics["license"] = str(row["license"])

            raw_rank = row.get("rank") or row.get("rank_stylectrl") or row.get("final_ranking")
            rank = int(raw_rank) if isinstance(raw_rank, (int, float)) else 0

            parsed.append(
                LeaderboardEntry(
                    rank=rank,
                    model_name=model_name,
                    canonical_id=canonical_id,
                    provider=provider,
                    score=score,
                    metrics=extra_metrics,
                    confidence_interval=ci_str,
                    votes=votes,
                )
            )

        parsed.sort(key=lambda item: (-item.score, item.model_name))
        for idx, entry in enumerate(parsed, start=1):
            if entry.rank <= 0:
                entry.rank = idx
        return parsed
