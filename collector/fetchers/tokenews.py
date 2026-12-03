from __future__ import annotations

from typing import Any, Dict, List, Optional

from collector.fetchers.base import BaseFetcher
from collector.models import LeaderboardEntry, SourceSnapshot, utc_now_iso


class TokenewsPlansFetcher(BaseFetcher):
    """Extracts unique subscription & coding-plan effective $/1M token metrics from Tokenews,
    explicitly discarding its duplicated Arena / AA benchmark boards."""

    def fetch(self) -> SourceSnapshot:
        explorer_url = str(self.meta["dataset_url"])
        payload = self.http.get_json(explorer_url)
        entries, published_at = self.parse_explorer(payload)

        return SourceSnapshot(
            source_id=str(self.meta["id"]),
            name=str(self.meta["name"]),
            name_zh=str(self.meta["name_zh"]),
            category=str(self.meta["category"]),
            metric_name=str(self.meta["metric_name"]),
            metric_unit=str(self.meta["metric_unit"]),
            higher_is_better=False,
            upstream_url=str(self.meta["upstream_url"]),
            dataset_url=explorer_url,
            license_note=str(self.meta["license_note"]),
            published_at=published_at,
            fetched_at=utc_now_iso(),
            status="ok" if entries else "empty",
            entries=entries,
        )

    def parse_explorer(
        self, payload: Any
    ) -> tuple[List[LeaderboardEntry], Optional[str]]:
        if not isinstance(payload, dict):
            return [], None

        published_at = str(payload.get("generatedAt") or "") or None
        points = payload.get("points", [])
        if not isinstance(points, list):
            return [], published_at

        best_by_cid: Dict[str, LeaderboardEntry] = {}
        for pt in points:
            if not isinstance(pt, dict):
                continue
            raw_model = str(pt.get("model_display") or pt.get("model") or "").strip()
            eff_usd = pt.get("real_usd_per_mtok")
            if not raw_model or not isinstance(eff_usd, (int, float)) or eff_usd <= 0:
                continue

            cid, provider = self.normalizer.normalize(
                raw_model, str(pt.get("vendor") or "")
            )
            eff_cost = round(float(eff_usd), 4)
            plan_name = str(pt.get("plan_en") or pt.get("plan") or "").strip()

            metrics: Dict[str, Any] = {}
            if plan_name:
                metrics["best_plan"] = plan_name
            if isinstance(pt.get("price_usd"), (int, float)):
                metrics["plan_monthly_usd"] = round(float(pt["price_usd"]), 2)
            if isinstance(pt.get("original_price"), (int, float)) and isinstance(pt.get("currency"), str):
                metrics["original_price"] = pt["original_price"]
                metrics["original_currency"] = pt["currency"]
            if isinstance(pt.get("data_date"), str):
                metrics["data_date"] = pt["data_date"]
            if isinstance(pt.get("source"), str):
                metrics["price_source"] = pt["source"]
            if isinstance(pt.get("source_en"), str):
                metrics["price_source_en"] = pt["source_en"]
            if isinstance(pt.get("monthly_tokens"), (int, float)):
                metrics["estimated_monthly_tokens"] = pt["monthly_tokens"]
            if isinstance(pt.get("billing"), str):
                metrics["billing"] = pt["billing"]
            if isinstance(pt.get("monthly_yi"), (int, float)):
                metrics["monthly_100m_tokens"] = round(float(pt["monthly_yi"]), 2)
            lp = pt.get("list_price")
            if isinstance(lp, dict) and lp.get("currency") == "USD":
                if isinstance(lp.get("input"), (int, float)):
                    metrics["api_input_usd_1m"] = round(float(lp["input"]), 3)
                if isinstance(lp.get("output"), (int, float)):
                    metrics["api_output_usd_1m"] = round(float(lp["output"]), 3)

            prev = best_by_cid.get(cid)
            # Lower effective $/1M tokens is more cost-effective
            if prev is None or eff_cost < prev.score:
                best_by_cid[cid] = LeaderboardEntry(
                    rank=0,
                    model_name=raw_model,
                    canonical_id=cid,
                    provider=provider,
                    score=eff_cost,
                    metrics=metrics,
                )

        entries = sorted(best_by_cid.values(), key=lambda e: (e.score, e.model_name))
        for idx, entry in enumerate(entries, start=1):
            entry.rank = idx
        return entries, published_at
