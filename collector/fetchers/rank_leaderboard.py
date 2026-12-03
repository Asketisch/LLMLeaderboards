from __future__ import annotations

import csv
import io
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from collector.fetchers.base import BaseFetcher
from collector.models import LeaderboardEntry, SourceSnapshot, utc_now_iso

logger = logging.getLogger("collector")

_AGENT_LINK_RE = re.compile(
    r'<a[^>]+href=["\']/models/([^"\']+)["\'][^>]*>(.*?)</a>', re.DOTALL | re.IGNORECASE
)
_TAG_RE = re.compile(r"<[^>]+>")
_AGENT_TEXT_RE = re.compile(
    r"^(?P<name>.+?)\s*·\s*Agent Index\s*(?P<score>\d+(?:\.\d+)?)", re.IGNORECASE
)
_UPDATED_DATE_RE = re.compile(r"Data as of:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})")

# Upstream sources we already fetch directly from primary publishers (excluded to avoid duplication)
_OVERLAPPING_BENCHMARK_KEYWORDS = ("livebench", "arena", "lmarena", "chatbot-arena")


class RankLeaderboardFetcher(BaseFetcher):
    """Fetches deduplicated HLE + Frontier benchmarks and Agent Index from llmleaderboard.com."""

    BASE_URL = "https://llmleaderboard.com"

    def fetch(self) -> SourceSnapshot:
        mode = str(self.meta.get("mode") or "hle_and_highlights")
        specs = self._fetch_comparison_specs(self.BASE_URL)
        highlights = self._fetch_non_overlapping_highlights(self.BASE_URL)

        if mode == "agent_index":
            entries, published_at, used_url = self._build_agent_index(
                self.BASE_URL, specs, highlights
            )
            metric_name = "Agent Index"
        else:
            entries, published_at, used_url = self._build_hle_and_frontier(
                self.BASE_URL, specs, highlights
            )
            metric_name = str(self.meta["metric_name"])

        return SourceSnapshot(
            source_id=str(self.meta["id"]),
            name=str(self.meta["name"]),
            name_zh=str(self.meta["name_zh"]),
            category=str(self.meta["category"]),
            metric_name=metric_name,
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

    def _build_hle_and_frontier(
        self,
        base: str,
        specs: Dict[str, Dict[str, Any]],
        highlights: Dict[str, Dict[str, float]],
    ) -> Tuple[List[LeaderboardEntry], Optional[str], str]:
        hle_url = f"{base}/api/benchmarks/hle?type=all"
        payload = self.http.get_json(hle_url)
        published_at = str(payload.get("lastUpdated") or "") or None

        by_cid: Dict[str, LeaderboardEntry] = {}
        for item in payload.get("models", []):
            if not isinstance(item, dict):
                continue
            model_name = str(item.get("name") or item.get("id") or "").strip()
            raw_score = item.get("score")
            if not model_name or not isinstance(raw_score, (int, float)):
                continue

            cid, prov = self.normalizer.normalize(
                model_name, str(item.get("provider") or "")
            )
            score = round(float(raw_score), 2)
            if not published_at and item.get("reportedAt"):
                published_at = str(item["reportedAt"])

            prev = by_cid.get(cid)
            if prev is None or score > prev.score:
                metrics: Dict[str, Any] = {"HLE": score}
                self._enrich_entry_metrics(cid, model_name, metrics, specs, highlights)
                by_cid[cid] = LeaderboardEntry(
                    rank=0,
                    model_name=model_name,
                    canonical_id=cid,
                    provider=prov,
                    score=score,
                    metrics=metrics,
                )

        entries = sorted(by_cid.values(), key=lambda e: (-e.score, e.model_name))
        for idx, entry in enumerate(entries, start=1):
            entry.rank = idx
        return entries, published_at, hle_url

    def _build_agent_index(
        self,
        base: str,
        specs: Dict[str, Dict[str, Any]],
        highlights: Dict[str, Dict[str, float]],
    ) -> Tuple[List[LeaderboardEntry], Optional[str], str]:
        home_html = self.http.get_text(f"{base}/")
        date_match = _UPDATED_DATE_RE.search(home_html)
        published_at = date_match.group(1) if date_match else None

        seen = set()
        entries: List[LeaderboardEntry] = []
        for _slug, inner_html in _AGENT_LINK_RE.findall(home_html):
            text = " ".join(_TAG_RE.sub(" ", inner_html).split())
            m = _AGENT_TEXT_RE.match(text)
            if not m:
                continue
            model_name = m.group("name").strip()
            cid, prov = self.normalizer.normalize(model_name)
            if cid in seen:
                continue
            seen.add(cid)
            score = round(float(m.group("score")), 2)
            metrics: Dict[str, Any] = {}
            spec_prov = self._enrich_entry_metrics(cid, model_name, metrics, specs, highlights)
            if prov == "Other" and spec_prov:
                prov = spec_prov
            entries.append(
                LeaderboardEntry(
                    rank=0,
                    model_name=model_name,
                    canonical_id=cid,
                    provider=prov,
                    score=score,
                    metrics=metrics,
                )
            )

        entries.sort(key=lambda e: (-e.score, e.model_name))
        for idx, entry in enumerate(entries, start=1):
            entry.rank = idx
        return entries, published_at, f"{base}/benchmarks/agent-index"

    def _enrich_entry_metrics(
        self,
        cid: str,
        model_name: str,
        metrics: Dict[str, Any],
        specs: Dict[str, Dict[str, Any]],
        highlights: Dict[str, Dict[str, float]],
    ) -> Optional[str]:
        spec = specs.get(cid) or specs.get(model_name.lower())
        creator: Optional[str] = None
        if spec:
            if spec.get("creator"):
                _, creator = self.normalizer.normalize(model_name, str(spec["creator"]))
            for mk in ("input_usd_1m", "output_usd_1m", "tokens_per_sec"):
                if spec.get(mk) is not None:
                    metrics[mk] = spec[mk]
        hl = highlights.get(cid) or highlights.get(model_name.lower())
        if hl:
            for k, v in hl.items():
                metrics[k] = v
        return creator

    def _fetch_comparison_specs(self, base: str) -> Dict[str, Dict[str, Any]]:
        specs: Dict[str, Dict[str, Any]] = {}
        try:
            csv_text = self.http.get_text(f"{base}/api/models/comparison.csv?type=all")
            reader = csv.DictReader(io.StringIO(csv_text.strip()))
            for row in reader:
                mname = str(row.get("model") or "").strip()
                if not mname:
                    continue
                cid, _ = self.normalizer.normalize(mname)
                if cid in specs:
                    continue
                item: Dict[str, Any] = {
                    "creator": str(row.get("model_creator") or "").strip()
                }
                for src_col, dst_col in (
                    ("input_usd_per_million_tokens", "input_usd_1m"),
                    ("output_usd_per_million_tokens", "output_usd_1m"),
                    ("output_tokens_per_second", "tokens_per_sec"),
                ):
                    raw = str(row.get(src_col) or "").strip()
                    if raw:
                        try:
                            item[dst_col] = round(float(raw), 3)
                        except ValueError:
                            pass
                specs[cid] = item
                specs[mname.lower()] = item
        except Exception as exc:
            logger.debug("Comparison CSV enrichment skipped: %s", exc)
        return specs

    def _fetch_non_overlapping_highlights(self, base: str) -> Dict[str, Dict[str, float]]:
        by_cid: Dict[str, Dict[str, float]] = {}
        try:
            data = self.http.get_json(f"{base}/api/benchmarks/highlights?type=all")
            for bench in data.get("benchmarks", []):
                if not isinstance(bench, dict):
                    continue
                bench_id = str(bench.get("id") or "").lower()
                label = str(bench.get("label") or bench.get("title") or "").strip()
                probe = f"{bench_id} {label.lower()}"
                # Deduplicate: skip any sub-benchmark already fetched from LiveBench or Arena
                if any(kw in probe for kw in _OVERLAPPING_BENCHMARK_KEYWORDS):
                    continue
                for r in bench.get("models", []):
                    if not isinstance(r, dict):
                        continue
                    mname = str(r.get("name") or r.get("id") or "").strip()
                    sc = r.get("score")
                    if mname and isinstance(sc, (int, float)):
                        cid, _ = self.normalizer.normalize(mname)
                        by_cid.setdefault(cid, {})[label] = round(float(sc), 2)
        except Exception as exc:
            logger.debug("Highlights enrichment skipped: %s", exc)
        return by_cid

    def parse_payload(self, payload: Any) -> tuple[List[LeaderboardEntry], Optional[str]]:
        """Compatibility helper for unit tests and custom JSON payloads."""
        published_at: Optional[str] = None
        records: List[Dict[str, Any]] = []
        if isinstance(payload, dict):
            published_at = str(
                payload.get("updated_at") or payload.get("lastUpdated") or ""
            ) or None
            for key in ("models", "rankings", "leaderboard", "entries"):
                if isinstance(payload.get(key), list):
                    records = [r for r in payload[key] if isinstance(r, dict)]
                    break
        entries: List[LeaderboardEntry] = []
        for item in records:
            mname = str(item.get("name") or item.get("model") or "").strip()
            raw_sc = item.get("agent_index") if item.get("agent_index") is not None else item.get("score")
            if not mname or not isinstance(raw_sc, (int, float)):
                continue
            cid, prov = self.normalizer.normalize(mname, str(item.get("provider") or ""))
            entries.append(
                LeaderboardEntry(
                    rank=0,
                    model_name=mname,
                    canonical_id=cid,
                    provider=prov,
                    score=round(float(raw_sc), 2),
                )
            )
        entries.sort(key=lambda e: (-e.score, e.model_name))
        for i, e in enumerate(entries, start=1):
            e.rank = i
        return entries, published_at
