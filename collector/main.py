from __future__ import annotations

import argparse
import bisect
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from collector.fetchers.arena import ArenaHuggingFaceFetcher
from collector.fetchers.base import BaseFetcher, HttpClient
from collector.fetchers.benchlm import BenchLMFetcher
from collector.fetchers.livebench import LiveBenchFetcher
from collector.fetchers.llm2014 import LLM2014GitHubFetcher
from collector.fetchers.rank_leaderboard import RankLeaderboardFetcher
from collector.fetchers.tokenews import TokenewsPlansFetcher
from collector.models import SourceSnapshot, utc_now_iso
from collector.normalizer import ModelNormalizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("collector")

FETCHER_REGISTRY: Dict[str, Type[BaseFetcher]] = {
    "arena": ArenaHuggingFaceFetcher,
    "livebench": LiveBenchFetcher,
    "rank": RankLeaderboardFetcher,
    "llm2014": LLM2014GitHubFetcher,
    "benchlm": BenchLMFetcher,
    "tokenews": TokenewsPlansFetcher,
}

DEFAULT_PILLAR_WEIGHTS: Dict[str, float] = {
    "human_preference": 0.30,
    "objective_agentic": 0.30,
    "private_rolling": 0.25,
    "frontier_exam": 0.15,
}


def _normalize_board_scores(
    best_raw_by_cid: Dict[str, float], higher_is_better: bool = True
) -> Dict[str, float]:
    """Converts heterogeneous board scales (Elo, %, points) to a discriminative 0-100 score
    blending 50% percentile rank and 50% robust p10-to-max scaling."""
    if not best_raw_by_cid:
        return {}
    if len(best_raw_by_cid) == 1:
        only_cid = next(iter(best_raw_by_cid))
        return {only_cid: 100.0}

    directional = {
        cid: (val if higher_is_better else -val)
        for cid, val in best_raw_by_cid.items()
    }
    ordered_vals = sorted(directional.values())
    n = len(ordered_vals)
    p10_val = ordered_vals[max(0, int(n * 0.10))]
    max_val = ordered_vals[-1]
    span = max_val - p10_val

    # Compute percentile rank (0..100) + robust linear score (20..100)
    sorted_items = sorted(directional.items(), key=lambda kv: kv[1])
    norm_out: Dict[str, float] = {}
    for cid, dval in sorted_items:
        # Equal raw scores must receive the same percentile irrespective of input order.
        first = bisect.bisect_left(ordered_vals, dval)
        last = bisect.bisect_right(ordered_vals, dval) - 1
        pct_score = 100.0 * ((first + last) / 2.0) / (n - 1)
        if span > 1e-9:
            lin_ratio = max(0.0, min(1.0, (dval - p10_val) / span))
            lin_score = 20.0 + 80.0 * lin_ratio
        else:
            lin_score = 100.0
        norm_out[cid] = round(0.5 * pct_score + 0.5 * lin_score, 2)

    return norm_out


def build_unified_models(
    snapshots: List[Dict[str, Any]],
    catalog_meta: Optional[Dict[str, Dict[str, Any]]] = None,
    pillar_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Builds a deduplicated cross-board model index and computes our own 4-pillar composite score
    strictly from non-overlapping primary sources."""
    p_weights = pillar_weights or DEFAULT_PILLAR_WEIGHTS
    meta_by_id = catalog_meta or {}

    models_index: Dict[str, Dict[str, Any]] = {}
    # 仅用已结算（非 provisional）成绩做分榜归一化，避免 Pending 行抬高或压低他人
    normalized_by_source: Dict[str, Dict[str, float]] = {}

    for snap in snapshots:
        source_id = str(snap.get("source_id") or "")
        entries = snap.get("entries", [])
        if not source_id or not isinstance(entries, list) or not entries:
            continue

        smeta = meta_by_id.get(source_id, {})
        higher_is_better = bool(
            snap.get("higher_is_better", smeta.get("higher_is_better", True))
        )
        include_in_comp = bool(smeta.get("include_in_composite", True))

        best_raw_for_source: Dict[str, float] = {}
        for entry in entries:
            cid = str(entry.get("canonical_id") or "").strip()
            raw_sc = entry.get("score")
            rank = entry.get("rank")
            if not cid or not isinstance(raw_sc, (int, float)):
                continue

            score = float(raw_sc)
            emetrics = entry.get("metrics") or {}
            # score_status=provisional：仍有 Pending/异常，保留展示分，不进综合归一化
            is_provisional = str(emetrics.get("score_status") or "") == "provisional"
            prov = ModelNormalizer.canonicalize_provider(str(entry.get("provider", "Other")))
            record = models_index.setdefault(
                cid,
                {
                    "canonical_id": cid,
                    "display_name": entry.get("model_name", cid),
                    "provider": prov,
                    "composite_rank": None,
                    "composite_score": None,
                    "pillars_covered": 0,
                    "pillar_scores": {},
                    "appearances": 0,
                    "scores": {},
                    "ranks": {},
                    "economics": {},
                    "provisional_sources": [],
                    "composite_breakdown": {},
                },
            )

            prev = record["scores"].get(source_id)
            is_better_display = (
                prev is None
                or (higher_is_better and score > float(prev))
                or (not higher_is_better and score < float(prev))
            )
            # 展示分：正式与暂估成绩中取更优（用户仍能看到 Pending 行的暂估分）
            if is_better_display:
                record["scores"][source_id] = round(score, 4 if not higher_is_better else 2)
                record["ranks"][source_id] = rank
                mname = str(entry.get("model_name") or cid)
                if "(" not in mname and any(ch.isupper() for ch in mname):
                    record["display_name"] = mname

            if is_provisional:
                # 仅当本榜还没有正式分时标记暂估（避免正式分后再被 Pending 行刷回）
                if cid not in best_raw_for_source and source_id not in record["provisional_sources"]:
                    record["provisional_sources"].append(source_id)
            else:
                # 综合归一化只看已结算成绩，与展示分优劣无关
                prev_final = best_raw_for_source.get(cid)
                is_better_final = (
                    prev_final is None
                    or (higher_is_better and score > float(prev_final))
                    or (not higher_is_better and score < float(prev_final))
                )
                if is_better_final:
                    best_raw_for_source[cid] = score
                if source_id in record["provisional_sources"]:
                    record["provisional_sources"] = [
                        s for s in record["provisional_sources"] if s != source_id
                    ]

            if record["provider"] == "Other" and prov != "Other":
                record["provider"] = prov

            # Harvest unified pricing & throughput metadata without duplicating benchmark scores
            econ = record["economics"]
            if emetrics.get("input_usd_1m") is not None:
                econ["input_usd_1m"] = emetrics["input_usd_1m"]
                econ["input_price_source"] = source_id
                econ["input_price_fetched_at"] = snap.get("fetched_at")
            elif emetrics.get("api_input_usd_1m") is not None and "input_usd_1m" not in econ:
                econ["input_usd_1m"] = emetrics["api_input_usd_1m"]
                econ["input_price_source"] = source_id
                econ["input_price_fetched_at"] = snap.get("fetched_at")

            if emetrics.get("output_usd_1m") is not None:
                econ["output_usd_1m"] = emetrics["output_usd_1m"]
                econ["output_price_source"] = source_id
                econ["output_price_fetched_at"] = snap.get("fetched_at")
            elif emetrics.get("api_output_usd_1m") is not None and "output_usd_1m" not in econ:
                econ["output_usd_1m"] = emetrics["api_output_usd_1m"]
                econ["output_price_source"] = source_id
                econ["output_price_fetched_at"] = snap.get("fetched_at")

            if emetrics.get("tokens_per_sec") is not None:
                econ["tokens_per_sec"] = emetrics["tokens_per_sec"]
            if source_id == "tokenews_plans":
                econ["best_sub_usd_1m"] = round(score, 4)
                if emetrics.get("best_plan"):
                    econ["best_sub_plan"] = emetrics["best_plan"]

        if include_in_comp and best_raw_for_source:
            normalized_by_source[source_id] = _normalize_board_scores(
                best_raw_for_source, higher_is_better=higher_is_better
            )

    # Compute 4-pillar non-overlapping composite scores per model
    for cid, record in models_index.items():
        # Count distinct primary/reference evaluation boards (excluding pure pricing tables)
        eval_boards = [
            sid
            for sid in record["scores"]
            if meta_by_id.get(sid, {}).get("category") != "pricing"
        ]
        record["appearances"] = len(eval_boards)

        pillar_buckets: Dict[str, List[tuple[float, float]]] = {}
        sources_used: List[str] = []
        for sid, norm_map in normalized_by_source.items():
            if cid not in norm_map:
                continue
            smeta = meta_by_id.get(sid, {})
            pillar = str(smeta.get("pillar") or "")
            subw = float(smeta.get("pillar_subweight") or 1.0)
            if pillar:
                pillar_buckets.setdefault(pillar, []).append((norm_map[cid], subw))
                sources_used.append(sid)

        pillar_scores: Dict[str, float] = {}
        for pillar, pairs in pillar_buckets.items():
            w_sum = sum(w for _, w in pairs)
            val = sum(sc * w for sc, w in pairs) / (w_sum if w_sum > 0 else 1.0)
            pillar_scores[pillar] = round(val, 2)

        record["pillar_scores"] = pillar_scores
        record["pillars_covered"] = len(pillar_scores)
        sources_used.sort()

        if pillar_scores:
            covered_w = sum(p_weights.get(p, 0.25) for p in pillar_scores)
            # 缺项后按已覆盖维度重归一：有效权重 = 名义权重 / 已覆盖权重之和
            effective_weights = {
                p: round(p_weights.get(p, 0.25) / covered_w, 4)
                for p in pillar_scores
            }
            raw_comp = sum(
                pillar_scores[p] * p_weights.get(p, 0.25) for p in pillar_scores
            ) / (covered_w if covered_w > 0 else 1.0)
            # 覆盖系数：2 维 0.94 … 4 维 1.00，奖励跨生态交叉验证
            confidence_factor = 0.92 + 0.02 * min(4, len(pillar_scores))
            record["composite_score"] = round(raw_comp * confidence_factor, 2)
            record["composite_breakdown"] = {
                "sources_used": sources_used,
                "nominal_pillar_weights": {
                    p: p_weights.get(p, 0.25) for p in pillar_scores
                },
                "effective_pillar_weights": effective_weights,
                "confidence_factor": round(confidence_factor, 4),
                "provisional_sources_excluded": sorted(record.get("provisional_sources") or []),
            }
        else:
            record["composite_breakdown"] = {
                "sources_used": [],
                "nominal_pillar_weights": {},
                "effective_pillar_weights": {},
                "confidence_factor": None,
                "provisional_sources_excluded": sorted(record.get("provisional_sources") or []),
            }

        if not record.get("provisional_sources"):
            record.pop("provisional_sources", None)

    # Rank models verified by >= 2 independent primary pillars first, sorted by composite_score
    qualified = [m for m in models_index.values() if m["pillars_covered"] >= 2]
    qualified.sort(
        key=lambda m: (-float(m["composite_score"] or 0.0), -int(m["pillars_covered"]), m["canonical_id"])
    )
    for rank_idx, m in enumerate(qualified, start=1):
        m["composite_rank"] = rank_idx

    single_pillar = [m for m in models_index.values() if m["pillars_covered"] < 2]
    single_pillar.sort(
        key=lambda m: (
            -int(m["pillars_covered"]),
            -float(m["composite_score"] or 0.0),
            -int(m["appearances"]),
            m["canonical_id"],
        )
    )
    sorted_models = qualified + single_pillar

    return {
        "schema_version": "2.0.0",
        "generated_at": utc_now_iso(),
        "methodology": {
            "description": (
                "Relative four-dimension composite based on Arena, LiveBench, LLM2014 and HLE "
                "reports aggregated by Rank. Each board is normalized within its own candidate set "
                "(50% percentile + 50% p10-to-max). Missing pillars are omitted and remaining "
                "weights are renormalized; a coverage factor 0.92–1.00 scales by pillar count. "
                "Entries marked score_status=provisional (e.g. Pending tasks) are shown but excluded "
                "from board normalization. BenchLM, Rank Agent Index, pricing tables and external "
                "aggregators (AIHOT, Artificial Analysis) are reference-only and never calibrate ranks."
            ),
            "description_zh": (
                "四维相对综合分：Arena、LiveBench、LLM2014、Rank 汇集的 HLE。"
                "各榜在各自候选集内归一化（50% 分位 + 50% p10–max）；缺维不补零，"
                "按已覆盖维度重归一权重，再乘覆盖系数 0.92–1.00。"
                "含 Pending 等未结算任务的成绩标为 provisional，仅展示、不进归一化。"
                "BenchLM、Rank Agent、定价表及 AIHOT/AA 等外部综合榜仅供核对，不按厂商调名次。"
            ),
            "pillar_weights": p_weights,
            "coverage_factor": "0.92 + 0.02 * pillars_covered (max 1.00)",
            "min_pillars_for_official_rank": 2,
            "provisional_policy": "exclude_from_board_normalization",
        },
        "model_count": len(sorted_models),
        "ranked_composite_count": len(qualified),
        "models": sorted_models,
    }


def run_collection(
    output_dir: Path,
    selected_sources: Optional[List[str]] = None,
    offline_init: bool = False,
    benchlm_snapshot: Optional[Path] = None,
) -> int:
    base_dir = Path(__file__).resolve().parent
    catalog_path = base_dir / "config" / "sources_catalog.json"
    aliases_path = base_dir / "config" / "model_aliases.json"

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    normalizer = ModelNormalizer(aliases_path)
    shared_http = HttpClient()

    sources_dir = output_dir / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    redist_list: List[Dict[str, Any]] = catalog.get("redistributable_sources", [])
    catalog_meta = {str(m["id"]): m for m in redist_list}
    valid_ids = set(catalog_meta.keys())

    # Remove obsolete source JSON files from previous catalog versions
    for existing_json in sources_dir.glob("*.json"):
        if existing_json.stem not in valid_ids:
            existing_json.unlink()

    manifest_sources: List[Dict[str, Any]] = []
    active_snapshots: List[Dict[str, Any]] = []

    for meta in redist_list:
        source_id = str(meta["id"])
        target_file = sources_dir / f"{source_id}.json"
        group = str(meta.get("group", ""))
        fetcher_cls = FETCHER_REGISTRY.get(group)

        snapshot_dict: Dict[str, Any]
        if selected_sources and source_id not in selected_sources:
            if target_file.exists():
                snapshot_dict = json.loads(target_file.read_text(encoding="utf-8"))
            else:
                continue
        elif offline_init or fetcher_cls is None:
            snapshot_dict = SourceSnapshot(
                source_id=source_id,
                name=str(meta["name"]),
                name_zh=str(meta["name_zh"]),
                category=str(meta["category"]),
                metric_name=str(meta["metric_name"]),
                metric_unit=str(meta["metric_unit"]),
                higher_is_better=bool(meta.get("higher_is_better", True)),
                upstream_url=str(meta["upstream_url"]),
                dataset_url=str(meta["dataset_url"]),
                license_note=str(meta["license_note"]),
                published_at=None,
                fetched_at=utc_now_iso(),
                status="pending_first_sync",
                entries=[],
            ).to_dict()
            target_file.write_text(
                json.dumps(snapshot_dict, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        else:
            try:
                logger.info("Fetching source '%s' (%s)...", source_id, meta["name"])
                if fetcher_cls is BenchLMFetcher:
                    fetcher: BaseFetcher = BenchLMFetcher(
                        meta, normalizer, http=shared_http, snapshot_file=benchlm_snapshot
                    )
                else:
                    fetcher = fetcher_cls(meta, normalizer, http=shared_http)
                snap = fetcher.fetch()
                snapshot_dict = snap.to_dict()
                snapshot_dict["include_in_composite"] = bool(
                    meta.get("include_in_composite", True)
                )
                snapshot_dict["pillar"] = meta.get("pillar")
                if not snap.entries and target_file.exists():
                    previous = json.loads(target_file.read_text(encoding="utf-8"))
                    if previous.get("entries"):
                        snapshot_dict = previous
                        snapshot_dict["status"] = "stale"
                        snapshot_dict["last_sync_attempt"] = utc_now_iso()
                target_file.write_text(
                    json.dumps(snapshot_dict, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                logger.info(
                    "Source '%s' finished with status=%s (%d entries)",
                    source_id,
                    snap.status,
                    len(snap.entries),
                )
            except Exception as exc:
                logger.warning("Failed fetching '%s': %s", source_id, exc)
                if target_file.exists() and json.loads(target_file.read_text(encoding="utf-8")).get("entries"):
                    logger.info("Preserving previous cached JSON for '%s'", source_id)
                    snapshot_dict = json.loads(target_file.read_text(encoding="utf-8"))
                    snapshot_dict["status"] = "stale"
                    snapshot_dict["last_sync_attempt"] = utc_now_iso()
                    target_file.write_text(
                        json.dumps(snapshot_dict, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                else:
                    snapshot_dict = SourceSnapshot(
                        source_id=source_id,
                        name=str(meta["name"]),
                        name_zh=str(meta["name_zh"]),
                        category=str(meta["category"]),
                        metric_name=str(meta["metric_name"]),
                        metric_unit=str(meta["metric_unit"]),
                        higher_is_better=bool(meta.get("higher_is_better", True)),
                        upstream_url=str(meta["upstream_url"]),
                        dataset_url=str(meta["dataset_url"]),
                        license_note=str(meta["license_note"]),
                        published_at=None,
                        fetched_at=utc_now_iso(),
                        status="error",
                        entries=[],
                        error_message="Source collection failed; see workflow logs.",
                    ).to_dict()
                    target_file.write_text(
                        json.dumps(snapshot_dict, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )

        active_snapshots.append(snapshot_dict)
        manifest_sources.append(
            {
                "id": source_id,
                "name": meta["name"],
                "name_zh": meta["name_zh"],
                "category": meta["category"],
                "pillar": meta.get("pillar"),
                "include_in_composite": bool(meta.get("include_in_composite", True)),
                "metric_name": meta["metric_name"],
                "metric_unit": meta["metric_unit"],
                "higher_is_better": bool(meta.get("higher_is_better", True)),
                "endpoint": meta["endpoint"],
                "upstream_url": meta["upstream_url"],
                "dataset_url": snapshot_dict.get("dataset_url", meta["dataset_url"]),
                "license_note": meta["license_note"],
                "status": snapshot_dict.get("status", "unknown"),
                "row_count": snapshot_dict.get("row_count", 0),
                "published_at": snapshot_dict.get("published_at"),
                "fetched_at": snapshot_dict.get("fetched_at"),
                "last_sync_attempt": snapshot_dict.get("last_sync_attempt"),
            }
        )

    logger.info(
        "HTTP summary: %d unique network requests, %d deduplicated cache hits",
        shared_http.network_requests_made,
        shared_http.cache_hits,
    )

    external_payload = {
        "schema_version": "2.0.0",
        "generated_at": utc_now_iso(),
        "external_leaderboards": catalog.get("external_reference_only", []),
    }
    (output_dir / "external_sources.json").write_text(
        json.dumps(external_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    unified_payload = build_unified_models(
        active_snapshots,
        catalog_meta=catalog_meta,
        pillar_weights=catalog.get("pillar_weights"),
    )
    (output_dir / "unified_models.json").write_text(
        json.dumps(unified_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest_payload = {
        "schema_version": "2.0.0",
        "generated_at": utc_now_iso(),
        "total_redistributable_sources": len(manifest_sources),
        "primary_composite_sources": sum(
            1 for s in manifest_sources if s["include_in_composite"]
        ),
        "unified_model_count": unified_payload["model_count"],
        "ranked_composite_count": unified_payload["ranked_composite_count"],
        "http_stats": {
            "unique_requests": shared_http.network_requests_made,
            "deduplicated_cache_hits": shared_http.cache_hits,
        },
        "endpoints": {
            "manifest": "/api/v1/manifest.json",
            "unified_models": "/api/v1/unified_models.json",
            "external_sources": "/api/v1/external_sources.json",
        },
        "sources": manifest_sources,
        "external_reference_only": catalog.get("external_reference_only", []),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync LLM leaderboards to static JSON files.")
    parser.add_argument(
        "--output",
        default="data/api/v1",
        help="Target directory for static JSON outputs (default: data/api/v1)",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        help="Optional subset of source IDs to fetch (e.g., arena_text livebench)",
    )
    parser.add_argument(
        "--offline-init",
        action="store_true",
        help="Initialize empty schema-compliant JSON skeletons without network calls.",
    )
    parser.add_argument(
        "--benchlm-snapshot",
        default=None,
        help="Optional path to pre-fetched BenchLM JSON response.",
    )
    args = parser.parse_args()
    raise SystemExit(
        run_collection(
            output_dir=Path(args.output),
            selected_sources=args.sources,
            offline_init=args.offline_init,
            benchlm_snapshot=Path(args.benchlm_snapshot) if args.benchlm_snapshot else None,
        )
    )


if __name__ == "__main__":
    main()
