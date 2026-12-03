from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from collector.fetchers.arena import ArenaHuggingFaceFetcher
from collector.fetchers.livebench import LiveBenchFetcher
from collector.fetchers.llm2014 import LLM2014GitHubFetcher
from collector.fetchers.rank_leaderboard import RankLeaderboardFetcher
from collector.fetchers.tokenews import TokenewsPlansFetcher
from collector.main import _normalize_board_scores, build_unified_models, run_collection
from collector.models import SourceSnapshot
from collector.normalizer import ModelNormalizer


class CollectorPipelineTest(unittest.TestCase):
    def test_equal_raw_scores_have_equal_normalized_scores(self) -> None:
        scores = _normalize_board_scores({"a": 10, "b": 10, "c": 20})
        self.assertEqual(scores["a"], scores["b"])
        self.assertLess(scores["a"], scores["c"])

    def test_empty_fetch_preserves_previous_entries_and_marks_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            run_collection(output_dir=out, offline_init=True)
            path = out / "sources" / "arena_text.json"
            previous = json.loads(path.read_text())
            previous.update({"status": "ok", "fetched_at": "2025-01-01T00:00:00+00:00", "row_count": 1,
                             "entries": [{"canonical_id": "test-model", "model_name": "Test Model", "provider": "Other", "rank": 1, "score": 10}]})
            path.write_text(json.dumps(previous))

            class EmptyFetcher:
                def __init__(self, meta, normalizer, http=None):
                    self.meta = meta
                def fetch(self):
                    return SourceSnapshot(source_id="arena_text", name="Arena", name_zh="Arena", category="general", metric_name="Score", metric_unit="", higher_is_better=True, upstream_url="", dataset_url="", license_note="", published_at=None, fetched_at="2025-01-02T00:00:00+00:00", status="empty", entries=[])

            with patch.dict("collector.main.FETCHER_REGISTRY", {"arena": EmptyFetcher}):
                run_collection(output_dir=out, selected_sources=["arena_text"])
            result = json.loads(path.read_text())
            manifest = json.loads((out / "manifest.json").read_text())
            source = next(s for s in manifest["sources"] if s["id"] == "arena_text")
            self.assertEqual(result["status"], "stale")
            self.assertEqual(result["fetched_at"], "2025-01-01T00:00:00+00:00")
            self.assertEqual(result["entries"][0]["canonical_id"], "test-model")
            self.assertEqual(source["status"], "stale")
            self.assertIn("test-model", [m["canonical_id"] for m in json.loads((out / "unified_models.json").read_text())["models"]])

            class FailingFetcher(EmptyFetcher):
                def fetch(self):
                    raise RuntimeError("upstream unavailable")

            with patch.dict("collector.main.FETCHER_REGISTRY", {"arena": FailingFetcher}):
                run_collection(output_dir=out, selected_sources=["arena_text"])
            failed = json.loads(path.read_text())
            self.assertEqual(failed["status"], "stale")
            self.assertEqual(failed["entries"][0]["canonical_id"], "test-model")

    def setUp(self) -> None:
        aliases_path = (
            Path(__file__).resolve().parent.parent / "config" / "model_aliases.json"
        )
        self.normalizer = ModelNormalizer(aliases_path)
        self.dummy_meta = {
            "id": "test_source",
            "name": "Test Source",
            "name_zh": "测试榜单",
            "category": "general",
            "metric_name": "Score",
            "metric_unit": "points",
            "higher_is_better": True,
            "upstream_url": "https://example.org",
            "dataset_url": "https://example.org/data.json",
            "license_note": "MIT",
        }

    def test_model_normalizer_folds_efforts_versions_and_preserves_qwen_max(self) -> None:
        cid1, prov1 = self.normalizer.normalize("Gemini 4 Neon (High)", "google")
        cid2, prov2 = self.normalizer.normalize("gemini-4-neon")
        self.assertEqual(cid1, "gemini-4-neon")
        self.assertEqual(cid2, "gemini-4-neon")
        self.assertEqual(prov1, "Google")
        self.assertEqual(prov2, "Google")

        cid3, prov3 = self.normalizer.normalize("Opus 5.5 (low)")
        cid4, prov4 = self.normalizer.normalize("claude-opus-5-5")
        self.assertEqual(cid3, "claude-opus-5.5")
        self.assertEqual(cid4, "claude-opus-5.5")
        self.assertEqual(prov3, "Anthropic")
        self.assertEqual(prov4, "Anthropic")

        cid5, prov5 = self.normalizer.normalize("Fable 5.1 (xhigh ~Estimated)")
        self.assertEqual(cid5, "claude-fable-5.1")
        self.assertEqual(prov5, "Anthropic")

        cid6, prov6 = self.normalizer.normalize("Qwen4-Max (xhigh)")
        cid7, _ = self.normalizer.normalize("Qwen4 Max")
        self.assertEqual(cid6, "qwen4-max")
        self.assertEqual(cid7, "qwen4-max")
        self.assertEqual(prov6, "Alibaba / Qwen")

    def test_llm2014_code_v3_grade_parser(self) -> None:
        csv_sample = (
            "Model,Simple Model(H),Animation(J),Data Process(K),Optimization(Q),Scaffold,Think\n"
            "Opus 5.5 (max),Pass,4/A+($53.57),Perfect($33.44),Pending,Claude Code,1\n"
            "Qwen4-Max(xhigh),10/B(8.91),20/C(21.68),Skip,Failed,Claude Code,1\n"
        )
        fetcher = LLM2014GitHubFetcher(self.dummy_meta, self.normalizer)
        entries = fetcher.parse_csv(csv_sample, category="code_v3")
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].canonical_id, "claude-opus-5.5")
        self.assertGreater(entries[0].score, 85.0)
        self.assertEqual(entries[0].metrics["tasks_passed"], 3)
        self.assertEqual(entries[1].canonical_id, "qwen4-max")

    def test_livebench_csv_parser_computes_average(self) -> None:
        csv_sample = (
            "model,Coding,Reasoning,Math\n"
            "claude-3.5-sonnet-20241022,70.0,60.0,50.0\n"
            "gpt-4o-2024-11-20,60.0,55.0,50.0\n"
        )
        fetcher = LiveBenchFetcher(self.dummy_meta, self.normalizer)
        entries = fetcher.parse_csv_text(csv_sample)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].canonical_id, "claude-3.5-sonnet")
        self.assertEqual(entries[0].score, 60.0)
        self.assertEqual(entries[0].rank, 1)

    def test_arena_rows_parser_filters_overall_and_sorts(self) -> None:
        rows = [
            {
                "model_name": "gpt-4o-2024-11-20",
                "category": "overall",
                "rating": 1365.4,
                "rating_q975": 1370.4,
                "rating_q025": 1360.4,
                "num_battles": 12500,
            },
            {
                "model_name": "claude-3-5-sonnet-20241022",
                "category": "overall",
                "rating": 1368.2,
                "num_battles": 11000,
            },
        ]
        fetcher = ArenaHuggingFaceFetcher(self.dummy_meta, self.normalizer)
        entries = fetcher._parse_rows(rows)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].canonical_id, "claude-3.5-sonnet")

    def test_deduplicated_four_pillar_composite_excludes_reference_boards(self) -> None:
        rank_fetcher = RankLeaderboardFetcher(self.dummy_meta, self.normalizer)
        hle_entries, _ = rank_fetcher.parse_payload(
            {
                "lastUpdated": "2026-11-19",
                "models": [
                    {"name": "Claude Fable 5.2", "score": 74.3},
                    {"name": "Gemini 4 Neon", "score": 70.1},
                ],
            }
        )
        llm2014_fetcher = LLM2014GitHubFetcher(self.dummy_meta, self.normalizer)
        logic_entries = llm2014_fetcher.parse_records(
            [
                {"模型": "Gemini 4 Neon (High)", "中位分数": 68.5, "极限分数": 72.0},
                {"模型": "Claude Fable 5.2 (Max)", "中位分数": 65.0, "极限分数": 70.0},
            ],
            category="logic",
        )
        tk_fetcher = TokenewsPlansFetcher(self.dummy_meta, self.normalizer)
        tk_entries, _ = tk_fetcher.parse_explorer(
            {
                "generatedAt": "2026-11-25",
                "points": [
                    {
                        "model_display": "Gemini 4 Neon",
                        "vendor": "Google",
                        "plan": "Gemini Pro Plan",
                        "price_usd": 20,
                        "original_price": 145,
                        "currency": "CNY",
                        "data_date": "2026-11-25",
                        "monthly_tokens": 1000000,
                        "real_usd_per_mtok": 0.045,
                    }
                ],
            }
        )
        self.assertEqual(tk_entries[0].metrics["original_currency"], "CNY")
        self.assertEqual(tk_entries[0].metrics["original_price"], 145)
        self.assertEqual(tk_entries[0].metrics["data_date"], "2026-11-25")

        meta_map = {
            "rank_hle": {
                "pillar": "frontier_exam",
                "pillar_subweight": 1.0,
                "include_in_composite": True,
                "higher_is_better": True,
                "category": "reasoning",
            },
            "llm2014_logic": {
                "pillar": "private_rolling",
                "pillar_subweight": 1.0,
                "include_in_composite": True,
                "higher_is_better": True,
                "category": "reasoning",
            },
            "benchlm": {
                "pillar": None,
                "include_in_composite": False,
                "higher_is_better": True,
                "category": "reference",
            },
            "tokenews_plans": {
                "pillar": None,
                "include_in_composite": False,
                "higher_is_better": False,
                "category": "pricing",
            },
        }
        unified = build_unified_models(
            [
                {"source_id": "rank_hle", "entries": [e.to_dict() for e in hle_entries]},
                {"source_id": "llm2014_logic", "entries": [e.to_dict() for e in logic_entries]},
                {
                    "source_id": "benchlm",
                    "entries": [
                        {
                            "rank": 1,
                            "model_name": "OnlyOnBenchLM",
                            "canonical_id": "only-on-benchlm",
                            "provider": "Other",
                            "score": 99.9,
                        }
                    ],
                },
                {
                    "source_id": "tokenews_plans",
                    "higher_is_better": False,
                    "entries": [e.to_dict() for e in tk_entries],
                },
            ],
            catalog_meta=meta_map,
        )
        self.assertEqual(unified["ranked_composite_count"], 2)
        ref_only = [m for m in unified["models"] if m["canonical_id"] == "only-on-benchlm"][0]
        self.assertEqual(ref_only["pillars_covered"], 0)
        self.assertIsNone(ref_only["composite_rank"])

        neon = [m for m in unified["models"] if m["canonical_id"] == "gemini-4-neon"][0]
        self.assertEqual(neon["economics"]["best_sub_usd_1m"], 0.045)

    def test_offline_init_generates_complete_api_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "api" / "v1"
            code = run_collection(output_dir=out_path, offline_init=True)
            self.assertEqual(code, 0)
            manifest = json.loads((out_path / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_redistributable_sources"], 11)
            self.assertEqual(manifest["primary_composite_sources"], 8)


if __name__ == "__main__":
    unittest.main()
