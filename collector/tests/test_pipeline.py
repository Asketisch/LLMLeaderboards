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
        # Pending 计入暂估，不把待测当 0 分
        self.assertEqual(entries[0].metrics["score_status"], "provisional")
        self.assertEqual(entries[0].metrics["tasks_pending"], 1)
        self.assertEqual(entries[1].canonical_id, "qwen4-max")
        # Skip/Failed 视为已结算 0 分，整行可进综合
        self.assertEqual(entries[1].metrics["score_status"], "final")
        self.assertEqual(entries[1].metrics["tasks_settled"], 4)

    def test_llm2014_timeout_marks_provisional_not_zero(self) -> None:
        """Timeout 等无法判定结果应标 provisional，不得当成失败 0 分拉低均分。"""
        score, metrics = LLM2014GitHubFetcher._extract_code_v3_score(
            {
                "Model": "MiniMax-M4 (max)",
                "Simple": "Pass",
                "Metal": "Timeout(132.23)",
                "Science": "7/A",
            }
        )
        self.assertIsNotNone(score)
        self.assertGreater(float(score), 70.0)
        self.assertEqual(metrics["score_status"], "provisional")
        self.assertEqual(metrics["tasks_unresolved"], 1)
        self.assertEqual(metrics["tasks_settled"], 2)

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

    def test_livebench_applies_official_overall_weights(self) -> None:
        """无显式总分时，应读取顶层 _overall_weights（Long Agentic×2, Coding/Design×1.5）。"""
        csv_sample = (
            "model,Long Agentic,Reasoning,Coding,Browser,Data Analysis,Research,Design\n"
            "gemini-4-neon,82.6,89.6,89.7,95.6,85.3,94.5,81.5\n"
            "gpt-6.3-astra,74.4,90.1,89.1,96.6,82.9,86.8,84.3\n"
        )
        categories = {
            "Long Agentic": ["long_agentic"],
            "Reasoning": ["reasoning"],
            "Coding": ["coding"],
            "Browser": ["browser"],
            "Data Analysis": ["data_analysis"],
            "Research": ["research"],
            "Design": ["design"],
            "_overall_weights": {
                "Long Agentic": 2.0,
                "Coding": 1.5,
                "Design": 1.5,
            },
        }
        fetcher = LiveBenchFetcher(self.dummy_meta, self.normalizer)
        entries = fetcher.parse_csv_text(csv_sample, categories_meta=categories)
        by_id = {e.canonical_id: e for e in entries}
        # 官方加权均分，而非七项等权
        self.assertEqual(by_id["gemini-4-neon"].score, 87.44)
        self.assertEqual(by_id["gpt-6.3-astra"].score, 85.03)
        self.assertEqual(by_id["gemini-4-neon"].rank, 1)

    def test_livebench_prefers_explicit_overall_over_weights(self) -> None:
        csv_sample = (
            "model,Global Average,Coding,Design,Long Agentic\n"
            "model-a,99.0,10.0,10.0,10.0\n"
        )
        categories = {
            "Coding": ["coding"],
            "Design": ["design"],
            "Long Agentic": ["long_agentic"],
            "_overall_weights": {"Coding": 1.5, "Design": 1.5, "Long Agentic": 2.0},
        }
        fetcher = LiveBenchFetcher(self.dummy_meta, self.normalizer)
        entries = fetcher.parse_csv_text(csv_sample, categories_meta=categories)
        self.assertEqual(entries[0].score, 99.0)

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

    def test_provisional_scores_excluded_from_board_normalization(self) -> None:
        """含 Pending 的工程分可展示，但不进入该榜归一化，也不抬高综合分。"""
        meta_map = {
            "llm2014_code": {
                "pillar": "private_rolling",
                "pillar_subweight": 1.0,
                "include_in_composite": True,
                "higher_is_better": True,
                "category": "coding",
            },
            "livebench": {
                "pillar": "objective_agentic",
                "pillar_subweight": 1.0,
                "include_in_composite": True,
                "higher_is_better": True,
                "category": "general",
            },
        }
        unified = build_unified_models(
            [
                {
                    "source_id": "llm2014_code",
                    "entries": [
                        {
                            "rank": 1,
                            "model_name": "Gemini 4 Neon",
                            "canonical_id": "gemini-4-neon",
                            "provider": "Google",
                            "score": 99.0,
                            "metrics": {"score_status": "provisional", "tasks_pending": 2},
                        },
                        {
                            "rank": 2,
                            "model_name": "GPT-6.3 Astra",
                            "canonical_id": "gpt-6.3-astra",
                            "provider": "OpenAI",
                            "score": 65.0,
                            "metrics": {"score_status": "final", "tasks_pending": 0},
                        },
                    ],
                },
                {
                    "source_id": "livebench",
                    "entries": [
                        {
                            "rank": 1,
                            "model_name": "Gemini 4 Neon",
                            "canonical_id": "gemini-4-neon",
                            "provider": "Google",
                            "score": 88.0,
                        },
                        {
                            "rank": 2,
                            "model_name": "GPT-6.3 Astra",
                            "canonical_id": "gpt-6.3-astra",
                            "provider": "OpenAI",
                            "score": 86.0,
                        },
                    ],
                },
            ],
            catalog_meta=meta_map,
        )
        by_id = {m["canonical_id"]: m for m in unified["models"]}
        # 展示仍保留暂估工程分
        self.assertEqual(by_id["gemini-4-neon"]["scores"]["llm2014_code"], 99.0)
        self.assertIn("llm2014_code", by_id["gemini-4-neon"].get("provisional_sources", []))
        # Neon 的工程暂估分不进 private_rolling；Astra 正式分可撑起该维
        self.assertNotIn("private_rolling", by_id["gemini-4-neon"]["pillar_scores"])
        self.assertIn("private_rolling", by_id["gpt-6.3-astra"]["pillar_scores"])
        self.assertIn("sources_used", by_id["gpt-6.3-astra"]["composite_breakdown"])
        self.assertIn(
            "llm2014_code",
            by_id["gemini-4-neon"]["composite_breakdown"]["provisional_sources_excluded"],
        )

    def test_provider_label_swap_does_not_change_composite(self) -> None:
        """交换厂商标签不得改变综合分（无厂商特判加权）。"""
        meta_map = {
            "livebench": {
                "pillar": "objective_agentic",
                "pillar_subweight": 1.0,
                "include_in_composite": True,
                "higher_is_better": True,
                "category": "general",
            },
            "arena_coding": {
                "pillar": "human_preference",
                "pillar_subweight": 1.0,
                "include_in_composite": True,
                "higher_is_better": True,
                "category": "coding",
            },
        }
        base_entries = [
            {
                "source_id": "livebench",
                "entries": [
                    {
                        "rank": 1,
                        "model_name": "Model A",
                        "canonical_id": "model-a",
                        "provider": "Google",
                        "score": 90.0,
                    },
                    {
                        "rank": 2,
                        "model_name": "Model B",
                        "canonical_id": "model-b",
                        "provider": "OpenAI",
                        "score": 80.0,
                    },
                ],
            },
            {
                "source_id": "arena_coding",
                "entries": [
                    {
                        "rank": 1,
                        "model_name": "Model A",
                        "canonical_id": "model-a",
                        "provider": "Google",
                        "score": 1700.0,
                    },
                    {
                        "rank": 2,
                        "model_name": "Model B",
                        "canonical_id": "model-b",
                        "provider": "OpenAI",
                        "score": 1600.0,
                    },
                ],
            },
        ]
        swapped = json.loads(json.dumps(base_entries))
        for snap in swapped:
            for entry in snap["entries"]:
                entry["provider"] = (
                    "OpenAI" if entry["provider"] == "Google" else "Google"
                )

        base = build_unified_models(base_entries, catalog_meta=meta_map)
        alt = build_unified_models(swapped, catalog_meta=meta_map)
        base_scores = {
            m["canonical_id"]: m["composite_score"] for m in base["models"] if m["composite_rank"]
        }
        alt_scores = {
            m["canonical_id"]: m["composite_score"] for m in alt["models"] if m["composite_rank"]
        }
        self.assertEqual(base_scores, alt_scores)

    def test_methodology_documents_effective_weights_and_external_reference(self) -> None:
        unified = build_unified_models(
            [
                {
                    "source_id": "livebench",
                    "entries": [
                        {
                            "rank": 1,
                            "model_name": "A",
                            "canonical_id": "a",
                            "provider": "Other",
                            "score": 10,
                        },
                        {
                            "rank": 2,
                            "model_name": "B",
                            "canonical_id": "b",
                            "provider": "Other",
                            "score": 9,
                        },
                    ],
                },
                {
                    "source_id": "rank_hle",
                    "entries": [
                        {
                            "rank": 1,
                            "model_name": "A",
                            "canonical_id": "a",
                            "provider": "Other",
                            "score": 50,
                        },
                        {
                            "rank": 2,
                            "model_name": "B",
                            "canonical_id": "b",
                            "provider": "Other",
                            "score": 40,
                        },
                    ],
                },
            ],
            catalog_meta={
                "livebench": {
                    "pillar": "objective_agentic",
                    "pillar_subweight": 1.0,
                    "include_in_composite": True,
                    "category": "general",
                },
                "rank_hle": {
                    "pillar": "frontier_exam",
                    "pillar_subweight": 1.0,
                    "include_in_composite": True,
                    "category": "reasoning",
                },
            },
        )
        method = unified["methodology"]
        self.assertIn("provisional", method["description"].lower())
        self.assertIn("reference-only", method["description"].lower())
        self.assertEqual(method["provisional_policy"], "exclude_from_board_normalization")
        model_a = next(m for m in unified["models"] if m["canonical_id"] == "a")
        breakdown = model_a["composite_breakdown"]
        self.assertAlmostEqual(
            sum(breakdown["effective_pillar_weights"].values()), 1.0, places=3
        )
        self.assertEqual(breakdown["confidence_factor"], 0.96)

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
