from __future__ import annotations

import csv
import io
import re
from typing import Any, Dict, List, Optional, Tuple

from collector.fetchers.base import BaseFetcher
from collector.models import LeaderboardEntry, SourceSnapshot, utc_now_iso

# Mirrors llm2014/llm_benchmark assets/benchmark-domain.js CODE_V3_GRADE_ORDER & CODE_V3_CELL_PATTERN
_CODE_V3_GRADE_POINTS: Dict[str, float] = {
    "PERFECT": 100.0,
    "PASS": 90.0,
    "A+": 80.0,
    "A": 70.0,
    "B+": 60.0,
    "B": 50.0,
    "C+": 40.0,
    "C": 30.0,
    "D+": 20.0,
    "D": 10.0,
}
_CODE_V3_CELL_RE = re.compile(
    r"^(?:(?P<deduct>[^/()]+?)/)?(?P<grade>Perfect|[ABCD][+-]?)(?:\(\s*(?P<cost>[¥￥$]?\s*-?\d[\d,]*(?:\.\d+)?)\s*\))?$",
    re.IGNORECASE,
)
_CNY_PER_USD = 6.7


class LLM2014GitHubFetcher(BaseFetcher):
    """Fetches latest monthly CSVs (logic & code_v3) from LLM2014 via a single cached datasets.json."""

    def fetch(self) -> SourceSnapshot:
        page_url = str(self.meta["upstream_url"]).rstrip("/")
        manifest_url = str(self.meta["dataset_url"])
        target_cat = str(self.meta.get("dataset_category") or "logic")

        manifest = self.http.get_json(manifest_url)
        latest_ds = self._pick_latest_dataset(manifest.get("datasets", []), target_cat)
        if not latest_ds:
            raise RuntimeError(f"No dataset found for category='{target_cat}' in {manifest_url}")

        csv_rel = str(latest_ds["csv"]).lstrip("/")
        csv_url = f"{page_url}/{csv_rel}"
        csv_text = self.http.get_text(csv_url)
        entries = self.parse_csv(csv_text, target_cat)

        return SourceSnapshot(
            source_id=str(self.meta["id"]),
            name=str(self.meta["name"]),
            name_zh=str(self.meta["name_zh"]),
            category=str(self.meta["category"]),
            metric_name=str(self.meta["metric_name"]),
            metric_unit=str(self.meta["metric_unit"]),
            higher_is_better=True,
            upstream_url=str(self.meta["upstream_url"]),
            dataset_url=csv_url,
            license_note=str(self.meta["license_note"]),
            published_at=str(latest_ds.get("reportDate") or "") or None,
            fetched_at=utc_now_iso(),
            status="ok" if entries else "empty",
            entries=entries,
        )

    @staticmethod
    def _pick_latest_dataset(
        datasets: List[Dict[str, Any]], category: str
    ) -> Optional[Dict[str, Any]]:
        candidates = [
            d
            for d in datasets
            if isinstance(d, dict)
            and d.get("category") == category
            and int(d.get("tableIndex", 0)) == 0
            and d.get("csv")
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda d: str(d.get("reportDate") or ""))
        return candidates[-1]

    def parse_csv(self, csv_text: str, category: str) -> List[LeaderboardEntry]:
        reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff").strip()))
        rows = [dict(r) for r in reader]
        return self.parse_records(rows, category=category)

    def parse_records(
        self, payload: Any, category: str = "logic"
    ) -> List[LeaderboardEntry]:
        records: List[Dict[str, Any]] = []
        if isinstance(payload, list):
            records = [r for r in payload if isinstance(r, dict)]
        elif isinstance(payload, dict):
            for key in ("rows", "models", "results", "data", "leaderboard", "scores"):
                val = payload.get(key)
                if isinstance(val, list) and val and isinstance(val[0], dict):
                    records = val
                    break

        entries: List[LeaderboardEntry] = []
        for row in records:
            model_name = str(
                row.get("模型")
                or row.get("Model")
                or row.get("model")
                or row.get("name")
                or ""
            ).strip()
            if not model_name:
                continue

            if category == "code_v3":
                score, metrics = self._extract_code_v3_score(row)
            else:
                score, metrics = self._extract_numeric_score(row)

            if score is None:
                continue

            canonical_id, provider = self.normalizer.normalize(
                model_name, str(row.get("provider") or row.get("vendor") or "")
            )
            entries.append(
                LeaderboardEntry(
                    rank=0,
                    model_name=model_name,
                    canonical_id=canonical_id,
                    provider=provider,
                    score=score,
                    metrics=metrics,
                )
            )

        entries.sort(key=lambda item: (-item.score, item.model_name))
        for idx, entry in enumerate(entries, start=1):
            entry.rank = idx
        return entries

    @staticmethod
    def _extract_numeric_score(
        row: Dict[str, Any]
    ) -> Tuple[Optional[float], Dict[str, Any]]:
        metrics: Dict[str, Any] = {}
        skip_cols = {"模型", "Model", "model", "name", "model_name", "变更", "Scaffold", "发布时间"}

        for k, v in row.items():
            if not k or k in skip_cols or v in (None, "", "-"):
                continue
            val_str = str(v).strip().lstrip("$¥￥").replace(",", "").rstrip("%")
            try:
                fval = round(float(val_str), 2)
            except ValueError:
                continue
            metrics[k.strip()] = fval

        for primary_key in ("中位分数", "median", "median_score", "多轮总分", "total", "score", "极限分数"):
            if primary_key in metrics:
                return metrics[primary_key], metrics

        return None, metrics

    @classmethod
    def _extract_code_v3_score(
        cls, row: Dict[str, Any]
    ) -> Tuple[Optional[float], Dict[str, Any]]:
        """按 LLM2014 code_v3 等级计分。

        等级：Perfect=100, Pass=90, A+=80 … D=10；Failed/Skip=0。
        Pending / Timeout / 无法解析的单元格记为未结算：仍可算出暂估均分供展示，
        但会标记 score_status=provisional，综合榜归一化时排除该条。
        """
        aux_cols = {"模型", "model", "name", "scaffold", "ide/cli", "think", "unprompted", "总扣分"}
        task_points: List[float] = []
        passed_count = 0
        pending_count = 0
        unresolved_count = 0
        tasks_total = 0
        total_cost_usd = 0.0
        has_cost = False
        compact_grades: Dict[str, Any] = {}

        for raw_col, raw_val in row.items():
            if not raw_col:
                continue
            col = raw_col.strip()
            if col.lower() in aux_cols:
                continue
            cell = str(raw_val or "").strip()
            if not cell:
                continue

            tasks_total += 1
            lower_cell = cell.lower()

            # 待测：不计入均分分母，标记暂估
            if lower_cell.startswith("pending"):
                pending_count += 1
                compact_grades[col] = "Pending"
                continue

            if lower_cell == "pass":
                task_points.append(90.0)
                passed_count += 1
                compact_grades[col] = "Pass"
                continue
            if lower_cell == "skip":
                # Skip 视为已结算的 0 分
                task_points.append(0.0)
                compact_grades[col] = "Skip"
                continue
            if lower_cell.startswith("failed"):
                task_points.append(0.0)
                compact_grades[col] = "Failed"
                continue

            m = _CODE_V3_CELL_RE.match(cell)
            if m:
                grade_raw = m.group("grade")
                grade_key = "PERFECT" if grade_raw.lower() == "perfect" else grade_raw.upper()
                base_pts = _CODE_V3_GRADE_POINTS.get(grade_key, 0.0)
                deduct_str = (m.group("deduct") or "").strip()
                deduct_val = 0.0
                if deduct_str:
                    try:
                        deduct_val = float(deduct_str)
                    except ValueError:
                        deduct_val = 0.0
                pts = max(1.0, base_pts - min(4.0, deduct_val * 0.08))
                task_points.append(pts)
                passed_count += 1
                label_grade = "Perfect" if grade_key == "PERFECT" else grade_key
                compact_grades[col] = f"{deduct_str}/{label_grade}" if deduct_str else label_grade

                cost_raw = (m.group("cost") or "").strip()
                if cost_raw:
                    is_usd = cost_raw.startswith("$")
                    num_str = cost_raw.lstrip("$¥￥").replace(",", "").strip()
                    try:
                        amt = float(num_str)
                        total_cost_usd += amt if is_usd else (amt / _CNY_PER_USD)
                        has_cost = True
                    except ValueError:
                        pass
                continue

            # Timeout 等无法判定结果：不进分母，标记暂估
            unresolved_count += 1
            compact_grades[col] = cell[:32]

        if not task_points and pending_count == 0 and unresolved_count == 0:
            return None, {}
        if not task_points:
            return None, {
                "tasks_total": tasks_total,
                "tasks_settled": 0,
                "tasks_pending": pending_count,
                "tasks_unresolved": unresolved_count,
                "tasks_passed": 0,
                "score_status": "provisional",
            }

        overall = round(sum(task_points) / len(task_points), 2)
        is_provisional = pending_count > 0 or unresolved_count > 0
        metrics: Dict[str, Any] = {
            "tasks_total": tasks_total,
            "tasks_settled": len(task_points),
            "tasks_pending": pending_count,
            "tasks_unresolved": unresolved_count,
            "tasks_passed": passed_count,
            # final=全部题目已结算；provisional=仍有 Pending/异常，仅供展示
            "score_status": "provisional" if is_provisional else "final",
        }
        scaffold = str(row.get("Scaffold") or row.get("IDE/CLI") or "").strip()
        if scaffold:
            metrics["scaffold"] = scaffold
        if has_cost:
            metrics["eval_cost_usd"] = round(total_cost_usd, 2)
        for k, v in list(compact_grades.items())[:5]:
            metrics[k] = v

        return overall, metrics
