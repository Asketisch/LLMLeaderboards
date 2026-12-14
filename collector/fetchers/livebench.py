from __future__ import annotations

import csv
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from collector.fetchers.base import BaseFetcher
from collector.models import LeaderboardEntry, SourceSnapshot, utc_now_iso

_DATA_DIR_RE = re.compile(r"(?:data/|[\"'])(202[5-9]\d{4})(?:[\"']|/table\.csv)")
_LEGACY_CSV_RE = re.compile(r"table_(202\d_\d{2}_\d{2})\.csv")
_SCRIPT_SRC_RE = re.compile(r'src=["\']([^"\']+\.js)["\']')


class LiveBenchFetcher(BaseFetcher):
    """Discovers and parses LiveBench 2.0 (/data/YYYYMMDD/table.csv + categories.json) in one pass."""

    BASE_SITE = "https://livebench.ai"

    def fetch(self) -> SourceSnapshot:
        csv_url, csv_text, categories_url, release_date = self._resolve_and_read_csv()

        categories_meta: Optional[Any] = None
        if categories_url:
            try:
                categories_meta = self.http.get_json(categories_url)
            except Exception:
                categories_meta = None

        entries = self.parse_csv_text(csv_text, categories_meta=categories_meta)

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
            published_at=release_date,
            fetched_at=utc_now_iso(),
            status="ok" if entries else "empty",
            entries=entries,
        )

    def _resolve_and_read_csv(self) -> Tuple[str, str, Optional[str], Optional[str]]:
        override = os.environ.get("LIVEBENCH_CSV_URL", "").strip()
        if override:
            cat_url = (
                override.replace("table.csv", "categories.json")
                if override.endswith("table.csv")
                else None
            )
            return override, self.http.get_text(override), cat_url, None

        html = self.http.get_text(f"{self.BASE_SITE}/")
        v2_dates = list(_DATA_DIR_RE.findall(html))
        v1_dates = list(_LEGACY_CSV_RE.findall(html))

        for js_path in _SCRIPT_SRC_RE.findall(html)[:5]:
            js_url = (
                js_path
                if js_path.startswith("http")
                else f"{self.BASE_SITE}/{js_path.lstrip('/')}"
            )
            js_text = self.http.get_text(js_url)
            v2_dates.extend(_DATA_DIR_RE.findall(js_text))
            v1_dates.extend(_LEGACY_CSV_RE.findall(js_text))

        valid_v2 = sorted(
            {d for d in v2_dates if 1 <= int(d[4:6]) <= 12 and 1 <= int(d[6:8]) <= 31},
            reverse=True,
        )
        for tag in valid_v2[:5]:
            candidate_csv = f"{self.BASE_SITE}/data/{tag}/table.csv"
            candidate_cat = f"{self.BASE_SITE}/data/{tag}/categories.json"
            try:
                csv_text = self.http.get_text(candidate_csv)
                if "," in csv_text and "\n" in csv_text:
                    formatted_date = f"{tag[:4]}-{tag[4:6]}-{tag[6:8]}"
                    return candidate_csv, csv_text, candidate_cat, formatted_date
            except Exception:
                continue

        if v1_dates:
            latest_v1 = sorted(set(v1_dates))[-1]
            v1_url = f"{self.BASE_SITE}/table_{latest_v1}.csv"
            return (
                v1_url,
                self.http.get_text(v1_url),
                f"{self.BASE_SITE}/categories_{latest_v1}.json",
                latest_v1.replace("_", "-"),
            )

        raise RuntimeError("Could not auto-discover LiveBench CSV URL from livebench.ai")

    def parse_csv_text(
        self, csv_text: str, categories_meta: Optional[Any] = None
    ) -> List[LeaderboardEntry]:
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        category_tasks, category_weights = self._extract_category_map(categories_meta)
        entries: List[LeaderboardEntry] = []

        for row in reader:
            if not row:
                continue
            model_name = str(row.get("model") or row.get("Model") or "").strip()
            if not model_name:
                continue

            raw_values: Dict[str, float] = {}
            explicit_overall: Optional[float] = None
            for col, raw_val in row.items():
                if not col or col.lower() in {"model", "organization", "provider", "link"}:
                    continue
                if raw_val is None or str(raw_val).strip() == "":
                    continue
                try:
                    val = float(str(raw_val).strip())
                except ValueError:
                    continue

                col_clean = col.strip()
                if col_clean.lower() in {"global average", "overall", "average", "score"}:
                    # 上游若已给出总分，优先采用，不再自行加权
                    explicit_overall = round(val, 2)
                else:
                    raw_values[col_clean] = val

            # 先按任务聚合分项；若 CSV 已是分项分（列名=分项名），直接复用
            category_scores: Dict[str, float] = {}
            if category_tasks:
                for cat_name, task_list in category_tasks.items():
                    present = [raw_values[t] for t in task_list if t in raw_values]
                    if present:
                        category_scores[cat_name] = round(sum(present) / len(present), 2)
                    elif cat_name in raw_values:
                        category_scores[cat_name] = raw_values[cat_name]
            elif category_weights:
                for cat_name in category_weights:
                    if cat_name in raw_values:
                        category_scores[cat_name] = raw_values[cat_name]

            if category_scores:
                weighted_sum = sum(
                    category_scores[c] * category_weights.get(c, 1.0)
                    for c in category_scores
                )
                weight_total = sum(
                    category_weights.get(c, 1.0) for c in category_scores
                )
                if explicit_overall is not None:
                    overall = explicit_overall
                elif weight_total > 0:
                    overall = round(weighted_sum / weight_total, 2)
                else:
                    continue
                metrics_out = category_scores
            else:
                metrics_out = {k: round(v, 2) for k, v in list(raw_values.items())[:8]}
                if explicit_overall is not None:
                    overall = explicit_overall
                elif raw_values:
                    # 无分项元数据时退化为等权平均，兼容旧 CSV
                    overall = round(sum(raw_values.values()) / len(raw_values), 2)
                else:
                    continue

            provider_hint = str(row.get("organization") or row.get("provider") or "")
            canonical_id, provider = self.normalizer.normalize(model_name, provider_hint)

            entries.append(
                LeaderboardEntry(
                    rank=0,
                    model_name=model_name,
                    canonical_id=canonical_id,
                    provider=provider,
                    score=overall,
                    metrics=metrics_out,
                )
            )

        entries.sort(key=lambda item: (-item.score, item.model_name))
        for idx, entry in enumerate(entries, start=1):
            entry.rank = idx
        return entries

    @staticmethod
    def _extract_category_map(
        categories_meta: Optional[Any],
    ) -> Tuple[Dict[str, List[str]], Dict[str, float]]:
        """解析 LiveBench categories.json。

        支持：
        - 顶层 `_overall_weights`（官方加权：Long Agentic×2, Coding/Design×1.5）
        - 分项内嵌 `weight`
        - 旧版无权重时默认等权 1.0
        """
        tasks_map: Dict[str, List[str]] = {}
        weights_map: Dict[str, float] = {}
        if not categories_meta:
            return tasks_map, weights_map

        overall_weights: Dict[str, float] = {}
        if isinstance(categories_meta, dict):
            raw_ow = categories_meta.get("_overall_weights")
            if isinstance(raw_ow, dict):
                for key, val in raw_ow.items():
                    if isinstance(val, (int, float)):
                        overall_weights[str(key)] = float(val)

            if isinstance(categories_meta.get("categories"), dict):
                source_dict = categories_meta["categories"]
            else:
                # 跳过以 _ 开头的元数据键，避免把 _overall_weights 当成分项
                source_dict = {
                    k: v
                    for k, v in categories_meta.items()
                    if not str(k).startswith("_")
                }

            for cat_name, spec in source_dict.items():
                cname = str(cat_name)
                if isinstance(spec, list):
                    tasks_map[cname] = [str(t) for t in spec]
                    weights_map[cname] = overall_weights.get(cname, 1.0)
                elif isinstance(spec, dict) and isinstance(spec.get("tasks"), list):
                    tasks_map[cname] = [str(t) for t in spec["tasks"]]
                    embedded = spec.get("weight")
                    if isinstance(embedded, (int, float)):
                        weights_map[cname] = float(embedded)
                    else:
                        weights_map[cname] = overall_weights.get(cname, 1.0)
        elif isinstance(categories_meta, list):
            for item in categories_meta:
                if isinstance(item, dict) and item.get("name") and isinstance(item.get("tasks"), list):
                    cname = str(item["name"])
                    tasks_map[cname] = [str(t) for t in item["tasks"]]
                    w = item.get("weight", 1.0)
                    weights_map[cname] = float(w) if isinstance(w, (int, float)) else 1.0

        # 补齐仅出现在官方权重表、尚未写入 weights_map 的分项
        for cat_name, weight in overall_weights.items():
            weights_map.setdefault(cat_name, weight)

        return tasks_map, weights_map
