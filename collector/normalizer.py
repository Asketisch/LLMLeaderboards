from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

# Parenthetical/bracketed variant annotations such as "(High)", "(max)", "[Beta]", "(20251101)"
_PAREN_GROUP_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
# Trailing date tokens like -2026-10-17, -20260910, -1017, -0829, -2507
_DATE_SUFFIX_RE = re.compile(
    r"-(?:20\d{2}-\d{2}-\d{2}|20\d{6}|20\d{4}|(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|2[4-9](?:0[1-9]|1[0-2]))$"
)
# Trailing effort / mode suffixes when written with hyphens instead of parentheses.
# Note: "-max" is intentionally NOT stripped here so official model families like Qwen4-Max stay intact
# while parenthetical "(max)" is already stripped by _PAREN_GROUP_RE.
_EFFORT_SUFFIX_RE = re.compile(
    r"-(?:xhigh|high|medium|low|minimal|thinking|non-thinking|think|codex-harness|default-fallback)+$"
)
# Hyphenated version numbers like claude-fable-5-2 -> claude-fable-5.2, gpt-6-1-sol -> gpt-6.1-sol
_HYPHEN_VER_RE = re.compile(r"(?<=[a-z])-(?P<maj>\d)-(?P<min>\d)(?=-|$)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9.\-+]+")

_CANONICAL_PROVIDERS: Dict[str, str] = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "deepseek": "DeepSeek",
    "alibaba": "Alibaba / Qwen",
    "alibaba / qwen": "Alibaba / Qwen",
    "qwen": "Alibaba / Qwen",
    "meta": "Meta",
    "xai": "xAI",
    "mistral": "Mistral",
    "zai": "Zhipu AI",
    "z.ai": "Zhipu AI",
    "zhipu": "Zhipu AI",
    "zhipu ai": "Zhipu AI",
    "moonshot": "Moonshot AI",
    "moonshot ai": "Moonshot AI",
    "bytedance": "ByteDance",
    "baidu": "Baidu",
    "minimax": "MiniMax",
    "01.ai": "01.AI",
    "zeroone-ai": "01.AI",
    "stepfun": "StepFun",
    "cohere": "Cohere",
    "tencent": "Tencent",
    "xiaomi": "Xiaomi",
    "nvidia": "NVIDIA",
    "amazon": "Amazon",
    "microsoft": "Microsoft",
    "allenai": "AllenAI",
    "ibm": "IBM",
    "meituan": "Meituan",
    "ant-group": "Ant Group",
    "inclusionai": "Ant Group",
    "huawei": "Huawei",
    "iflytek": "iFlytek",
    "synlan": "iFlytek",
    "upstage": "Upstage",
    "sensetime": "SenseTime",
    "thinky": "Thinking Machines",
    "thinking machines": "Thinking Machines",
    "poolside": "Poolside",
    "inception": "Inception",
    "inception-ai": "Inception",
    "openbmb": "OpenBMB",
}


class ModelNormalizer:
    """Maps heterogeneous upstream model names and effort variants to a base canonical_id."""

    def __init__(self, config_path: Path) -> None:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        self.provider_patterns: List[Dict[str, object]] = raw.get("provider_patterns", [])
        self.exact_aliases: Dict[str, str] = {
            k.lower(): v for k, v in raw.get("exact_aliases", {}).items()
        }
        self.prefix_rewrites: Dict[str, str] = raw.get("prefix_rewrites", {})
        self.strip_suffixes: List[str] = raw.get("strip_suffixes", [])

    def normalize(self, raw_name: str, explicit_provider: str = "") -> Tuple[str, str]:
        cleaned = raw_name.strip()
        # Remove parenthetical effort/date tags so "Gemini 4 Neon (High)" aligns with "gemini-4-neon"
        without_parens = _PAREN_GROUP_RE.sub(" ", cleaned).strip()
        lowered = without_parens.lower()

        org_hint = ""
        if "/" in lowered:
            org_part, lowered = lowered.split("/", 1)
            org_hint = org_part.strip()

        slug = _NON_ALNUM_RE.sub("-", lowered).strip("-")
        slug = _HYPHEN_VER_RE.sub(r"-\g<maj>.\g<min>", slug)

        for src_prefix, dst_prefix in self.prefix_rewrites.items():
            if slug.startswith(src_prefix):
                slug = dst_prefix + slug[len(src_prefix) :]
                break

        # Iteratively strip dates, preview markers, and hyphenated effort tags
        changed = True
        while changed:
            changed = False
            new_slug = _DATE_SUFFIX_RE.sub("", slug)
            new_slug = _EFFORT_SUFFIX_RE.sub("", new_slug)
            for suffix in self.strip_suffixes:
                if new_slug.endswith(suffix) and len(new_slug) > len(suffix) + 2:
                    new_slug = new_slug[: -len(suffix)]
            if new_slug != slug and new_slug:
                slug = new_slug
                changed = True

        canonical = self.exact_aliases.get(slug, slug)
        provider = self.canonicalize_provider(
            explicit_provider.strip() or self._infer_provider(canonical, org_hint)
        )
        return canonical, provider

    @staticmethod
    def canonicalize_provider(raw_provider: str) -> str:
        cleaned = raw_provider.strip()
        if not cleaned:
            return "Other"
        mapped = _CANONICAL_PROVIDERS.get(cleaned.lower())
        if mapped:
            return mapped
        return cleaned

    def _infer_provider(self, canonical_id: str, org_hint: str) -> str:
        probe = f"{org_hint}-{canonical_id}" if org_hint else canonical_id
        for rule in self.provider_patterns:
            provider = str(rule["provider"])
            patterns = rule.get("patterns", [])
            if isinstance(patterns, list):
                for pat in patterns:
                    if str(pat).lower() in probe:
                        return provider
        if org_hint:
            return _CANONICAL_PROVIDERS.get(org_hint.lower(), org_hint.capitalize())
        return "Other"
