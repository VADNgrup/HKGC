"""TAMA surface normalization, symmetric identity similarity, and weighted neighborhood."""

import json
import math
import re
from typing import Dict, List, Optional, Set

INVALID_ALIAS_VALUES = frozenset(
    {"NONE", "UNKNOWN", "NULL", "N/A", "NA", "KHÔNG RÕ", "KHONG RO", "-"}
)

PERSON_TITLE_PREFIXES = (
    "CHỦ TỊCH",
    "TỔNG THỐNG",
    "THỦ TƯỚNG",
    "ĐẠI TƯỚNG",
    "TRUNG TƯỚNG",
    "THIẾU TƯỚNG",
    "TƯỚNG",
    "ĐẠI TÁ",
    "TRUNG TÁ",
    "THIẾU TÁ",
    "HOÀNG ĐẾ",
    "VUA",
    "ĐỒNG CHÍ",
    "BÁC",
    "ÔNG",
    "BÀ",
    "CỤ",
)


def clean_alternate_names(alternate_names: Optional[object]) -> List[str]:
    """Normalizes and removes placeholder alias tokens such as NONE or UNKNOWN."""
    if not alternate_names:
        return []
    raw_items: List[str] = []
    if isinstance(alternate_names, list):
        raw_items = [str(item) for item in alternate_names]
    elif isinstance(alternate_names, str):
        stripped = alternate_names.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    raw_items = [str(item) for item in parsed]
                else:
                    raw_items = [stripped]
            except Exception:
                raw_items = [a for a in stripped.split(",")]
        else:
            raw_items = [a for a in stripped.split(",")]
    else:
        raw_items = [str(alternate_names)]

    cleaned: List[str] = []
    seen = set()
    for item in raw_items:
        val = str(item).strip().strip("\"'")
        if not val or val.upper() in INVALID_ALIAS_VALUES or val in seen:
            continue
        seen.add(val)
        cleaned.append(val)
    return cleaned


def strip_person_title(surface: str) -> str:
    """Strips up to two leading historical Vietnamese titles/ranks from a PERSON surface."""
    normalized = " ".join(str(surface).upper().split())
    for _ in range(2):
        stripped = False
        for prefix in PERSON_TITLE_PREFIXES:
            token_prefix = prefix + " "
            if normalized.startswith(token_prefix):
                remainder = normalized[len(token_prefix) :].strip()
                if remainder:
                    normalized = remainder
                    stripped = True
                    break
        if not stripped:
            break
    return normalized


def surface_variants(
    name: str,
    alternate_names: Optional[object],
    allow_person_title_strip: bool = False,
) -> List[Set[str]]:
    """Builds deduplicated token sets for a node's primary name and cleaned aliases."""
    surfaces: List[str] = []
    main_name = str(name or "").strip().strip("\"'")
    if main_name and main_name.upper() not in INVALID_ALIAS_VALUES:
        surfaces.append(main_name)
    surfaces.extend(clean_alternate_names(alternate_names))

    variants: List[Set[str]] = []
    seen_sets = set()
    for surface in surfaces:
        tokens = set(re.findall(r"\w+", surface.upper()))
        if tokens:
            key = frozenset(tokens)
            if key not in seen_sets:
                seen_sets.add(key)
                variants.append(tokens)
        if allow_person_title_strip:
            stripped_surface = strip_person_title(surface)
            stripped_tokens = set(re.findall(r"\w+", stripped_surface))
            if stripped_tokens:
                key = frozenset(stripped_tokens)
                if key not in seen_sets:
                    seen_sets.add(key)
                    variants.append(stripped_tokens)
    return variants


def identity_similarity_v2(
    name_a: str,
    alts_a: Optional[object],
    name_b: str,
    alts_b: Optional[object],
    type_a: str = "",
    type_b: str = "",
) -> float:
    """
    Computes symmetric per-surface Jaccard similarity with placeholder filtering
    and optional historical title stripping for PERSON entities.
    """
    norm_type_a = (type_a or "").strip().upper()
    norm_type_b = (type_b or "").strip().upper()
    allow_title_strip = (
        (norm_type_a == "PERSON" and norm_type_b in {"PERSON", "", "UNKNOWN"})
        or (norm_type_b == "PERSON" and norm_type_a in {"PERSON", "", "UNKNOWN"})
    )
    variants_a = surface_variants(name_a, alts_a, allow_person_title_strip=allow_title_strip)
    variants_b = surface_variants(name_b, alts_b, allow_person_title_strip=allow_title_strip)
    if not variants_a or not variants_b:
        return 0.0

    best = 0.0
    for ta in variants_a:
        for tb in variants_b:
            union_size = len(ta | tb)
            if union_size > 0:
                score = len(ta & tb) / union_size
                if score > best:
                    best = score
    return best


def adamic_adar_weight(degree: int) -> float:
    """Computes smoothed Adamic-Adar weight 1 / log2(2 + degree) to downweight hubs."""
    return 1.0 / math.log2(2.0 + max(0, int(degree)))


def weighted_neighbourhood_similarity(
    neighbors_a: Set[str],
    neighbors_b: Set[str],
    node_degrees: Optional[Dict[str, int]] = None,
    prior: float = 0.20,
) -> float:
    """
    Computes smoothed Adamic-Adar weighted Jaccard similarity over shared neighbors:
      sum_{v in A & B} w(v) / (sum_{v in A | B} w(v) + prior)
    """
    if not neighbors_a or not neighbors_b:
        return 0.0

    inter = neighbors_a & neighbors_b
    if not inter:
        return 0.0

    union = neighbors_a | neighbors_b
    deg_map = node_degrees or {}
    w_inter = sum(adamic_adar_weight(deg_map.get(v, 0)) for v in inter)
    w_union = sum(adamic_adar_weight(deg_map.get(v, 0)) for v in union)
    denom = w_union + max(0.0, float(prior))
    return w_inter / denom if denom > 0 else 0.0


_clean_alternate_names = clean_alternate_names
_strip_person_title = strip_person_title
_surface_variants = surface_variants
_identity_similarity_v2 = identity_similarity_v2
