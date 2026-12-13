"""Topology-Aware Multi-Context Alignment (TAMA)."""

from .aligner import TAMAEntityAligner
from .similarity import (
    INVALID_ALIAS_VALUES,
    PERSON_TITLE_PREFIXES,
    adamic_adar_weight,
    clean_alternate_names,
    identity_similarity_v2,
    strip_person_title,
    surface_variants,
    weighted_neighbourhood_similarity,
)

__all__ = [
    "TAMAEntityAligner",
    "INVALID_ALIAS_VALUES",
    "PERSON_TITLE_PREFIXES",
    "adamic_adar_weight",
    "clean_alternate_names",
    "identity_similarity_v2",
    "strip_person_title",
    "surface_variants",
    "weighted_neighbourhood_similarity",
]
