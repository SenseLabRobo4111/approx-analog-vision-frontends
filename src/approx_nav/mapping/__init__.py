"""Phase 6 — 3D mapping degradation experiments.

Evaluates how approximate vision front-end degradation affects
3D reconstruction quality using 10 representative mapping algorithms.
"""

from __future__ import annotations

from approx_nav.mapping.algorithms import AVAILABLE_MAP_ALGORITHMS, build_mapper
from approx_nav.mapping.metrics import MappingMeter

__all__ = [
    "AVAILABLE_MAP_ALGORITHMS",
    "MappingMeter",
    "build_mapper",
]
