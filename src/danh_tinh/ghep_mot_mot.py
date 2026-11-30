"""Ghép một-một track hai camera và gán ID toàn cục (bước G).

Ghép một-một bằng Hungarian trên chi phí 1 − điểm; cặp có điểm < match_threshold bị loại,
track không ghép được nhận global_id = −1 ("không khớp ai", XLA 3.2).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.chung.ghep_cap import assign


def assign_global_ids(ids_a: Sequence[int], ids_b: Sequence[int], similarity: np.ndarray, threshold: float) -> list[tuple[str, int, int]]:
    """Ghép một-một bằng Hungarian trên 1 − điểm; trả về các dòng (cam, track_id, global_id)."""
    pairs = assign(1.0 - np.nan_to_num(similarity, nan=0.0), max_cost=1.0 - threshold)
    rows = []
    matched_a, matched_b = {}, {}
    for global_id, (i, j) in enumerate(pairs, start=1):
        matched_a[ids_a[i]] = global_id
        matched_b[ids_b[j]] = global_id
    rows += [("cam_a", track_id, matched_a.get(track_id, -1)) for track_id in ids_a]
    rows += [("cam_b", track_id, matched_b.get(track_id, -1)) for track_id in ids_b]
    return rows
