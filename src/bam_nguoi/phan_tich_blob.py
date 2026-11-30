"""Phân loại detection TRƯỚC khi ghép với track (XLA 2.3).

- Blob tách: một người bị vỡ thành nhiều detection (ví dụ thân và chân rời nhau). Nhận ra
  khi có từ 2 detection nằm phần lớn trong box dự đoán của CÙNG MỘT track và không thuộc
  track nào khác. Các detection đó được gộp lại thành một box bao chung.
- Blob gộp: một detection chứa từ 2 người. Nhận ra khi có từ 2 track mà tâm box dự đoán
  nằm trong detection và phần lớn box dự đoán (≥ merge_coverage) nằm trong detection.
  Detection đó bị loại khỏi bước ghép; các track liên quan chuyển sang trạng thái merged.
- Track mảnh: hai track cùng nằm trong một detection, xếp trên – dưới và gần như không chồng
  nhau theo chiều dọc (một track chỉ có đầu, một track chỉ có chân). Đó là hai mảnh của cùng
  một người từng bị tách; track trẻ hơn bị bỏ, không tính là blob gộp.
- Còn lại là detection sạch.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.chung.hop import Box, center, coverage, stacked_vertically, union_box


def center_inside(box: Sequence[float], container: Sequence[float]) -> bool:
    """Tâm của `box` có nằm trong `container` không."""
    cx, cy = center(box)
    left, top, width, height = container
    return left <= cx <= left + width and top <= cy <= top + height


def join_split_detections(detections: Sequence[Box], predicted: Mapping[int, Box], min_coverage: float,
                          min_horizontal_overlap: float = 0.5) -> list[Box]:
    """Gộp các mảnh detection thuộc cùng một track dự đoán thành một box.

    Chỉ gộp khi các mảnh nằm chồng theo chiều dọc (thân trên – chân), không gộp hai mảnh nằm
    ngang hàng, vì đó thường là hai người đi cạnh nhau. `min_horizontal_overlap` là tỉ lệ chồng
    ngang tối thiểu (so với bề rộng mảnh hẹp hơn) để coi hai mảnh nằm trên dưới nhau.
    """
    owner: dict[int, int] = {}
    for index, detection in enumerate(detections):
        owners = [tid for tid, box in predicted.items() if coverage(detection, box) >= min_coverage]
        if len(owners) == 1:
            owner[index] = owners[0]
    groups: dict[int, list[int]] = {}
    for index, track_id in owner.items():
        groups.setdefault(track_id, []).append(index)
    groups = {tid: members for tid, members in groups.items()
              if all(stacked_vertically(detections[i], detections[j], min_horizontal_overlap) for i in members for j in members if i < j)}
    joined = {i for members in groups.values() if len(members) >= 2 for i in members}
    result = [d for i, d in enumerate(detections) if i not in joined]
    result += [union_box([detections[i] for i in members]) for members in groups.values() if len(members) >= 2]
    return result


def vertical_overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Phần chung theo chiều dọc, chia cho chiều cao box thấp hơn (0–1)."""
    overlap = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0.0, overlap) / max(min(a[3], b[3]), 1.0)


def find_fragments(detections: Sequence[Box], predicted: Mapping[int, Box], min_coverage: float,
                   max_vertical_overlap: float) -> set[int]:
    """Track nào chỉ là mảnh thừa của một track khác (cùng một người), cần bỏ.

    Hai track t1 (cũ hơn, id nhỏ hơn) và t2 là mảnh của nhau khi cả hai nằm phần lớn
    (≥ min_coverage) trong cùng một detection và:
        stacked_vertically(t1, t2)  và  vertical_overlap(t1, t2) ≤ max_vertical_overlap.
    Hai người đứng trước – sau thì box chồng nhau nhiều theo chiều dọc nên không bị coi là mảnh.
    """
    fragments: set[int] = set()
    for detection in detections:
        inside = sorted(tid for tid, box in predicted.items() if coverage(box, detection) >= min_coverage)
        for i, older in enumerate(inside):
            for younger in inside[i + 1:]:
                a, b = predicted[older], predicted[younger]
                if older not in fragments and stacked_vertically(a, b) and vertical_overlap(a, b) <= max_vertical_overlap:
                    fragments.add(younger)
    return fragments


def find_merged(detections: Sequence[Box], predicted: Mapping[int, Box], min_coverage: float,
                sticky_ids: set[int] | frozenset = frozenset(), sticky_coverage: float | None = None) -> dict[int, set[int]]:
    """Với mỗi detection là blob gộp, trả về tập track nằm trong nó: {chỉ số detection: {track id}}.

    Một track nằm trong detection khi tâm box dự đoán nằm trong detection và ≥ min_coverage
    diện tích box nằm trong detection. Track ĐANG ở trạng thái gộp (`sticky_ids`) dùng ngưỡng
    thấp hơn `sticky_coverage` và không cần tâm nằm trong (ngưỡng có độ trễ): vị trí dự đoán
    của nó trôi dần ra mép blob, nếu dùng cùng ngưỡng thì nó chập chờn "ra – vào" và bị tính là mất.
    """
    merged: dict[int, set[int]] = {}
    for index, detection in enumerate(detections):
        inside = set()
        for tid, box in predicted.items():
            if tid in sticky_ids and sticky_coverage is not None:
                if coverage(box, detection) >= sticky_coverage:
                    inside.add(tid)
            elif center_inside(box, detection) and coverage(box, detection) >= min_coverage:
                inside.add(tid)
        if len(inside) >= 2:
            merged[index] = inside
    return merged
