"""Đồ thị tracklet cho chế độ ngoại tuyến: cạnh "có thể là cùng người" và cặp cấm (QĐ-39).

Mỗi tracklet (src/danh_tinh/doan_track.py) là một đỉnh. Hàm `build_edges` xét mọi cặp tracklet MỘT lần và cho ra:
- cạnh (chi phí, i, j): nhỏ = càng có thể là cùng người, dùng cho bước gộp Kruskal (src/danh_tinh/gop_kruskal.py);
- cạnh nới lỏng: cùng cặp nhưng bỏ các cổng mềm, chỉ dùng khi bật giới hạn số người;
- cặp cấm (cannot-link): hai tracklet KHÔNG THỂ là cùng người (ràng buộc cứng, src/danh_tinh/rang_buoc.py).

Hai loại cạnh:
1. Cùng lúc (chỉ biến thể "ngoai_hinh_san"): hai camera KHÁC nhau cùng thấy ở ít nhất covis_min_frames frame có
   chân đáng tin; d = trung vị khoảng cách chân trên sàn ở các frame đó (src/danh_tinh/cung_luc.py):
       chi phí = covis_cost_scale · d / covis_match_m      ∈ [0, scale],   chỉ có cạnh khi d ≤ covis_match_m
   Hai camera cùng thấy chân ở cùng một chỗ trong cùng một khoảnh khắc là bằng chứng mạnh nhất (không phụ thuộc
   đoán đường đi), nên scale nhỏ (≈ 0,01) để Kruskal xét các cạnh này TRƯỚC mọi cạnh nối tiếp; nếu để chung thang, cạnh nối
   tiếp rẻ nhưng yếu (gap lớn thì R lớn, ai cũng gần ai) gộp nhầm người trước, tạo nhóm lẫn lộn rồi bị cặp cấm chặn.
2. Nối tiếp: đoạn sau bắt đầu sau khi đoạn trước kết thúc, được chồng ≤ max_overlap_frames frame
       gap = đầu_sau − cuối_trước ≥ −max_overlap_frames
   - "ngoai_hinh_san" (src/danh_tinh/noi_tracklet.floor_link_cost), d = chân cuối đoạn trước → chân đầu đoạn sau:
         R(Δt) = min(r0 + v_max · Δt / fps, R_max),   chi phí = (w_f · d / R(Δt) + w_c · (1 − màu)) / (w_f + w_c)
     cấm nếu d > R hoặc màu < min_color_similarity; một bên không có chân đáng tin thì chỉ còn màu.
   - "ngoai_hinh" (chỉ ngoại hình, báo cáo riêng): chi phí = 1 − điểm ngoại hình, với
         điểm ngoại hình = (w_kp · điểm_keypoint + w_màu · độ_giống_màu) / (w_kp + w_màu)     (trọng số section reid)
     và cổng màu: độ giống màu < min_color_similarity thì không có cạnh. Ngoại hình không phụ thuộc thời gian, và hai
     camera có thể cùng thấy một người ở cùng một lúc, nên ở biến thể này hai tracklet KHÁC camera được nối dù
     chúng chồng thời gian (cùng camera thì vẫn phải nối tiếp).
Cặp cấm:
- cùng camera mà có mặt chung quá max_overlap_frames frame (một camera không thấy một người ở hai chỗ);
- hai camera không chung khung nhìn (bố trí camera) mà có mặt chung quá max_overlap_frames frame;
- (biến thể sàn) hai camera cùng thấy ≥ covis_min_frames frame mà trung vị khoảng cách chân > covis_conflict_m.
Giữ chi phí khớp keypoint ở mức chấp nhận được: chỉ khớp keypoint cho cặp đã qua các luật rẻ (không cấm, cùng camera
thì nối tiếp, qua cổng màu), và chỉ tracklet đủ dài mới giữ keypoint (doan_track.tracklets_from_rows).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

from src.dac_trung.mau_sac import color_similarity
from src.danh_tinh.chi_phi import FLOOR_VARIANT, has_colors, relaxed_pair_cost
from src.danh_tinh.cung_luc import covisibility, same_person_now
from src.danh_tinh.do_giong import combine, keypoint_similarity
from src.danh_tinh.doan_track import Tracklet
from src.danh_tinh.noi_tracklet import floor_link_cost, floor_step
from src.danh_tinh.rang_buoc import floor_conflict, same_camera_conflict, separated_cameras_conflict

# Điểm ngoại hình 0–1 của một cặp tracklet (càng lớn càng giống).
Appearance = Callable[[Tracklet, Tracklet], float]


@dataclass(frozen=True)
class EdgeRules:
    """Những gì mọi phép tính cạnh cần.

    `cfg`: section `identity`; `appearance`: điểm ngoại hình cho biến thể "ngoai_hinh" (None = chỉ so màu);
    `relaxed`: có tính thêm chi phí nới lỏng không (chỉ cần khi bật giới hạn số người);
    `layout`: các cặp camera không chung khung nhìn (src/danh_tinh/bo_tri_camera.py).
    """

    variant: str
    fps: float
    cfg: Mapping
    appearance: Appearance | None = None
    relaxed: bool = False
    layout: frozenset = frozenset()


def keypoint_appearance(method: str, reid_cfg: Mapping) -> Appearance:
    """Điểm ngoại hình = combine({keypoint, màu}, trọng số reid) cho biến thể "ngoai_hinh".

    Tracklet không giữ keypoint (quá ngắn) thì điểm keypoint = 0, như khi không khớp được cặp điểm nào, để mọi
    cạnh của biến thể này dùng chung một thang (nếu bỏ hẳn keypoint thì cạnh của track ngắn lại rẻ hơn).
    """
    weights = {"keypoint": float(reid_cfg["weight_feature"]), "mau": float(reid_cfg["weight_color"])}

    def score(a: Tracklet, b: Tracklet) -> float:
        keypoint = 0.0
        if a.keypoints and b.keypoints:
            keypoint = keypoint_similarity(a.keypoints, b.keypoints, method, reid_cfg)
        return combine({"keypoint": keypoint, "mau": color_similarity(a.colors, b.colors)}, weights)

    return score


def _overlap_in_time(a: Tracklet, b: Tracklet) -> bool:
    """Khoảng [first, last] của hai tracklet có giao nhau không."""
    return a.first <= b.last and b.first <= a.last


def _in_time_order(a: Tracklet, b: Tracklet) -> tuple[Tracklet, Tracklet]:
    """(đoạn trước, đoạn sau) theo frame đầu (hòa thì frame cuối, rồi khóa)."""
    if (a.first, a.last, a.key) <= (b.first, b.last, b.key):
        return a, b
    return b, a


def _sequential(earlier: Tracklet, later: Tracklet, cfg: Mapping) -> bool:
    """Đoạn sau bắt đầu sau khi đoạn trước kết thúc, được chồng tối đa max_overlap_frames frame."""
    return later.first - earlier.last >= -int(cfg["max_overlap_frames"])


def _floor_pair(a: Tracklet, b: Tracklet, rules: EdgeRules) -> tuple[bool, float | None, float | None]:
    """(cấm?, chi phí, chi phí nới lỏng) của biến thể sàn: cạnh cùng lúc và cạnh nối tiếp, lấy cạnh rẻ hơn."""
    cfg = rules.cfg
    costs, loose = [], []
    if a.camera != b.camera and _overlap_in_time(a, b):
        if floor_conflict(*covisibility(a.floor_loose or a.floor, b.floor_loose or b.floor), cfg):
            return True, None, None
        median, common = covisibility(a.floor, b.floor)
        if common >= int(cfg["covis_min_frames"]):
            loose.append(median / float(cfg["covis_match_m"]))
            if same_person_now(median, common, cfg):
                costs.append(float(cfg["covis_cost_scale"]) * median / float(cfg["covis_match_m"]))
    earlier, later = _in_time_order(a, b)
    if _sequential(earlier, later, cfg):
        cost = floor_link_cost(earlier, later, rules.fps, cfg)
        if cost is not None:
            costs.append(cost)
        if rules.relaxed:
            distance, gap = floor_step(earlier, later)
            value = relaxed_pair_cost(FLOOR_VARIANT, distance, gap, rules.fps, earlier.colors, later.colors, cfg)
            if value is not None:
                loose.append(value)
    return False, min(costs, default=None), min(loose, default=None)


def _appearance_pair(a: Tracklet, b: Tracklet, rules: EdgeRules) -> tuple[bool, float | None, float | None]:
    """(cấm?, chi phí, chi phí nới lỏng) của biến thể ngoại hình: 1 − điểm ngoại hình, có cổng màu."""
    cfg = rules.cfg
    if a.camera == b.camera and not _sequential(*_in_time_order(a, b), cfg):
        return False, None, None
    if not has_colors(a.colors, b.colors):
        return False, None, None
    similarity = color_similarity(a.colors, b.colors)
    passes_gate = similarity >= float(cfg["min_color_similarity"])
    if not passes_gate and not rules.relaxed:
        return False, None, None
    score = rules.appearance(a, b) if rules.appearance is not None else similarity
    cost = 1.0 - score
    return False, cost if passes_gate else None, cost


def pair_edge(a: Tracklet, b: Tracklet, rules: EdgeRules) -> tuple[bool, float | None, float | None]:
    """(cấm?, chi phí hoặc None nếu không có cạnh, chi phí nới lỏng hoặc None) của một cặp tracklet."""
    if a.camera == b.camera and _overlap_in_time(a, b):
        if same_camera_conflict(a.camera, a.frames, b.camera, b.frames, rules.cfg):
            return True, None, None
    if separated_cameras_conflict(a.camera, a.frames, b.camera, b.frames, rules.layout, rules.cfg):
        return True, None, None
    if rules.variant == FLOOR_VARIANT:
        return _floor_pair(a, b, rules)
    return _appearance_pair(a, b, rules)


def build_edges(items: Sequence[Tracklet], rules: EdgeRules) -> tuple[list, list, list[set[int]]]:
    """(cạnh, cạnh nới lỏng, cặp cấm). Cạnh là (chi phí, i, j) với i < j là chỉ số trong `items`, sắp tăng dần;
    `items` đã sắp theo khóa (camera, track_id) nên sắp (chi phí, i, j) cũng là sắp (chi phí, khóa i, khóa j).
    Cặp cấm: cannot[i] = tập chỉ số không được cùng nhóm với i."""
    strict, loose = [], []
    cannot: list[set[int]] = [set() for _ in items]
    for i, j in combinations(range(len(items)), 2):
        forbidden, cost, relaxed = pair_edge(items[i], items[j], rules)
        if forbidden:
            cannot[i].add(j)
            cannot[j].add(i)
            continue
        if cost is not None:
            strict.append((cost, i, j))
        if relaxed is not None and rules.relaxed:
            loose.append((relaxed, i, j))
    return sorted(strict), sorted(loose), cannot
