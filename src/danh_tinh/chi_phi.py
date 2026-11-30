"""Chi phí ghép: hai lần xuất hiện có thể là cùng MỘT người không, và hợp đến mức nào (QĐ-37).

Dùng chung cho cả hai chế độ gán ID chung (QĐ-38): trực tuyến (src/danh_tinh/quan_ly.py) và ngoại tuyến
(src/danh_tinh/gop_kruskal.py). Chi phí càng nhỏ thì càng có thể là cùng một người; None nghĩa là CẤM ghép.

Hai manh mối:
1. Vị trí chân trên sàn (manh mối chính, biến thể "ngoai_hinh_san"). Người đi bộ không nhanh hơn v_max, nên
   sau `gap` frame không thấy, người đó chỉ có thể ở trong vòng tròn bán kính
       R(gap) = min(r0 + v_max · gap / fps, R_max)      (mét)
   quanh chỗ cuối cùng. r0 là sai số đo vị trí chân khi vừa thấy (gap = 0). Khoảng cách d (mét) giữa hai vị trí:
       chi phí sàn = d / R(gap)  ∈ [0, 1],   cấm nếu d > R(gap).
   Khi gap lớn, R lớn nên chi phí sàn của mọi ứng viên gần nhau hơn: vị trí phân biệt người kém đi và màu áo tự
   có trọng lượng hơn. Đó đúng là lúc cần màu: không camera nào thấy người đó một lúc.
2. Màu áo, quần (manh mối phụ): độ giống s = 1 − trung bình khoảng cách Bhattacharyya của thân trên và thân dưới
   (src/dac_trung/mau_sac.py). Chi phí màu = 1 − s, cấm nếu cả hai bên đều có màu mà s < min_color_similarity.
Gộp: chi phí = Σ wᵢ·cᵢ / Σ wᵢ trên các manh mối có số liệu (giống trung bình có trọng số). Biến thể "ngoai_hinh"
(chỉ ngoại hình, để báo cáo riêng) bỏ hẳn manh mối sàn.
Mọi ngưỡng và trọng số do nhóm đặt trong section `identity` của config.yaml; không học gì từ dữ liệu.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.dac_trung.mau_sac import color_similarity

APPEARANCE_VARIANT = "ngoai_hinh"
FLOOR_VARIANT = "ngoai_hinh_san"
VARIANTS = (APPEARANCE_VARIANT, FLOOR_VARIANT)


def max_cost_for(variant: str, cfg: Mapping) -> float:
    """Chi phí lớn nhất được ghép của một biến thể: `appearance_max_cost` cho "ngoai_hinh" (chỉ màu/keypoint, dễ nhầm
    người mặc giống nhau nên cần ngưỡng chặt hơn), `max_cost` cho biến thể có sàn (QĐ-47)."""
    key = "appearance_max_cost" if variant == APPEARANCE_VARIANT else "max_cost"
    return float(cfg[key])


def reach_radius_m(gap_frames: float, fps: float, cfg: Mapping) -> float:
    """Bán kính với tới R(gap) = min(r0 + v_max · max(gap, 0) / fps, R_max), tính bằng mét."""
    walked = float(cfg["max_speed_mps"]) * max(float(gap_frames), 0.0) / float(fps)
    return min(float(cfg["base_radius_m"]) + walked, float(cfg["max_radius_m"]))


def floor_cost(distance_m: float, gap_frames: float, fps: float, cfg: Mapping) -> float | None:
    """Chi phí sàn d / R(gap) trong khoảng 0–1; None (cấm) khi người đó không thể đi xa đến vậy."""
    radius = reach_radius_m(gap_frames, fps, cfg)
    if distance_m > radius:
        return None
    return float(distance_m) / radius


def color_cost(colors_a: Mapping | None, colors_b: Mapping | None, cfg: Mapping) -> float | None:
    """Chi phí màu 1 − độ giống; None (cấm) khi màu khác hẳn.

    Chỉ gọi khi cả hai bên đều có màu (`has_colors`): thiếu màu thì bỏ hẳn manh mối này chứ không coi là khác màu.
    """
    similarity = color_similarity(colors_a, colors_b)
    if similarity < float(cfg["min_color_similarity"]):
        return None
    return 1.0 - similarity


def has_colors(colors_a: Mapping | None, colors_b: Mapping | None) -> bool:
    """Cả hai bên đều đã có histogram màu chưa."""
    return colors_a is not None and colors_b is not None


def pair_cost(variant: str, distance_m: float | None, gap_frames: float, fps: float,
              colors_a: Mapping | None, colors_b: Mapping | None, cfg: Mapping) -> float | None:
    """Chi phí gộp của một cặp theo biến thể; None nếu bị cấm hoặc không có manh mối nào để so.

    `distance_m` = None khi không có vị trí sàn (biến thể "ngoai_hinh" luôn bỏ qua nó).
    """
    if variant not in VARIANTS:
        raise ValueError(f"Biến thể phải là một trong {VARIANTS}")
    costs: list[tuple[float, float]] = []
    if variant == FLOOR_VARIANT and distance_m is not None:
        floor = floor_cost(distance_m, gap_frames, fps, cfg)
        if floor is None:
            return None
        costs.append((float(cfg["weight_floor"]), floor))
    if has_colors(colors_a, colors_b):
        color = color_cost(colors_a, colors_b, cfg)
        if color is None:
            return None
        costs.append((float(cfg["weight_color"]), color))
    return _weighted_mean(costs)


def relaxed_pair_cost(variant: str, distance_m: float | None, gap_frames: float, fps: float,
                      colors_a: Mapping | None, colors_b: Mapping | None, cfg: Mapping) -> float | None:
    """Như pair_cost nhưng KHÔNG cấm cặp nào; chỉ dùng khi bị ép vì đã đủ số người tối đa (system.max_people).

        c = (w_f · d / R(gap) + w_c · (1 − độ_giống_màu)) / (w_f + w_c)   trên các manh mối có số liệu
    Bỏ hai cổng cấm (d > R, màu < min_color_similarity) nên d / R có thể lớn hơn 1: vẫn chọn được người hợp nhất
    trong số người còn lại. None nếu không có manh mối nào. Dùng chung cho cả hai chế độ (QĐ-39, QĐ-40).
    """
    if variant not in VARIANTS:
        raise ValueError(f"Biến thể phải là một trong {VARIANTS}")
    costs: list[tuple[float, float]] = []
    if variant == FLOOR_VARIANT and distance_m is not None:
        costs.append((float(cfg["weight_floor"]), float(distance_m) / reach_radius_m(gap_frames, fps, cfg)))
    if has_colors(colors_a, colors_b):
        costs.append((float(cfg["weight_color"]), 1.0 - color_similarity(colors_a, colors_b)))
    return _weighted_mean(costs)


def _weighted_mean(costs: list[tuple[float, float]]) -> float | None:
    """Σ wᵢ·cᵢ / Σ wᵢ trên các cặp (trọng số, chi phí); None nếu tổng trọng số ≤ 0 (không có manh mối nào)."""
    total_weight = sum(weight for weight, _ in costs)
    if total_weight <= 0:
        return None
    return sum(weight * cost for weight, cost in costs) / total_weight


def usable_variants(variants: Sequence[str], has_floor_map: bool) -> list[str]:
    """Các biến thể chạy được, theo thứ tự VARIANTS: không có bản đồ sàn (camera.json) thì bỏ biến thể sàn.

    Không in gì: nơi gọi (chay.py) tự báo cho người dùng một lần.
    """
    wanted = [variant for variant in VARIANTS if variant in variants]
    if not has_floor_map:
        wanted = [variant for variant in wanted if variant != FLOOR_VARIANT]
    return wanted
