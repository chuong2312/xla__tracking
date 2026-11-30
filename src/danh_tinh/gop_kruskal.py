"""Chế độ ngoại tuyến: gộp các tracklet thành NGƯỜI (ID chung) bằng Kruskal + union-find có cặp cấm (QĐ-39).

Bài toán. Sau khi bám người xong cả video, mỗi camera có nhiều tracklet (đoạn track, src/danh_tinh/doan_track.py):
một người bị che, đi ra rồi vào lại, hay đi sang vùng camera khác thì thành nhiều tracklet. Cần chia tập tracklet
của MỌI camera thành các nhóm, mỗi nhóm là một người thật, rồi đánh số nhóm 1, 2, … (global_id).

Đồ thị (src/danh_tinh/do_thi_tracklet.py): mỗi tracklet là một đỉnh; cạnh "cùng lúc" (hai camera cùng thấy chân ở
cùng một chỗ: chi phí = trung vị d / covis_match_m) và cạnh "nối tiếp" (đoạn sau bắt đầu khi đoạn trước vừa hết, chân
trong bán kính với tới R(Δt) = min(r0 + v_max · Δt / fps, R_max): chi phí = w_f · d / R + w_c · (1 − màu)); cặp cấm
(cùng camera mà có mặt chung quá max_overlap_frames frame; hai camera cùng thấy mà chân lệch > covis_conflict_m).

Thuật toán (giống Kruskal tìm rừng khung nhỏ nhất, thêm luật "không được gộp"):
1. Sắp mọi cạnh theo (chi phí, khóa tracklet) để thứ tự luôn như nhau giữa các lần chạy.
2. Mỗi tracklet là một nhóm riêng (union-find, src/danh_tinh/union_find.py: mỗi nhóm là một cây, gốc đại diện nhóm).
3. Duyệt cạnh từ rẻ đến đắt, dừng khi chi phí > max_cost. Cạnh (i, j): nếu i, j đã cùng nhóm thì bỏ qua; nếu có
   cặp cấm giữa một thành viên nhóm i và một thành viên nhóm j thì bỏ qua; ngược lại gộp hai nhóm (union).
4. Giới hạn số người (max_people > 0): nếu số nhóm "là người" (đủ min_person_frames frame) vẫn nhiều hơn, duyệt
   tiếp các cạnh theo chi phí NỚI LỎNG (bỏ cổng mềm: max_cost, d > R, màu tối thiểu, covis_match_m; vẫn giữ cặp cấm)
   và chỉ gộp hai nhóm đều là người, mỗi lần bớt đúng một người, đến khi ≤ max_people hoặc hết cạnh. Hết cạnh mà
   vẫn thừa (vướng cặp cấm, hoặc tracklet không có cả chân lẫn màu để so) thì chỉ giữ max_people nhóm có nhiều frame
   nhất, các nhóm còn lại −1, giống chế độ trực tuyến: đã đủ người mà không ghép được vào ai thì để −1.
5. Nhóm có ít hơn min_person_frames frame (đếm frame khác nhau mà nhóm có mặt) → −1 (thường là track ma).
   Các nhóm còn lại đánh số 1, 2, … theo frame xuất hiện đầu tiên (hòa thì theo camera, track_id).
Gộp hai nhóm chỉ làm nhóm lớn lên, nên cặp đã cấm thì mãi cấm, cặp đã cùng nhóm thì mãi cùng nhóm: duyệt một lượt
là đủ. Tham lam: mỗi bước gộp cặp rẻ nhất còn gộp được, không quay lại sửa.

Vì sao KHÔNG phải học máy (không phải gom cụm k-means): không có tâm cụm, không có tham số nào được ước lượng từ dữ
liệu, không có vòng lặp "học" nào. Đây là bài toán chia đồ thị có ràng buộc "không thể cùng người", giải tham lam bằng
Kruskal (tối ưu tổ hợp); mọi ngưỡng (v_max, r0, R_max, covis_*, max_cost, min_person_frames, max_people) do nhóm tự đặt
trong config (section identity, identity_offline, system, reid).

Khi nào sai:
- Một cặp gộp sai ở đầu (hai người cùng màu áo đi qua cùng một chỗ, cách nhau lâu) kéo theo cả chuỗi: Kruskal
  không bao giờ tách nhóm đã gộp.
- Gap lớn làm R lớn nên d / R nhỏ: cạnh nối hai đoạn cách nhau lâu có thể rẻ hơn cạnh nối hai đoạn liền nhau.
- Thiếu chân đáng tin thì cạnh nối tiếp chỉ còn màu (1 − màu), thường RẺ hơn cạnh có cả sàn, nên được xét trước.
- Chân sai (bóng, người bị che mà vẫn qua bộ lọc chiều cao) làm trung vị cùng lúc lệch, gây cấm nhầm hoặc nối nhầm.
- Tracklet không có ảnh sạch nào (luôn dính người khác hoặc chạm mép) thì không có màu: ở biến thể ngoại hình nó
  không có cạnh nào và đứng một mình.
- Biến thể ngoại hình chỉ bị chặn bởi luật cùng camera, nên dễ gộp nhiều người mặc giống nhau thành một.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.danh_tinh.chi_phi import VARIANTS, max_cost_for
from src.danh_tinh.do_thi_tracklet import Appearance, EdgeRules, build_edges
from src.danh_tinh.doan_track import Tracklet
from src.danh_tinh.union_find import ConstrainedForest


def _kruskal(forest: ConstrainedForest, edges: Sequence[tuple], max_cost: float) -> None:
    """Bước 3: gộp theo cạnh từ rẻ đến đắt, bỏ cạnh trong cùng nhóm hoặc vướng cặp cấm."""
    for cost, i, j in edges:
        if cost > max_cost:
            break
        forest.try_merge(i, j)


def _enforce_cap(forest: ConstrainedForest, edges: Sequence[tuple], max_people: int, min_frames: int) -> None:
    """Bước 4: ép gộp theo cạnh nới lỏng, chỉ giữa hai nhóm đều là người, đến khi số người ≤ max_people."""
    people = sum(forest.size_in_frames(root) >= min_frames for root in forest.roots())
    for _, i, j in edges:
        if people <= max_people:
            return
        both_people = min(forest.size_in_frames(forest.find(i)), forest.size_in_frames(forest.find(j))) >= min_frames
        if both_people and forest.try_merge(i, j):
            people -= 1


def _first_seen(forest: ConstrainedForest, items: Sequence[Tracklet], root: int) -> tuple:
    """(frame đầu, camera, track_id) sớm nhất trong các thành viên của nhóm: dùng để đánh số và phá hòa."""
    return min((items[i].first, items[i].key) for i in forest.members(root))


def _numbered(forest: ConstrainedForest, items: Sequence[Tracklet], min_frames: int,
              max_people: int) -> dict[tuple[str, int], int]:
    """Bước 5: global_id 1, 2, … theo frame đầu; nhóm quá ngắn → −1; vẫn thừa người so với giới hạn → giữ nhóm dài nhất."""
    people = [root for root in forest.roots() if forest.size_in_frames(root) >= min_frames]
    if max_people > 0 and len(people) > max_people:
        people.sort(key=lambda root: (-forest.size_in_frames(root), _first_seen(forest, items, root)))
        people = people[:max_people]
    people.sort(key=lambda root: _first_seen(forest, items, root))
    result = {item.key: -1 for item in items}
    for gid, root in enumerate(people, start=1):
        for i in forest.members(root):
            result[items[i].key] = gid
    return result


def group_tracklets(tracklets: Sequence[Tracklet], variant: str, fps: float, identity_cfg: Mapping,
                    offline_cfg: Mapping, max_people: int, appearance: Appearance | None = None,
                    layout: frozenset = frozenset()) -> dict[tuple[str, int], int]:
    """Gộp tracklet của mọi camera thành người; trả về {(camera, track_id): global_id hoặc −1}.

    `appearance` chỉ dùng cho biến thể "ngoai_hinh" (vd. keypoint_appearance); None = chỉ so màu.
    `max_people` ≤ 0 = không giới hạn số người. `layout`: cặp camera không chung khung (bo_tri_camera.py), mặc định rỗng.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Biến thể phải là một trong {VARIANTS}")
    items = sorted(tracklets, key=lambda t: t.key)
    rules = EdgeRules(variant, float(fps), identity_cfg, appearance, int(max_people) > 0, layout)
    strict, loose, cannot = build_edges(items, rules)
    forest = ConstrainedForest([item.frames for item in items], cannot)
    _kruskal(forest, strict, max_cost_for(variant, identity_cfg))
    min_frames = int(offline_cfg["min_person_frames"])
    if int(max_people) > 0:
        _enforce_cap(forest, loose, int(max_people), min_frames)
    return _numbered(forest, items, min_frames, int(max_people))
