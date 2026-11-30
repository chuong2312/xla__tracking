"""Máy trạng thái của track (bước D, bước 5 của mỗi frame).

Mỗi track ở một trong năm trạng thái (xem src/bam_nguoi/ho_so.py): tentative (mới thấy),
confirmed (đã chắc), merged (dính người khác trong một blob), static (đứng yên), lost (kết thúc).
Sau bước ghép, mỗi track rơi vào đúng một trong ba trường hợp:
1. Có detection sạch (on_match). Nếu detection đáng tin (size_is_plausible): hiệu chỉnh Kalman
   bằng tâm detection và làm mượt kích thước
       cỡ_mới = (1 − a)·cỡ_cũ + a·cỡ_detection,      a = `size_smoothing`
   Sau đó đếm số lần thấy. merged/static → confirmed ngay khi lại có detection riêng.
   tentative → confirmed khi thấy liên tiếp ≥ `confirm_hits` lần VÀ đã đi được
   ≥ `min_confirm_displacement_px` pixel từ chỗ xuất hiện (loại vật đứng yên như bóng phản chiếu).
2. Nằm trong blob gộp (on_merged): sang merged, quá `merge_max_frames` frame thì lost. Chỉ người
   đứng trước giữ điểm Lucas-Kanade (LK); người đứng sau bỏ điểm để không bị kéo sang người kia.
3. Không có gì (on_miss): tentative chịu được tối đa `tentative_max_misses` frame mất liên tiếp
   (mặc định 0: lost ngay, như cũ). Lớn hơn 0 thì một mảnh chập chờn (thấy – mất – thấy) vẫn giữ
   MỘT ID thay cho sinh ID mới mỗi lần thấy lại (QĐ-43); số lần thấy để xác nhận được đếm cả qua
   các lần hở đó. Nếu LK cho thấy người đứng yên (độ dịch ≤ `static_shift_px` và còn ≥ `min_points`
   điểm) thì sang static, tối đa `static_max_frames` frame: MOG2 đã "nuốt" người đứng yên vào nền
   nên không còn detection, nhưng người vẫn ở đó. Khi track đã static ≥ `static_stop_after_frames`
   frame kể từ lần cuối có detection, vận tốc Kalman được đặt về 0 (QĐ-43): LK đã nhiều frame liền
   cho thấy đứng yên thì box không được trôi theo vận tốc cũ (trước đây box static của track sinh ra
   trong khung bão trôi 16–18 px/frame, ra khỏi khung ảnh hàng trăm pixel). Không dừng ngay ở frame
   static đầu tiên: ở EPFL các đợt static 1–3 frame thường là người đi chậm mà điểm LK dính nền, dừng
   vận tốc ngay thì box tụt lại sau người và người đó bị đặt tên mới.
   Track static mà box đã ra ngoài ảnh quá nửa (phần nằm trong ảnh < `static_min_visible_fraction`)
   thì lost (static_out_of_view): người đứng yên trong khung thì phải nhìn thấy được; box như vậy là
   track đã trôi ra ngoài trước khi kịp dừng vận tốc.
   Còn lại misses + 1; quá `max_misses` frame liên tiếp thì lost.
Box ra hẳn ngoài ảnh (outside) thì lost.

Các hàm ở đây chỉ làm việc với số (box, bộ đếm, trạng thái), không đụng tới ảnh, nên có thể
kiểm tra bằng tay từng trường hợp.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from src.chung.hop import center, coverage
from src.chung.trang_thai import RESUMABLE_STATES
from src.bam_nguoi.ho_so import Track
from src.bam_nguoi.luong_quang import EMPTY


def count_frame(track: Track) -> None:
    """Sang frame mới: tuổi track + 1, số frame kể từ lần dính blob gộp gần nhất + 1."""
    track.age += 1
    track.frames_since_merge += 1


def size_is_plausible(track: Track, box: Sequence[int], tracks: list[Track], cfg: Mapping) -> bool:
    """Detection có đáng tin để lấy vị trí và kích thước không.

    Không đáng tin khi cả hai điều cùng đúng:
    - diện tích to hơn track quá `max_size_change` lần (detection đã dính thêm người khác),
      hoặc nhỏ hơn 1/max_size_change lần khi bật `guard_shrink` (người bị che một phần);
    - detection chồng lên box của một người khác đang theo dõi (≥ contamination_coverage).
    """
    if track.state == "tentative":
        return True
    ratio = (box[2] * box[3]) / max(track.size[0] * track.size[1], 1.0)
    limit = float(cfg["max_size_change"])
    lower = 1.0 / limit if cfg["guard_shrink"] else 0.0
    if lower <= ratio <= limit:
        return True
    threshold = float(cfg["contamination_coverage"])
    others = [t.box for t in tracks if t.id != track.id and t.state != "tentative"]
    return not any(coverage(other, box) >= threshold for other in others)


def on_match(track: Track, box: Sequence[int], tracks: list[Track], cfg: Mapping) -> bool:
    """Có detection sạch: hiệu chỉnh Kalman, cập nhật kích thước, bộ đếm và trạng thái.

    Trả về detection có đáng tin không. Nếu kích thước bất thường thì vẫn tính là còn thấy người,
    nhưng chỉ dựa vào Lucas-Kanade và Kalman: không lấy vị trí, kích thước từ detection đó, và
    bên gọi cũng không lấy ảnh mẫu, màu hay điểm LK mới từ nó.
    """
    plausible = size_is_plausible(track, box, tracks, cfg)
    _, _, w, h = box
    if plausible:
        track.kalman.correct(*center(box), "detection")
        a = float(cfg["size_smoothing"])
        track.size = ((1 - a) * track.size[0] + a * w, (1 - a) * track.size[1] + a * h)
    track.hits += 1
    track.consecutive_hits += 1
    track.misses = 0
    track.merged_frames = 0
    track.static_frames = 0
    if track.state in RESUMABLE_STATES:
        track.state = "confirmed"
    enough_hits = track.consecutive_hits >= int(cfg["confirm_hits"])
    moved = track.moved_from_start() >= float(cfg["min_confirm_displacement_px"])
    if track.state == "tentative" and enough_hits and moved:
        track.state = "confirmed"
    return plausible


def on_merged(track: Track, merged_blobs: dict[int, set[int]], predicted: dict[int, tuple], cfg: Mapping) -> None:
    """Nằm trong blob gộp: không lấy vị trí từ detection, không chọn thêm điểm LK (XLA 2.5).

    Người đứng trước (đáy box thấp nhất trong ảnh, tức gần camera nhất) vẫn được nhìn thấy
    đầy đủ nên giữ nguyên điểm LK. Người đứng sau bỏ hết điểm LK và chỉ đi theo vận tốc cũ
    của Kalman, vì điểm của họ rất dễ trượt sang người đứng trước (XLA 2.4, 2.5).
    """
    track.state = "merged"
    track.merged_frames += 1
    track.frames_since_merge = 0
    if track.merged_frames > int(cfg["merge_max_frames"]):
        track.state = "lost"
        return
    group = next(ids for ids in merged_blobs.values() if track.id in ids)
    front_id = max(group, key=lambda tid: predicted[tid][1] + predicted[tid][3])
    if track.id != front_id:
        track.points = EMPTY


def on_miss(track: Track, cfg: Mapping) -> None:
    """Không có detection: track mới chịu được vài frame rồi bỏ; LK cho thấy đứng yên thì sang static; còn lại tăng misses."""
    if track.state == "tentative":
        _tentative_miss(track, int(cfg["tentative_max_misses"]))
        return
    if track.state == "merged":
        track.state = "confirmed"
    shift = track.last_shift
    if shift is not None and np.hypot(*shift) <= float(cfg["static_shift_px"]) and len(track.points) >= int(cfg["min_points"]):
        track.state = "static"
        track.static_frames += 1
        stop_after = int(cfg["static_stop_after_frames"])
        if 0 < stop_after <= track.static_frames:
            track.kalman.stop()
        if track.static_frames > int(cfg["static_max_frames"]):
            track.state = "lost"
        return
    if track.state == "static":
        track.state = "confirmed"
    track.misses += 1
    if track.misses > int(cfg["max_misses"]):
        track.state = "lost"


def _tentative_miss(track: Track, max_misses: int) -> None:
    """Track tentative không có detection: đã mất đủ `max_misses` frame liên tiếp thì lost, chưa thì misses + 1.

    max_misses = 0 cho đúng hành vi cũ (lost ngay, không đụng bộ đếm). consecutive_hits KHÔNG đặt lại:
    "thấy liên tiếp confirm_hits lần" được hiểu là cho phép hở ≤ max_misses frame giữa các lần thấy.
    """
    if track.misses >= max_misses:
        track.state = "lost"
        return
    track.misses += 1


def static_out_of_view(track: Track, shape: tuple[int, int], min_visible: float) -> bool:
    """Track static có phần box nằm trong ảnh < min_visible (tỉ lệ diện tích, 0–1) không; min_visible ≤ 0 = tắt.

    phần nằm trong ảnh = diện tích (box ∩ ảnh) / diện tích box.
    """
    if track.state != "static" or min_visible <= 0:
        return False
    height, width = shape
    return coverage(track.box, (0, 0, width, height)) < min_visible


def outside(track: Track, shape: tuple[int, int]) -> bool:
    """Box đã ra hẳn ngoài ảnh."""
    x, y, w, h = track.box
    height, width = shape
    return x + w <= 0 or y + h <= 0 or x >= width or y >= height
