"""Tìm "lượt chuyển camera" trong bảng ID chung và đọc lại phần người dùng đánh giá bằng mắt (QĐ-45, docs/22).

Không có đáp án nên mục tiêu "một người rời camera A rồi xuất hiện ở camera B giữ một ID chung" được kiểm bằng
mắt: công cụ chỉ liệt kê các chỗ hệ thống nói "cùng một người", người dùng xem clip rồi ghi dung/sai/khong_ro.

Định nghĩa (hằng có tên, là thước đo nên không đưa vào config):
- Đoạn: các frame liền nhau của cùng (ID chung, camera); hai đoạn cùng khóa cách nhau ≤ MERGE_GAP_S giây thì gộp
  (mất dấu ngắn không phải rời camera).
- Lượt chuyển "noi_tiep": đoạn P ở camera X kết thúc, đoạn Q ở camera Y ≠ X bắt đầu SAU đó, khoảng trống
  = (Q.dau − P.cuoi) / fps ≤ MAX_GAP_S. Mỗi cặp liền kề theo thời gian là một lượt.
- Lượt chuyển "chong": hai đoạn khác camera trùng nhau ít nhất một frame (cùng thấy một người).
Phần chấm: % đúng = dung / (dung + sai); khong_ro và dòng chưa điền không tính.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

MAX_GAP_S = 10.0    # khoảng trống tối đa giữa hai đoạn khác camera để tính là một lượt chuyển (giây)
MERGE_GAP_S = 1.0   # mất dấu ngắn hơn mức này vẫn coi là cùng một đoạn (giây)
RATING_VALUES = ("dung", "sai", "khong_ro")
TRANSFER_HEADER = ("stt", "id_chung", "cam_tu", "track_tu", "frame_cuoi", "cam_den", "track_den", "frame_dau",
                   "khoang_trong_giay", "loai", "che_do", "bien_the", "danh_gia")


@dataclass(frozen=True)
class Segment:
    gid: int
    cam: str
    first: int
    last: int
    first_track: int   # track ở frame đầu của đoạn
    last_track: int    # track ở frame cuối của đoạn


@dataclass(frozen=True)
class Transfer:
    gid: int
    cam_from: str
    track_from: int
    last_frame: int
    cam_to: str
    track_to: int
    first_frame: int
    gap_s: float
    kind: str


def build_segments(sightings: Iterable[tuple[int, str, int, int]], fps: float,
                   merge_gap_s: float = MERGE_GAP_S) -> list[Segment]:
    """Gom (frame, cam, track_id, gid) thành đoạn; gid < 0 (chưa có ID chung) bị bỏ."""
    by_key: dict[tuple[int, str], dict[int, int]] = defaultdict(dict)
    for frame, cam, track, gid in sightings:
        if gid >= 0:
            by_key[(gid, cam)][frame] = track
    merge_frames = merge_gap_s * fps
    segments: list[Segment] = []
    for (gid, cam), tracks in by_key.items():
        frames = sorted(tracks)
        start = prev = frames[0]
        for frame in frames[1:] + [None]:
            if frame is None or frame - prev > merge_frames:
                segments.append(Segment(gid, cam, start, prev, tracks[start], tracks[prev]))
                if frame is not None:
                    start = frame
            if frame is not None:
                prev = frame
    return sorted(segments, key=lambda s: (s.gid, s.first, s.cam))


def find_transfers(segments: Sequence[Segment], fps: float, max_gap_s: float = MAX_GAP_S,
                   include_overlap: bool = False) -> list[Transfer]:
    """Các lượt chuyển camera, sắp theo frame_dau của đoạn đến (rồi theo ID chung)."""
    by_gid: dict[int, list[Segment]] = defaultdict(list)
    for segment in segments:
        by_gid[segment.gid].append(segment)
    found: list[Transfer] = []
    for gid, items in by_gid.items():
        items.sort(key=lambda s: (s.first, s.last))
        for i, later in enumerate(items):
            previous = _previous_other_camera(items[:i], later)
            if previous is not None:
                gap = (later.first - previous.last) / fps
                if gap <= max_gap_s:
                    found.append(_make(previous, later, gap, "noi_tiep"))
            if include_overlap:
                found.extend(_overlaps(items[:i], later))
    return sorted(found, key=lambda t: (t.first_frame, t.gid, t.cam_from))


def _previous_other_camera(earlier: Sequence[Segment], later: Segment) -> Segment | None:
    """Đoạn kết thúc muộn nhất TRƯỚC khi `later` bắt đầu, nằm ở camera khác và là đoạn cuối cùng trước `later`."""
    before = [s for s in earlier if s.last < later.first]
    if not before:
        return None
    nearest = max(before, key=lambda s: s.last)
    return nearest if nearest.cam != later.cam else None


def _overlaps(earlier: Sequence[Segment], later: Segment) -> list[Transfer]:
    """Các đoạn ở camera khác trùng thời gian với `later` (đoạn bắt đầu sớm hơn được coi là "từ")."""
    result = []
    for other in earlier:
        if other.cam != later.cam and other.last >= later.first:
            result.append(_make(other, later, 0.0, "chong"))
    return result


def _make(src: Segment, dst: Segment, gap_s: float, kind: str) -> Transfer:
    return Transfer(src.gid, src.cam, src.last_track, src.last, dst.cam, dst.first_track, dst.first, round(gap_s, 3), kind)


def pick_even(items: Sequence, limit: int | None) -> list:
    """Chọn tối đa `limit` phần tử rải đều theo thứ tự (xác định, không ngẫu nhiên): chỉ số round(k·(n−1)/(limit−1))."""
    if limit is None or len(items) <= limit:
        return list(items)
    if limit <= 1:
        return list(items[:1]) if limit == 1 else []
    picks = [round(k * (len(items) - 1) / (limit - 1)) for k in range(limit)]
    return [items[i] for i in picks]


def transfer_rows(transfers: Sequence[Transfer], mode: str, variant: str) -> list[tuple]:
    """Các dòng CSV (cột TRANSFER_HEADER), cột `danh_gia` để trống cho người dùng điền."""
    return [(k, t.gid, t.cam_from, t.track_from, t.last_frame, t.cam_to, t.track_to, t.first_frame,
             f"{t.gap_s:.3f}", t.kind, mode, variant, "")
            for k, t in enumerate(transfers, start=1)]


def normalize_rating(text: str) -> str:
    """'' nếu chưa điền; ngược lại 'dung'/'sai'/'khong_ro' (không phân biệt hoa thường, bỏ dấu cách và dấu tiếng Việt)."""
    table = str.maketrans({"đ": "d", "ú": "u", "ô": "o", "ư": "u", "ơ": "o", "à": "a", "ă": "a", "ế": "e", "ề": "e"})
    value = (text or "").strip().lower().translate(table).replace(" ", "_")
    if value == "":
        return ""
    if value not in RATING_VALUES:
        raise ValueError(f"Giá trị danh_gia không hợp lệ: {text!r} (chỉ nhận dung, sai, khong_ro hoặc để trống)")
    return value


def summarize_ratings(rows: Iterable[dict]) -> dict[tuple[str, str], dict]:
    """Theo (che_do, bien_the): số dòng, số chưa đánh giá, đếm dung/sai/khong_ro và % đúng = dung/(dung+sai) hoặc None."""
    out: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row.get("che_do", ""), row.get("bien_the", ""))
        entry = out.setdefault(key, {"so_dong": 0, "chua_danh_gia": 0, "dung": 0, "sai": 0, "khong_ro": 0})
        entry["so_dong"] += 1
        rating = normalize_rating(row.get("danh_gia", ""))
        if rating == "":
            entry["chua_danh_gia"] += 1
        else:
            entry[rating] += 1
    for entry in out.values():
        judged = entry["dung"] + entry["sai"]
        entry["phan_tram_dung"] = (100.0 * entry["dung"] / judged) if judged else None
    return out
