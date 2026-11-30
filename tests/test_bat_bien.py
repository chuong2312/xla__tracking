"""Kiểm thử các bất biến của bảng danh tính (src/cham_diem/bat_bien.py). Chỉ có con số."""
from src.cham_diem.bat_bien import IDENTITY_HEADER, check_header, count_people, duplicate_ids_in_frame, tracks_with_many_ids


def _row(frame, cam, track, gid):
    return {"frame": str(frame), "cam": cam, "track_id": str(track), "global_id": str(gid), "state": "confirmed",
            "floor_x_m": "0", "floor_y_m": "0"}


def test_duplicate_ids_in_frame_flags_two_tracks_sharing_a_gid():
    rows = [_row(1, "cam_a", 1, 5), _row(1, "cam_a", 2, 5), _row(1, "cam_b", 9, 5), _row(2, "cam_a", 1, 5)]
    errors = duplicate_ids_in_frame(rows)
    assert len(errors) == 1
    assert "frame 1" in errors[0] and "cam_a" in errors[0]


def test_unassigned_tracks_never_count_as_duplicates():
    rows = [_row(1, "cam_a", 1, -1), _row(1, "cam_a", 2, -1)]
    assert duplicate_ids_in_frame(rows) == []
    assert tracks_with_many_ids(rows) == []
    assert count_people(rows) == 0


def test_tracks_with_many_ids_ignores_unassigned_frames():
    rows = [_row(1, "cam_a", 1, -1), _row(2, "cam_a", 1, 3), _row(3, "cam_a", 1, 4), _row(1, "cam_b", 1, 3)]
    errors = tracks_with_many_ids(rows)
    assert len(errors) == 1
    assert "cam_a track 1" in errors[0]


def test_count_people_counts_distinct_global_ids_across_cameras():
    rows = [_row(1, "cam_a", 1, 3), _row(1, "cam_b", 7, 3), _row(1, "cam_a", 2, 4)]
    assert count_people(rows) == 2


def test_check_header(tmp_path):
    good = tmp_path / "good.csv"
    good.write_text(",".join(IDENTITY_HEADER) + "\n", encoding="utf-8")
    assert check_header(good, IDENTITY_HEADER) == []
    bad = tmp_path / "bad.csv"
    bad.write_text("frame,cam\n", encoding="utf-8")
    assert len(check_header(bad, IDENTITY_HEADER)) == 1
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert len(check_header(empty, IDENTITY_HEADER)) == 1
