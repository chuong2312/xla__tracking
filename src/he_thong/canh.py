"""Thư mục cảnh: tìm các camera có video (tối đa 4 camera cố định, cam_a … cam_d).

Cấu trúc cảnh (data/README.md): <cảnh>/cam_x/video.<đuôi>. Camera nào không có video thì coi như
không có; thứ tự camera luôn theo CAMERA_NAMES để mọi lượt chạy xử lý camera theo cùng một thứ tự.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.chung.video import camera_video

# Tên thư mục các camera, theo thứ tự xử lý (thầy cho tối đa 4 camera cố định).
CAMERA_NAMES = ("cam_a", "cam_b", "cam_c", "cam_d")


@dataclass(frozen=True)
class Scene:
    """Một cảnh: đường dẫn, các camera có video (theo thứ tự CAMERA_NAMES) và file video của từng camera."""

    path: Path
    cameras: tuple[str, ...]
    videos: Mapping[str, Path]


def select_cameras(scene: Scene, names: list[str] | None) -> Scene:
    """Chỉ giữ các camera trong `names` (giữ thứ tự CAMERA_NAMES); None = giữ hết. Dùng để chạy thử nhanh một vài camera."""
    if not names:
        return scene
    missing = [name for name in names if name not in scene.cameras]
    if missing:
        raise SystemExit(f"Cảnh {scene.path} không có camera {', '.join(missing)} (có: {', '.join(scene.cameras)})")
    kept = tuple(camera for camera in scene.cameras if camera in names)
    return Scene(scene.path, kept, {camera: scene.videos[camera] for camera in kept})


def discover(scene_dir: str | Path) -> Scene:
    """Đọc thư mục cảnh; dừng chương trình kèm lời nhắc nếu không camera nào có video."""
    scene_path = Path(scene_dir)
    videos = {}
    for camera in CAMERA_NAMES:
        video = camera_video(scene_path / camera)
        if video is not None:
            videos[camera] = video
    if not videos:
        raise SystemExit(f"Không thấy video trong {scene_dir}/cam_a/ (cần file video.mp4, video.avi, video.mov…; xem data/README.md)")
    return Scene(scene_path, tuple(videos), videos)
