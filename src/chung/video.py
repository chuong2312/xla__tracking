"""Đọc video: duyệt từng frame, tìm file video của camera, lấy cỡ ảnh, đọc một số frame cần dùng."""
from pathlib import Path
from collections.abc import Iterator
import cv2
import numpy as np

def iter_video(path: str | Path, resize_to: tuple[int, int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Đọc video lần lượt, trả chỉ số frame và ảnh BGR."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Không mở được video: {path}")
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if resize_to is not None:
                frame = cv2.resize(frame, resize_to)
            yield index, frame
            index += 1
    finally:
        cap.release()

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def camera_video(camera_dir: str | Path) -> Path | None:
    """File video của một camera trong thư mục cảnh: <camera_dir>/video.<đuôi>.

    Nhận mọi đuôi phổ biến (mp4, avi, mov, mkv, m4v; không phân biệt hoa thường), để video gốc
    chép vào là chạy được, không phải đổi định dạng (đổi định dạng làm ảnh giảm chất lượng).
    Trả về None nếu thư mục không có video.
    """
    folder = Path(camera_dir)
    if not folder.is_dir():
        return None
    for path in sorted(folder.iterdir()):
        if path.stem == "video" and path.suffix.lower() in VIDEO_EXTENSIONS:
            return path
    return None


def video_size(path: str | Path) -> tuple[int, int]:
    """(rộng, cao) gốc của video. Hệ thống mới làm việc trên ảnh gốc, nên đáp án cũng phải theo cỡ này."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Không mở được video: {path}")
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    return size


def video_fps(path: str | Path, default: float = 30.0) -> float:
    """Số khung hình/giây của video; video không khai báo (CAP_PROP_FPS = 0) thì dùng `default`."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or default
    capture.release()
    return fps


def first_frame(video: str | Path, frame_index: int = 0, size: tuple[int, int] | None = None) -> np.ndarray:
    """Đọc một frame (mặc định frame 0, lúc cảnh còn trống); `size` = (rộng, cao) nếu cần thu phóng."""
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"Không đọc được frame {frame_index} của {video}")
    return cv2.resize(frame, size) if size else frame


def read_frames(video: str, wanted: set[int]) -> dict[int, np.ndarray]:
    """Đọc video một lượt từ đầu, giữ lại các frame cần dùng."""
    capture = cv2.VideoCapture(str(video))
    frames: dict[int, np.ndarray] = {}
    index = 0
    last = max(wanted, default=-1)
    while index <= last:
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = frame
        index += 1
    capture.release()
    return frames
