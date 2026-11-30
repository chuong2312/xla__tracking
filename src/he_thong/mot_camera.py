"""Chạy hệ thống trên MỘT camera, từng frame một: tìm người (C) → bám người (D).

Frame rộng hơn `processing.max_width` được thu nhỏ một lần (src/tim_nguoi/co_xu_ly.py, QĐ-42); box, mô hình chiều cao
(`heights`) và `image_size` trả ra luôn ở tọa độ video gốc.
Nếu bật `stabilization`, mỗi frame được ổn định hình trước (src/tim_nguoi/on_dinh_hinh.py): tìm người
và bám người chạy trên frame đã ổn định, còn box trả ra (để ghi file, vẽ video debug) được đổi về
tọa độ video gốc.
Trước đó, một lượt chạy trên các frame đầu ước lượng chiều cao người theo vị trí chân
(src/tim_nguoi/chieu_cao.py) để bước tìm người gộp đúng các mảnh của cùng một người.
Mỗi lần gọi CameraProcessor.step() xử lý đúng một frame:
1. PersonDetector tìm box các vùng giống người, kèm mask foreground.
2. PeopleTracker cập nhật track.
3. Cập nhật nền, trừ vùng có người đang theo dõi, để người đứng yên không bị "nuốt" vào nền.
Vì sao từng frame thay cho một vòng lặp hết video: bước định danh trực tuyến phải thấy MỌI camera ở
frame t rồi mới sang frame t + 1, nên các camera phải tiến cùng nhịp (src/he_thong/dong_bo.py).
Việc ghi file và vẽ video là của các sink (src/he_thong/ghi_ket_qua.py), không nằm ở đây.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NamedTuple
from pathlib import Path

import numpy as np

from src.tim_nguoi.phat_hien import PersonDetector
from src.tim_nguoi.on_dinh_hinh import Stabilizer
from src.tim_nguoi.bang_chieu_cao import HeightTable, fit_height_table
from src.tim_nguoi.chieu_cao import HeightModel, fit_height_model, usable_height_boxes
from src.tim_nguoi.co_xu_ly import (ProcessingSize, height_table_to_native, save_height_model, save_height_table,
                                    save_height_tier)
from src.bam_nguoi.sinh_track import foreground_share
from src.bam_nguoi.bo_bam import PeopleTracker
from src.chung.trang_thai import ACTIVE_STATES
from src.chung.video import iter_video, video_fps, video_size
from src.he_thong.dong_bo import run_lockstep
from src.he_thong.ghi_ket_qua import CameraCsvSink, output_sinks


@dataclass(frozen=True)
class TrackSnapshot:
    """Bản chụp một track ở một frame: đúng các giá trị ghi vào một dòng tracks.csv.

    Vì sao chụp lại thay cho giữ chính đối tượng Track: tracker sửa track tại chỗ ở các frame sau
    (box, trạng thái, điểm Lucas-Kanade), nên ai giữ Track sẽ thấy giá trị đã đổi, không còn là của frame này.
    """

    track_id: int
    state: str
    box: tuple[int, int, int, int]   # (x, y, w, h) ở tọa độ video gốc (đã đổi bằng to_original)
    n_points: int                    # số điểm Lucas-Kanade track đang giữ


@dataclass(frozen=True, eq=False)    # eq=False: không so sánh được ảnh numpy bằng ==
class FrameResult:
    """Kết quả một frame của một camera."""

    camera: str
    frame: int
    image: np.ndarray                                       # frame gốc BGR (chưa ổn định); sink không được giữ lại
    detections: tuple[tuple[int, int, int, int, int], ...]  # đúng các giá trị một dòng detections.csv: (x, y, w, h, diện tích)
    tracks: tuple[TrackSnapshot, ...]                       # cùng thứ tự PeopleTracker.update trả về (kể cả track vừa lost)


@dataclass
class CameraResult:
    """Kết quả của một camera sau khi chạy hết (hoặc hết `max_frames`)."""

    camera: str
    fps: float
    image_size: tuple[int, int]   # cỡ video gốc
    tracks_csv: Path
    detections_csv: Path
    rows: list[tuple] = field(default_factory=list)


def make_stabilizer(config: Mapping) -> Stabilizer | None:
    """Bộ ổn định hình nếu `stabilization.enabled`, ngược lại None."""
    return Stabilizer(config["stabilization"]) if config["stabilization"]["enabled"] else None


def stable_frames(video: str | Path, stabilizer: Stabilizer | None, processing: ProcessingSize | None = None):
    """Sinh (chỉ số frame, frame gốc, frame xử lý, vùng hợp lệ hoặc None).

    Frame xử lý = frame gốc thu nhỏ (`processing`, QĐ-42) rồi ổn định hình. `processing=None`: không thu nhỏ.
    """
    for frame_index, frame in iter_video(video):
        small = frame if processing is None else processing.shrink(frame)
        if stabilizer is None:
            yield frame_index, frame, small, None
        else:
            yield frame_index, frame, stabilizer.apply(small), stabilizer.valid_mask


class HeightEstimate(NamedTuple):
    """Kết quả lượt ước lượng chiều cao ở tọa độ XỬ LÝ: đường thẳng hoặc bảng dự phòng (hoặc không có gì) và bậc đã dùng."""

    model: HeightModel | None
    table: HeightTable | None
    tier: str   # TIER_RAW | TIER_CLEAN | TIER_TABLE | TIER_NONE


TIER_RAW, TIER_CLEAN, TIER_TABLE, TIER_NONE = "duong_thang_tho", "duong_thang_sach", "bang_du_phong", "khong"


def choose_height_estimate(raw_boxes, clean_boxes, cfg: Mapping) -> HeightEstimate:
    """Bậc thang (QĐ-43 bổ sung): dừng ở bậc đầu tiên được chấp nhận.

    1. đường thẳng trên box thô (như trước đây: giữ nguyên kết quả ở cảnh sàn phẳng, ánh sáng ổn);
    2. đường thẳng trên box đã làm sạch (bỏ khung bão, box chạm mép, box kẹt trần diện tích);
    3. bảng chiều cao dự phòng trên box đã làm sạch (không ép thành một đường thẳng, chỉ cho cửa sinh track);
    4. không có gì (cửa sinh track mở).
    Thô trước, sạch sau: ở EPFL bỏ box chạm mép làm đường TỆ đi (lệch 0,018 → 0,091).
    """
    model = fit_height_model(raw_boxes, cfg)
    if model is not None:
        return HeightEstimate(model, None, TIER_RAW)
    model = fit_height_model(clean_boxes, cfg)
    if model is not None:
        return HeightEstimate(model, None, TIER_CLEAN)
    table = fit_height_table(clean_boxes, cfg)
    return HeightEstimate(None, table, TIER_TABLE if table is not None else TIER_NONE)


def estimate_heights(video: str | Path, config: Mapping, processing: ProcessingSize | None = None) -> HeightEstimate:
    """Lượt chạy đầu: tìm người KHÔNG gộp mảnh trên các frame đầu, rồi ước lượng chiều cao theo bậc thang.

    Kết quả ở tọa độ XỬ LÝ (cùng thang ngưỡng với detector/tracker); đổi sang gốc là việc của CameraProcessor.
    Box được gom hai nhánh: thô (mọi box) và sạch (usable_height_boxes, cần tỉ lệ foreground của từng frame).
    """
    cfg = config["detection"]["height_model"]
    max_area = config["detection"]["max_area"]
    detector = PersonDetector(config["detection"])
    raw, clean = [], []
    for frame_index, _, work, valid in stable_frames(video, make_stabilizer(config), processing):
        if frame_index >= int(cfg["frames"]):
            break
        boxes = detector.detect(work, valid)
        raw.extend(boxes)
        clean.extend(usable_height_boxes(boxes, foreground_share(detector.last_mask),
                                         (work.shape[1], work.shape[0]), cfg, max_area))
        detector.update_background(work, [])
    return choose_height_estimate(raw, clean, cfg)


class CameraProcessor:
    """Bước C → D của một camera, mỗi lần step() một frame."""

    def __init__(self, video: str | Path, camera: str, config: Mapping, out_dir: Path | None = None):
        """Chạy lượt ước lượng chiều cao người (nếu bật) rồi dựng bộ tìm người, bộ bám người.

        `out_dir`: thư mục kết quả của camera; nếu có thì lưu height_model.json vào đó.
        """
        self.camera = camera
        self.video = Path(video)
        self.fps = video_fps(video)
        self.image_size = video_size(video)
        self._processing = ProcessingSize.from_config(self.image_size, config["processing"])
        estimate = (estimate_heights(video, config, self._processing)
                    if config["detection"]["height_model"]["enabled"] else HeightEstimate(None, None, TIER_NONE))
        heights_work, table_work = estimate.model, estimate.table                       # tọa độ xử lý: cho detector, tracker
        self.height_tier = estimate.tier
        self.heights = self._processing.height_model_to_native(heights_work)           # tọa độ GỐC: cho các bước dùng box gốc
        self.height_table = height_table_to_native(table_work, self._processing)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            if self.heights is not None:
                save_height_model(self.heights, out_dir / "height_model.json", self._processing)
            if self.height_table is not None:
                save_height_table(self.height_table, out_dir / "height_table.json", self._processing)
            save_height_tier(self.height_tier, out_dir / "height_tier.json")
        print(f"[{camera}] chiều cao người: bậc {self.height_tier}")
        self._detector = PersonDetector(config["detection"], heights=heights_work)
        self._tracker = PeopleTracker(config["people_tracker"], config["kalman"], config["features"], heights=heights_work,
                                      fallback=table_work)
        self._stabilizer = make_stabilizer(config)
        self._frames = stable_frames(video, self._stabilizer, self._processing)

    @property
    def processing_scale(self) -> tuple[float, float]:
        """(s_x, s_y): hệ số thu nhỏ từ ảnh gốc xuống ảnh xử lý; (1, 1) là không thu nhỏ."""
        return self._processing.scale

    def _to_original(self, box) -> tuple[int, int, int, int]:
        """Box ở tọa độ xử lý (đã ổn định) → tọa độ video gốc."""
        return self._processing.box_to_native(box, self._stabilizer)

    @property
    def last_foreground(self) -> np.ndarray | None:
        """Mask foreground (0/255) của frame vừa xử lý, ở tọa độ XỬ LÝ (nhỏ hơn ảnh gốc nếu có thu nhỏ, xem processing_scale);
        để công cụ đo (chẩn đoán) đọc, thuật toán không dùng."""
        return self._detector.last_mask

    def _detection_row(self, box) -> tuple[int, int, int, int, int]:
        """Một dòng detections.csv: box gốc và diện tích. Không thu nhỏ: diện tích box xử lý (như cũ); có thu nhỏ: w×h gốc."""
        native = self._to_original(box)
        area = box[2] * box[3] if self._processing.is_identity else native[2] * native[3]
        return (*native, area)

    def step(self) -> FrameResult | None:
        """Xử lý frame kế tiếp; None khi hết video."""
        item = next(self._frames, None)
        if item is None:
            return None
        frame_index, frame, work, valid = item
        boxes = self._detector.detect(work, valid)
        detections = tuple(self._detection_row(box) for box in boxes)
        tracks = self._tracker.update(work, boxes, self._detector.last_mask)
        self._detector.update_background(work, [t.box for t in tracks if t.state in ACTIVE_STATES])
        snapshots = tuple(TrackSnapshot(t.id, t.state, self._to_original(t.box), len(t.points)) for t in tracks)
        return FrameResult(self.camera, frame_index, frame, detections, snapshots)


def camera_result(processor: CameraProcessor, csv_sink: CameraCsvSink) -> CameraResult:
    """Gói kết quả một camera: thông tin video, đường dẫn hai file CSV và các dòng track đã ghi."""
    camera = processor.camera
    return CameraResult(camera, processor.fps, processor.image_size, csv_sink.tracks_csv[camera],
                        csv_sink.detections_csv[camera], csv_sink.rows[camera])


def process_camera(video: str | Path, camera: str, out_dir: Path, config: Mapping, debug_video: bool = False,
                   max_frames: int | None = None) -> CameraResult:
    """Chạy C → D trên một video; trả về các dòng track (frame, id, state, x, y, w, h, n_points).

    Ghi detections.csv, tracks.csv (và debug.mp4 nếu `debug_video`) vào `out_dir`. Đây là trường hợp
    chỉ có một camera của vòng chạy cùng nhịp, nên kết quả giống hệt khi chạy nhiều camera.
    `max_frames`: chỉ xử lý bấy nhiêu frame đầu (để chạy thử nhanh hoặc test); None = cả video.
    """
    processor = CameraProcessor(video, camera, config, out_dir)
    csv_sink, sinks = output_sinks({camera: out_dir}, {camera: processor}, debug_video)
    run_lockstep({camera: processor}, sinks, max_frames)
    return camera_result(processor, csv_sink)
