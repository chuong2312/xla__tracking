# XLA Tracking

## Cài đặt

Yêu cầu Python 3.10 trở lên. Tạo môi trường ảo rồi cài dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Chạy lệnh từ thư mục `xla_tracking`.

### Chạy trên Windows (không dùng WSL)

Dùng PowerShell, đứng ở thư mục `xla_tracking`:

```powershell
# 1. Cài Python 3.12–3.14 từ python.org (nhớ tick "Add python.exe to PATH")
py -3 -m venv .venv
.venv\Scripts\Activate.ps1        # báo lỗi quyền thì chạy trước: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
                                  # dùng cmd thay PowerShell: .venv\Scripts\activate.bat
pip install -r requirements.txt
setx PYTHONUTF8 1                 # một lần duy nhất, rồi mở lại terminal: để in tiếng Việt ra file không bị lỗi mã hóa

# 2. Dữ liệu (không có trên GitHub; chỉ video thật): chép CẢ thư mục data\ từ máy bạn cùng nhóm
#    (gồm data\canh và data\goc với 4 video của nhóm), xem data/README.md.

# 3. Kiểm tra và chạy
python -m pytest
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --debug-video
python -m tools.hieu_chinh
```

Trên Windows, đường dẫn trong lệnh viết bằng `/` hay `\` đều được. Điểm số có thể lệch rất ít so với máy Linux, vì bộ mã hóa video của hai hệ điều hành có thể ghi ra các frame hơi khác nhau.

## Cấu trúc thư mục

```
xla_tracking/
├── README.md           File này: cài đặt, cách chạy, cấu trúc
├── chay.py             Chạy cả hệ thống trên một cảnh (1–4 camera)
├── config.yaml         Mọi tham số (chỉnh theo docs/14_hieu_chinh_tham_so.md)
├── src/                Hệ thống mới, chia theo bước
│   ├── chung/          Dùng chung: Hungarian, Kalman, đọc video
│   ├── san/            Bản đồ sàn (homography)
│   ├── tim_nguoi/      Bước C, tìm người: mô hình nền, bù sáng, lọc đổi sáng cục bộ, mô hình chiều cao
│   ├── bam_nguoi/      Bước D, bám người: tracker mới
│   ├── dac_trung/      Bước F: đặc trưng ngoại hình
│   ├── danh_tinh/      Bước G: nối track bị đứt, gán ID chung (trực tuyến, ngoại tuyến), bố trí camera
│   ├── cham_diem/      Chấm điểm: MOTA/IDF1, bài chấm không đáp án, độ bền, lượt chuyển camera
│   └── he_thong/       Luồng chạy: một camera, nhiều camera cùng nhịp, hai chế độ ID chung
├── tools/              Lệnh phụ: tạo cảnh, bản đồ sàn, ảnh minh họa (minh_hoa_*), gán đáp án, đo, hiệu chỉnh
├── tests/              Test (tests/legacy/ là test của hệ thống cũ)
├── docs/               Tài liệu tiếng Việt, mục lục ở docs/README.md
├── legacy/             Hệ thống cũ (giữ để so sánh trong báo cáo)
├── data/               CHỈ VIDEO THẬT (QĐ-31, QĐ-32), không có trên GitHub; hướng dẫn ở data/README.md
│   ├── video_moi/      ← thả video mới của nhóm vào đây
│   ├── canh/           mỗi thư mục con là một cảnh cho chay.py: epfl_lab4p_c0_c1, epfl_lab4p_c2_c3, hanh_lang_tu_quay, meva_truong_hoc (cam_a + cam_b); chưa cảnh nào có đáp án
│   └── goc/            file gốc (video, hiệu chỉnh), nguồn và bản quyền (nguon.txt)
└── outputs/            Kết quả chạy (không commit), sơ đồ ở outputs/README.md
    ├── danh_gia_bang_mat/  ← clip chờ người dùng đánh giá
    ├── ket_qua_cuoi/       kết quả cuối
    ├── moc_truoc_khi_sua/  mốc để so sánh
    └── explain/            ảnh minh họa
```

## Phương án mới và các module đã làm

Phương án mới nằm trong `docs/de_xuat_phuong_an.md`. Gặp từ khó thì tra `docs/tu_dien_thuat_ngu.md`. Các module dưới đây đã làm xong; mỗi module có một tài liệu giải thích bằng tiếng Việt và một lệnh xuất ảnh minh họa:

| Module | Tài liệu | Lệnh minh họa |
|---|---|---|
| Dữ liệu thật và đáp án | `docs/15_du_lieu_that_va_dap_an.md` | `python -m tools.khoanh_dap_an --video <video> --out <gt.csv>` |
| Homography mặt sàn | `docs/02_homography_san.md` | `python -m tools.chon_diem_san --cam-a … --cam-b … --out … --explain …` |
| Ghép cặp Hungarian | `docs/03_ghep_cap_hungarian.md` | `python -m tools.minh_hoa_ghep_cap` (chạy `chay.py` trước) |
| Kalman | `docs/04_kalman.md` | `python -m tools.minh_hoa_kalman` (chạy `chay.py` trước) |
| MOTA, MOTP, IDF1 | `docs/06_cham_diem_mota_idf1.md` | `python -m tools.cham_diem track <tracks.csv> <gt.csv>` |
| Đặc trưng ngoại hình (SIFT/ORB/ASIFT, màu) | `docs/08_dac_trung_ngoai_hinh.md` | xem module 09 |
| Nhận dạng lại giữa 2 camera | `docs/09_nhan_dang_lai.md` | `python -m tools.nhan_dang_lai_dap_an --scene <cảnh có đáp án>` và `python -m tools.minh_hoa_nhan_dang_lai --scene <cảnh có đáp án>` |
| Tìm người (mô hình chiều cao, gộp mảnh) | `docs/10_tim_nguoi.md` | `python -m tools.minh_hoa_chieu_cao --video data/canh/epfl_lab4p_c0_c1/cam_b/video.mp4 --frame 1800` |
| Ổn định hình (camera trôi/rung) | `docs/10_tim_nguoi.md` | `python -m tools.minh_hoa_on_dinh_hinh --video <video có camera bị trôi>` |
| Homography sàn từ hiệu chỉnh EPFL | `docs/02_homography_san.md` | `python -m tools.tao_san_epfl --calib data/goc/epfl_lab4p/calibration-4p.txt --cam-a 0 --cam-b 1 --scene data/canh/epfl_lab4p_c0_c1 --top-view 0 0 358 360 --explain outputs/explain/homography/epfl_lab4p_c0_c1.png` |

**Chạy cả hệ thống** (tìm người → bám người → nối track bị đứt → nhận dạng lại giữa 2 camera → chấm điểm):

```bash
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --debug-video          # video của nhóm, kết quả ở outputs/he_thong/
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --max-frames 300        # chạy thử nhanh 300 frame đầu
python chay.py --scene data/canh/meva_truong_hoc --cameras cam_a,cam_b     # chỉ chạy một số camera (cảnh MEVA có 2 camera)
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --che-do ngoai_tuyen     # chọn chế độ gán ID chung
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --tu-ket-qua outputs/he_thong/epfl_lab4p_c0_c1   # chạy lại riêng bước ID chung (~1 phút)
python -m tools.danh_sach_chuyen_camera --run <thư mục chay.py> --scene data/canh/<cảnh> --che-do ngoai_tuyen --bien-the ngoai_hinh   # danh sách + clip lượt chuyển camera để kiểm bằng mắt; điền cột danh_gia rồi thêm --doc-danh-gia <csv>
python -m tools.minh_hoa_doi_sang_cuc_bo      # minh họa lọc ánh sáng cục bộ (QĐ-46)
```

`--che-do` nhận `truc_tuyen` (gán ngay từng frame), `ngoai_tuyen` (chạy hết rồi mới gộp), `ca_hai` (mặc định, một lượt bám người ra cả hai) hoặc `goc` (đường cũ ghép một-một cam_a ↔ cam_b, để so sánh). Mỗi chế độ ghi vào thư mục con `truc_tuyen/`, `ngoai_tuyen/` của `outputs/he_thong/<cảnh>/`, kèm `danh_tinh.json` và `thoi_gian.json`. Chấm không cần đáp án: `python -m tools.cham_khong_dap_an --run outputs/he_thong/<cảnh> --scene data/canh/<cảnh> --che-do ngoai_tuyen`. Chi tiết: `docs/12_he_thong.md`, `docs/17_ngoai_tuyen.md`, `docs/18_truc_tuyen.md`.

Giải thích chi tiết ở `docs/10_tim_nguoi.md`, `docs/11_tracker_moi.md`, `docs/12_he_thong.md` và `docs/13_noi_tracklet.md`; bù phơi sáng ở `docs/19_bu_phoi_sang.md`, sinh track bền vững ở `docs/21_sinh_track_ben_vung.md`.

Các cảnh trong `data/canh/`: hai cảnh EPFL (lab 4 người, 360×288, ánh sáng ổn định, làm mốc hồi quy), `hanh_lang_tu_quay` (video tự quay của nhóm: cam_a 1280×720 đổi cân bằng trắng, cam_b 640×368 đổi phơi sáng) và `meva_truong_hoc` (MEVA, CC BY 4.0, 640×358, 3 camera, khu cầu thang và hành lang trường học).

**Chỉ dùng video thật do nhóm đưa** (QĐ-31, QĐ-32). Các cảnh có sẵn, chỗ đặt video mới và cách khoanh đáp án: `data/README.md`.
Nguồn và bản quyền: `data/goc/epfl_lab4p/nguon.txt` (báo cáo phải trích dẫn bài báo của EPFL). Video hiện **chưa có đáp án**,
nên chưa chấm được MOTA, IDF1.

**Tự chỉnh tham số:** đọc `docs/14_hieu_chinh_tham_so.md`, sửa `config.yaml`, rồi chấm lại bằng

```bash
python -m tools.hieu_chinh                                            # chấm config hiện tại
python -m tools.hieu_chinh --set "people_tracker.max_misses=[5, 10]"   # thử nhiều giá trị
```

Chạy test bằng `python -m pytest`. Phải có `python -m`: lệnh `pytest` trơn không tìm thấy thư mục `src`.

## Gán nhãn GT

Chạy từ thư mục `xla_tracking`: `python -m tools.khoanh_dap_an --video data/input.mp4 --out data/gt_tracking.csv`. Các thao tác:
- Kéo chuột để tạo box, rồi nhấn phím số 0–9 để gán ID.
- `o` đổi mức che của box vừa gán (0 không che, 1 che một phần, 2 che nặng).
- `n`/`p` chuyển keyframe sau/trước.
- `u` hoàn tác box đang chờ.
- `s` lưu; `q` lưu rồi thoát.

Mặc định giữ cỡ gốc của video (đúng với hệ thống mới); chỉ thêm `--size RỘNG CAO` khi thật sự cần đổi cỡ. Box chỉ được nội suy giữa các keyframe đã gán của cùng một ID.

File đáp án có các cột `frame,gt_id,x,y,w,h,occluded,keyframe` (QĐ-15).

Kiểm tra nhãn và xuất overlay: `python -m tools.kiem_tra_dap_an --video data/input.mp4 --gt data/gt_tracking.csv --out outputs/gt_check.mp4`.

## Detector MOG2

Chạy phát hiện chuyển động trên video (frame được resize một lần theo `scene.resize_width` và `scene.resize_height`):

```bash
python -m legacy.run_detector --video data/canh/epfl_lab4p_c0_c1/cam_a/video.avi --out outputs/detections.csv --debug-video outputs/detector_debug.mp4
```

Các tham số nền, morphology, diện tích và tỷ lệ hình học nằm trong section `detector` của `config.yaml`. `learningRate: 0.001` được đặt thấp để nền thích nghi chậm, giảm khả năng MOG2 hấp thụ người đứng yên; đổi lại, bóng ma chuyển động có thể tồn tại lâu hơn. HOG+SVM đã bị xóa vì là học máy (xem `docs/quyet_dinh_thiet_ke.md`, QĐ-04).

`scene.roi` là vùng giữ lại dạng `[x1, y1, x2, y2]`; `null` nghĩa là dùng toàn ảnh. `scene.ignore_regions` là danh sách vùng che dạng `[[x, y, w, h], ...]`. ROI và vùng che đều tính trên ảnh sau resize; pixel vùng che bị đưa về 0 trước connected components và trong mask trả về bởi `get_foreground_mask()`.

## Đánh giá

Metrics đọc các hợp đồng CSV hiện có và dùng Hungarian Algorithm trên chi phí `1 - IoU` để ghép box theo frame. Ngưỡng IoU mặc định `metrics.iou_threshold` là 0.5; cặp được chấp nhận khi IoU lớn hơn hoặc bằng ngưỡng. `metrics.mostly_tracked_ratio` đặt tỷ lệ frame GT tối thiểu cho chỉ số mostly tracked.

```bash
python -m tools.cham_diem det outputs/detections.csv <gt_tracking.csv của nhóm>
python -m tools.cham_diem track outputs/tracks.csv <gt_tracking.csv của nhóm>
python -m tools.cham_diem reid outputs/reid/<cảnh>/global_ids_ngoai_hinh_san.csv data/canh/<cảnh>/gt_reid.csv --scores outputs/reid/<cảnh>/reid_scores.csv --method ngoai_hinh_san
```

Detection chỉ chấm frame có GT. Tracking chỉ xét track có `state=confirmed`. Re-ID tính từng cặp camera trong `gt_reid.csv`; thiếu global ID hoặc ID `-1` được tính là không đúng. Rank-1 chọn candidate có score cao nhất trong method chỉ định. Metrics trả số lượng và tỷ lệ; không tự tạo ground truth hay kết quả thực nghiệm.

## Tracking

Chạy MOG2 detector và Lucas-Kanade tracker trên cùng frame đã resize một lần:

> Hệ thống **cũ** thu ảnh về `scene.resize_width × scene.resize_height` (640×480). Đáp án của hệ thống mới theo cỡ gốc của video (360×288), nên muốn chấm hệ thống cũ bằng đáp án đó thì chạy với một config có `scene.resize_width: 360`, `scene.resize_height: 288` (`--config`). Hệ thống mới (`chay.py`) luôn làm việc trên cỡ gốc.

```bash
python -m legacy.run_tracking --video data/canh/epfl_lab4p_c0_c1/cam_a/video.avi --out outputs/tracks.csv --debug-video outputs/tracking_debug.mp4
python -m tools.cham_diem track outputs/tracks.csv <gt_tracking.csv của nhóm>
```

Tracker dùng LK để dịch từng box theo median displacement của feature points, kiểm tra Forward-Backward, rồi gán detection bằng Hungarian và IoU gate (`matcher: greedy` bật baseline greedy). Track mới bắt đầu tentative và chỉ confirmed sau số hit liên tiếp trong `tracker.confirm_hits`; ID tăng đơn điệu, không tái sử dụng. Detection được phân loại trước association bằng IoU, coverage của từng predicted track và độ tách biệt tâm; detection merged không được dùng để cập nhật box, histogram hay tạo track. Histogram HSV chỉ lấy từ detection sạch. Track đã được xác nhận nằm trong blob được giữ tối đa `tracker.blob_grace_frames` sau lần blob cuối để chờ detection sạch; track khác vẫn theo `max_misses`. Các tham số LK, blob, histogram, matching và vòng đời nằm ở section `tracker` trong `config.yaml`.
