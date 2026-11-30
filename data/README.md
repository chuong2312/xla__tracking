# Dữ liệu: chỉ video thật của nhóm

Dự án **chỉ dùng video thật** (QĐ-31) và **chỉ dùng video do nhóm đưa** (QĐ-32): không dùng ảnh hay video do
máy vẽ, không tự tải bộ dữ liệu khác về. Thư mục `data/` không đưa lên GitHub (video rất nặng), trừ file hướng
dẫn này và `video_moi/DAT_VIDEO_VAO_DAY.md`. Mỗi máy tự chép dữ liệu vào.

## Cấu trúc hiện tại

```
data/
├── video_moi/      ← THẢ VIDEO MỚI CỦA NHÓM VÀO ĐÂY (tên gì cũng được), kèm ghi_chu.txt
├── canh/           ← mỗi thư mục con là MỘT CẢNH để chạy chay.py
│   ├── epfl_lab4p_c0_c1/    EPFL camera 0 + 1 (cam_a/video.avi, cam_b/video.avi, camera.json, homography.json), dựng lại từ data/goc
│   ├── epfl_lab4p_c2_c3/    EPFL camera 2 + 3 (cùng cấu trúc)
│   ├── hanh_lang_tu_quay/   video tự quay của nhóm: cam_a/video.mp4 (1280×720), cam_b/video.mp4 (640×368)
│   └── meva_truong_hoc/     MEVA, trường học: cam_a, cam_b, cam_c (video.avi), nguon.txt
└── goc/            ← file gốc, giữ nguyên để tạo lại cảnh
    ├── epfl_lab4p/          4p-c0 … c3.avi (bản gốc nhóm đưa), calibration-4p.txt, nguon.txt
    └── meva_truong_hoc/     3 file .avi MEVA gốc (G420, G419, G423), nguon.txt, thư mục xu_ly/
```

Video hiện có gồm bốn cảnh, **không cảnh nào có đáp án**:

| Cảnh | Nội dung |
|---|---|
| `epfl_lab4p_c0_c1`, `epfl_lab4p_c2_c3` | EPFL, 2 camera mỗi cảnh, có `camera.json` (bản đồ sàn) và `homography.json`. Ánh sáng ổn định, dùng làm mốc hồi quy |
| `hanh_lang_tu_quay` | Video tự quay của nhóm. cam_a 1280×720 (điện thoại, đổi cân bằng trắng giây 26–37), cam_b 640×368 (đổi phơi sáng giây 44–45); 30 fps; cam_a có 3 người đứng sẵn từ frame 0. Chưa có `camera.json` |
| `meva_truong_hoc` | MEVA, trường học, 640×358, 30 fps, 5 phút, 3 camera: cam_a = G420 (khu cầu thang và cửa), cam_b = G419 (cùng khu, góc 2, chồng khung nhìn), cam_c = G423 (hành lang kề bên, không chung khung). Người thưa; G419 đổi sáng 0,80–1,11. Chưa có `camera.json` |

Bộ **EPFL phòng thí nghiệm 4 người**, 4 camera quay cùng lúc một căn phòng, mỗi video 360×288,
25 fps, 3915 frame (khoảng 2,6 phút). File `calibration-4p.txt` là ma trận hiệu chỉnh camera EPFL đo sẵn, dùng
để chuyển điểm trên sàn giữa hai camera. **Bộ này chưa có đáp án**, nên chưa chấm được MOTA, IDF1 hay số người
ghép đúng; hệ thống chỉ đếm được số tên (ID) và số track.

Một **cảnh** là một thư mục trong `data/canh/`:

| File | Bắt buộc | Ý nghĩa |
|---|---|---|
| `cam_a/video.<đuôi>` | có | Video camera A. Đuôi nào cũng được: mp4, avi, mov, mkv, m4v |
| `cam_b/video.<đuôi>` | không | Video camera B, quay **cùng lúc** với A. Không có thì hệ thống bỏ qua bước ghép người giữa hai camera |
| `cam_a/gt_tracking.csv`, `cam_b/gt_tracking.csv` | không | Đáp án khung người, để chấm MOTA, IDF1 |
| `gt_reid.csv` | không | Đáp án người nào ở A là người nào ở B, để chấm nhận dạng lại |
| `homography.json` | không | Phép chuyển điểm trên sàn từ ảnh A sang ảnh B |
| `nguon.txt` | nên có | Ai quay, ở đâu, ngày nào, giấy phép |
| `bo_tri_camera.json` | tùy chọn | Cặp camera KHÔNG chung khung nhìn (xem dưới); không có thì không có ràng buộc nào |

### `bo_tri_camera.json` (mô tả cách đặt camera, không phải đáp án)

```json
{"khong_chung_khung": [["cam_a", "cam_c"], ["cam_b", "cam_c"]]}
```

Mỗi phần tử là một cặp camera nhìn hai vùng KHÔNG giao nhau. Một người không thể có mặt cùng lúc ở hai camera đó, nên bước
gán ID chung (ngoại tuyến và trực tuyến) cấm hai track ở hai camera ấy cùng ID khi chúng chồng thời gian (QĐ-47). Cặp không
có trong danh sách (hoặc cảnh không có file) thì coi như có thể chung khung. Người dùng tự khai và tự xác nhận; hệ thống
không suy ra từ video. `meva_truong_hoc` có file này (cam_c = G423 không chung khung với cam_a, cam_b).

## Đưa video thật mới của nhóm vào

**Cách 1, dễ nhất:** chép video vào `data/video_moi/` kèm `ghi_chu.txt` (video nào là camera A, video nào là
camera B, quay ở đâu, có vỗ tay ở đầu không), rồi nhắn người làm hệ thống tạo cảnh.

**Cách 2, tự làm:**

```bash
python -m tools.tao_canh --cam-a data/video_moi/camA.mp4 --cam-b data/video_moi/camB.mp4 --out data/canh/<ten_canh>
python chay.py --scene data/canh/<ten_canh> --debug-video        # kết quả ở outputs/he_thong/<ten_canh>/
```

Chỉ có một camera thì bỏ `--cam-b`. `tao_canh` **chép nguyên file**, giữ đuôi gốc, không mã hóa lại nên ảnh
không giảm chất lượng.

### Khi tự quay, cần
- **Camera đứng yên** (chân máy hoặc kẹp chắc). Bước ổn định hình chỉ bù được trôi nhẹ, không bù được lia máy.
- **Hai camera quay cùng lúc**, cùng một khu vực, hai góc khác nhau. Vỗ tay một tiếng ở đầu để căn thời gian.
- Vài giây đầu **không có người**, để hệ thống học ảnh nền.
- Đủ sáng, không quay ngược sáng; độ phân giải từ 640×360, 25–30 fps.
- Muốn dùng vị trí sàn: dán 4–6 dấu băng keo trên sàn mà cả hai camera đều thấy, rồi chạy
  `python -m tools.chon_diem_san --cam-a … --cam-b … --out data/canh/<ten_canh>/homography.json`.

## Tạo đáp án (để chấm điểm)

Muốn biết hệ thống đúng bao nhiêu, nhóm phải **tự khoanh đáp án** trên một số frame mốc:

```bash
python -m tools.khoanh_dap_an  --video data/canh/<ten_canh>/cam_a/video.avi --out data/canh/<ten_canh>/cam_a/gt_tracking.csv
python -m tools.kiem_tra_dap_an --video data/canh/<ten_canh>/cam_a/video.avi --gt data/canh/<ten_canh>/cam_a/gt_tracking.csv --out outputs/gt_check.mp4
```

- Khoanh người ở các frame mốc (mặc định 5 frame một lần), giữ **cỡ ảnh gốc** (không thêm `--size`).
- Làm cho cả `cam_a` và `cam_b`. Cùng một người thì dùng cùng một số ID ở hai camera.
- Viết `gt_reid.csv` dạng `person,cam_a_id,cam_b_id`, mỗi dòng ghi ID của cùng một người ở hai camera.
- Đủ đáp án thì `chay.py` và `python -m tools.hieu_chinh` tự in MOTA, IDF1 và số người ghép đúng.

## Tạo lại hai cảnh từ file gốc

```bash
python -m tools.tao_canh --cam-a data/goc/epfl_lab4p/4p-c0.avi --cam-b data/goc/epfl_lab4p/4p-c1.avi --out data/canh/epfl_lab4p_c0_c1
python -m tools.tao_san_epfl --calib data/goc/epfl_lab4p/calibration-4p.txt --cam-a 0 --cam-b 1 --scene data/canh/epfl_lab4p_c0_c1
python -m tools.tao_canh --cam-a data/goc/epfl_lab4p/4p-c2.avi --cam-b data/goc/epfl_lab4p/4p-c3.avi --out data/canh/epfl_lab4p_c2_c3
python -m tools.tao_san_epfl --calib data/goc/epfl_lab4p/calibration-4p.txt --cam-a 2 --cam-b 3 --scene data/canh/epfl_lab4p_c2_c3
```

## Nguồn và giấy phép

**MEVA** (Multiview Extended Video with Activities): tải theo yêu cầu của nhóm ngày 2026-11-28, là ngoại lệ của QĐ-32
(thường chỉ dùng video do nhóm đưa). Giấy phép Creative Commons BY 4.0; khi dùng trong báo cáo phải trích dẫn bài MEVA
(WACV 2021). File gốc và nguồn ở `data/goc/meva_truong_hoc/` (xem `nguon.txt` ở đó và ở `data/canh/meva_truong_hoc/`).

**EPFL:**
Bộ video 4 người thuộc bộ dữ liệu "Multi-camera pedestrians video" của CVLab – EPFL, chỉ dùng cho nghiên cứu
(`data/goc/epfl_lab4p/nguon.txt`). Báo cáo phải trích dẫn: F. Fleuret, J. Berclaz, R. Lengagne, P. Fua,
"Multi-Camera People Tracking with a Probabilistic Occupancy Map", IEEE TPAMI 30(2):267–282, 2008.
