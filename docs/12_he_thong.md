# 12. Toàn bộ hệ thống: `chay.py`

> Code: `chay.py` (lệnh chạy), `src/he_thong/mot_camera.py` (một camera), `src/he_thong/dong_bo.py` (các camera cùng nhịp),
> `src/he_thong/truc_tuyen.py` và `ngoai_tuyen.py` (hai chế độ ID chung, QĐ-44), `src/he_thong/nhan_dang_cu.py` (đường cũ),
> `src/danh_tinh/noi_tracklet.py` (nối track bị đứt), `src/cham_diem/toan_he_thong.py` (chấm điểm toàn hệ thống). Gặp từ khó thì tra [tu_dien_thuat_ngu.md](tu_dien_thuat_ngu.md).

## Chạy

```bash
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --debug-video
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --max-frames 300     # chạy thử nhanh 300 frame đầu
python chay.py --scene data/canh/meva_truong_hoc --cameras cam_a,cam_c  # chỉ chạy một số camera
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --che-do ngoai_tuyen   # chọn chế độ gán ID chung
```

Lệnh này chạy trên một thư mục cảnh có `cam_a/video.<đuôi>` (và `cam_b/video.<đuôi>` nếu có camera thứ hai), xem
[data/README.md](../data/README.md). Kết quả ghi vào `outputs/he_thong/<cảnh>/`. Một cảnh dài khoảng 2,6 phút
với 2 camera mất khoảng 3–5 phút. Chỉ dùng video thật của nhóm (QĐ-31, QĐ-32).

Cờ của `chay.py`: `--scene` (bắt buộc), `--out`, `--debug-video`, `--max-frames N`, `--config`, `--cameras cam_a,cam_c`
(chỉ chạy các camera đó, để chạy thử nhanh) và `--che-do` (QĐ-38, QĐ-44; mặc định lấy `system.mode` trong config):

| `--che-do` | Làm gì |
|---|---|
| `truc_tuyen` | Gán ID chung ngay trong lúc các camera chạy từng frame, chỉ dùng frame ≤ t ([18](18_truc_tuyen.md)) |
| `ngoai_tuyen` | Chạy hết video rồi mới gộp đoạn track thành người bằng Kruskal ([17](17_ngoai_tuyen.md)) |
| `ca_hai` (mặc định) | Bám người MỘT lượt, ra kết quả của cả hai chế độ (bước ID chung không tác động ngược vào bộ bám) |
| `goc` | Đường cũ: chỉ ghép một-một cam_a ↔ cam_b, giữ để so sánh |

Hỗ trợ tới 4 camera (`cam_a` … `cam_d`), cả camera khác cỡ ảnh (cảnh MEVA có cam_c); cam_c cũng có ID chung.

**Độ phân giải xử lý (QĐ-42, [20](20_co_xu_ly.md)).** Khung rộng hơn `processing.max_width` (640) được thu nhỏ một lần
ở đầu vào, rồi mới ổn định hình, tìm người, bám người. Mọi ngưỡng pixel nhờ đó giữ nghĩa ở thang EPFL 360×288. Hộp
ghi ra (`detections.csv`, `tracks.csv`), mô hình chiều cao và video debug vẫn ở tọa độ video gốc. Video không rộng quá
640 (EPFL, MEVA, `hanh_lang` cam_b) không bị thu nhỏ.

## Hệ thống làm gì, theo thứ tự

```
Mỗi camera:  video → thu nhỏ (nếu rộng > 640) → bù phơi sáng → [C] tìm người → [D] bám người, giữ tên   (src/he_thong/mot_camera.py)
             (các camera chạy cùng nhịp từng frame: src/he_thong/dong_bo.py)
             → nối các đoạn track bị đứt của cùng một người  (src/danh_tinh/noi_tracklet.py)
Mọi camera:  [F] mô tả ngoại hình + chân trên sàn → [G'] gán ID chung, một trong hai chế độ:
               trực tuyến  (src/danh_tinh/quan_ly.py, từng frame)
               ngoại tuyến (src/danh_tinh/gop_kruskal.py, sau khi chạy hết)
             (chế độ `goc`: ghép một-một cam_a ↔ cam_b, src/danh_tinh/ghep_mot_mot.py)
Chấm điểm:   nếu có đáp án (src/cham_diem/toan_he_thong.py)
```

Phần đếm VÀO/RA qua cửa đã bị bỏ (QĐ-21).

## File kết quả

Trong `outputs/he_thong/<cảnh>/` (hoặc `--out`):

| File | Nội dung |
|---|---|
| `cam_x/detections.csv` | Box tìm được ở từng tấm ảnh |
| `cam_x/tracks.csv` | Track gốc của từng người (frame, ID, trạng thái, box) |
| `cam_x/tracks_linked.csv` | Track sau khi nối các đoạn bị đứt (đường cũ, QĐ-23) |
| `cam_x/debug.mp4` | Video có vẽ box, màu theo trạng thái (khi chạy với `--debug-video`) |
| `truc_tuyen/`, `ngoai_tuyen/` | Kết quả mỗi chế độ (chỉ khi chạy chế độ đó hoặc `ca_hai`), xem dưới |
| `global_ids_ngoai_hinh.csv`, `global_ids_ngoai_hinh_san.csv` | Chỉ chế độ `goc`: ID toàn cục ghép một-một A ↔ B |
| `danh_tinh.json` | Số liệu ID chung: số người, số ID mỗi camera, số track chưa gán... (không có thời gian) |
| `thoi_gian.json` | Thời gian chạy từng bước, tách riêng để mọi file kia giống hệt giữa hai lần chạy cùng code, cùng config |
| `summary.json` | Bảng điểm (chỉ có số khi cảnh có đáp án) |
| `config.yaml` | Config đã dùng cho lượt chạy này (`system.mode` = chế độ đã chạy) |

Mỗi thư mục chế độ (`truc_tuyen/`, `ngoai_tuyen/`) chứa, cho từng biến thể (`ngoai_hinh`, `ngoai_hinh_san`; thiếu `camera.json` thì chỉ có `ngoai_hinh`): `danh_tinh_<biến thể>.csv` (ID chung theo từng frame), `global_ids_<biến thể>.csv` (cho phép nhiều track cùng một ID chung), `cam_x/tracks_<biến thể>.csv` (track đã đổi sang ID chung). Video kiểm tra: `python -m tools.video_danh_tinh --run <thư mục> --scene <cảnh>`.

## Cách chấm điểm toàn hệ thống (end-to-end)

Track do chương trình tự tạo, nên phải gắn mỗi track với một người trong đáp án:
1. Ở mỗi tấm ảnh, ghép track với người trong đáp án bằng Hungarian trên IoU.
2. Mỗi track được gắn với người nó khớp nhiều tấm ảnh nhất (**bỏ phiếu đa số**).
3. Nếu một người bị tách thành nhiều track, **track chính** là track khớp lâu nhất.
4. **Nhận dạng lại** tính là đúng khi track chính của một người ở camera A và ở camera B có cùng ID toàn cục.

Bám người được chấm hai lần: trước và sau khi nối tracklet, để thấy bước nối giúp được bao nhiêu.

## Kết quả trên video của nhóm

Các cảnh hiện có: EPFL (2 cảnh, phòng thí nghiệm, ánh sáng ổn định, làm **mốc hồi quy**), `hanh_lang_tu_quay` (video tự quay, camera đổi cân bằng trắng và phơi sáng) và `meva_truong_hoc` (MEVA, 3 camera). **Chưa cảnh nào có đáp án**, nên chưa tính được MOTA, IDF1 hay số người ghép đúng; chấm bằng bài chấm không cần đáp án (QĐ-34, QĐ-35) và thước độ bền (QĐ-45). Các số cũ ngày 2026-11-23 (đếm ID trước khi có bù phơi sáng và các sửa QĐ-41…44) đã được thay bằng bảng dưới đây.

**Bám người** (`so_id` = số ID sau khi nối, `phu_nguoi` = tỉ lệ khung đúng cỡ người có track bám; từ QĐ-41):

| Cảnh | Chỉ số | Trước QĐ-41 | Sau |
|---|---|---|---|
| hành lang cam_a | `so_id` / `phu_nguoi` / `track_ma` | 31 / 0,795 / 0,044 | 14 / 0,873 / 0,024 |
| hành lang cam_b | `so_id` / `phu_nguoi` | 35 / 0,750 | 22 / 0,783 |
| MEVA cam_a | `so_id` | 26 | 20 |
| MEVA cam_b | `so_id` | 91 | 58 |
| hành lang | foreground đỉnh theo giây | 79% | 8% |

EPFL gần như giữ nguyên mốc, trong dung sai QĐ-34: c0_c1 cam_b `so_id` 16 → 19, c2_c3 cam_a `phu_nguoi` giảm 0,013 và `nhay` 3 → 6 (giới hạn đã ghi ở QĐ-41, xem lại ở đợt 2).

**ID chung** (QĐ-35, QĐ-44), EPFL biến thể `ngoai_hinh_san`, số cặp track "hình học" (cùng một người theo hình học camera) mà hệ thống gán đúng cùng ID chung: trực tuyến 17/40, ngoại tuyến 11/40, còn 7–13 cặp lệch (đích đợt 3: khớp ≥ 0,6 / ≥ 0,8, lệch ≤ 2). Biến thể chỉ ngoại hình lệch gấp 3–6 lần số khớp, vì ở ảnh 360×288 màu áo và keypoint phân biệt người kém. Bất biến ID chung đạt ở mọi tổ hợp; `system.max_people: 4` cho đúng 4 người. Chế độ ngoại tuyến mất 140–190 s mỗi cảnh.

**Đọc kết quả thế nào:**
- Số ID vẫn nhiều hơn số người thật vì một người bị tách thành nhiều đoạn track (đi qua nhau, mặc đồ tối trước nền tối, ra vào mép khung). Nối tracklet và gộp ID chung giảm bớt.
- Giảm số ID chỉ đáng tin khi `phu_nguoi` không giảm và `track_ma`, `nhay` không tăng (QĐ-34).
- Những gì đo được mà không cần đáp án (khung đúng cỡ người, màu áo…) ở [15](15_du_lieu_that_va_dap_an.md).

## Hướng cải thiện tiếp

1. **Khoanh đáp án** cho một đoạn video của nhóm (`tools/khoanh_dap_an.py`, [15](15_du_lieu_that_va_dap_an.md)), để chấm
   được MOTA, IDF1 và nhận dạng lại thật.
2. **Hiệu chỉnh lại tham số** khi đã có đáp án (`python -m tools.hieu_chinh`, [14](14_hieu_chinh_tham_so.md)). Nhiều
   ngưỡng được chọn trên video máy vẽ trước đây.
3. **Ghép người giữa hai camera dựa nhiều hơn vào vị trí sàn**: ở ảnh 360×288, điểm đặc trưng SIFT khớp ít (6–9 cặp
   cho cùng một người) và màu áo phân biệt kém.
4. **Giữ đúng tên khi nhiều người chồng lên nhau lâu.**
