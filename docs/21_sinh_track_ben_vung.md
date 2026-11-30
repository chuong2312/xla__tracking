# 21. Sinh track bền vững (QĐ-43) — đợt 1

Code: `src/bam_nguoi/sinh_track.py` (cửa sinh track), `src/bam_nguoi/vong_doi.py` (tentative, static),
`src/chung/loc_kalman.py` (`stop`), `src/tim_nguoi/bang_chieu_cao.py` (bảng dự phòng),
`src/tim_nguoi/chieu_cao.py` (`height_bins`, `usable_height_boxes`).
Cấu hình: `people_tracker.{birth_max_foreground_share, tentative_max_misses, static_stop_after_frames, static_min_visible_fraction}`,
`detection.height_model.{max_frame_foreground_share, clean_border_px, clean_max_area_fraction, fallback_max_spread, fallback_min_height_ratio}`.
Minh họa: `python -m tools.minh_hoa_chieu_cao --video <video> --out outputs/explain/chieu_cao/<tên>`.
Test: `tests/test_sinh_track.py`, `tests/test_chieu_cao.py`.

## Vấn đề
Trên video thật, mỗi "người" bị chia thành rất nhiều ID ngắn. Ba nguyên nhân đo được:
1. **Khung bão.** Camera tự chỉnh sáng/màu (cân bằng trắng, phơi sáng tự động). Mô hình nền MOG2 so từng pixel với
   nền đã học nên coi cả mảng lớn của ảnh là "chuyển động": 65–98% ảnh là foreground, mỗi frame hàng chục box giả, mỗi
   box sinh một track mới. Không chỉ ở video tự quay: EPFL camera 2 (cảnh `epfl_lab4p_c2_c3/cam_a`) frame 803–855,
   khi một người áo đen đi sát camera, tường sáng từ mức xám 216 lên 234 và foreground lên 69%. Một track sinh ở frame
   806 (box 62×288 sát mép trái) đứng "static" suốt 340 frame dù không có ai.
2. **Mảnh chập chờn.** Track mới (tentative) chết ngay lần đầu mất detection. Mảnh người lúc thấy lúc mất sinh một
   ID mới mỗi lần thấy lại.
3. **Mất cửa chặn mảnh vụn.** Mô hình chiều cao h(y) = a·y + b (QĐ-26, QĐ-27) bị loại ở nhiều camera thật (box bẩn,
   cầu thang), khi đó mảnh đầu/chân nào cũng được sinh track.

Ngoài ra, sửa một lỗi bộ bám: **track static vẫn trôi theo vận tốc Kalman** (box đi tiếp vài px/frame, có khi ra
khỏi khung ảnh hàng chục pixel).

## Thuật toán

### 1. Chặn sinh track trong khung bão
    tỉ lệ foreground = số pixel foreground của mask (sau hình thái học) / số pixel của ảnh
    khung bão  ⇔  tỉ lệ foreground > birth_max_foreground_share
Trong khung bão không tạo track mới; track đang có vẫn được ghép, cập nhật như thường. Người thật vừa vào được tạo
track ngay khi hết bão (bão kéo dài vài giây). Tỉ lệ không phụ thuộc cỡ ảnh nên không bị ảnh hưởng bởi việc thu nhỏ
(QĐ-42). Mask là chính mask truyền vào `PeopleTracker.update`.

### 2. Track tentative sống qua vài frame mất
    tentative mất detection:  misses ≥ tentative_max_misses → lost;  ngược lại misses + 1
Có detection lại thì `misses` về 0. Số lần thấy để xác nhận (`confirm_hits`) được đếm cả qua các lần hở ngắn đó.
`tentative_max_misses = 0` cho đúng hành vi cũ.

### 3. Track static không trôi
Khi track đã static ≥ `static_stop_after_frames` frame kể từ lần cuối có detection, đặt vận tốc Kalman về 0
(`ConstantVelocityKalman.stop`, phương thức mới, chỉ thêm): dự đoán x ← F·x với vận tốc 0 giữ nguyên tâm. Độ không
chắc chắn của vận tốc đặt lại mức ban đầu để khi người đi tiếp, vận tốc theo kịp nhanh như track mới.

Vì sao không dừng ngay ở frame static đầu tiên: bản đầu dừng ngay, EPFL c0_c1 cam_a tăng từ 36 lên 41 tên (vượt dung
sai +2). Ở EPFL các đợt static gần như toàn 1–3 frame, trôi < 2 px/frame: đó là người đi chậm mà điểm LK dính nền;
dừng vận tốc thì box tụt lại, detection kế tiếp không còn chồng đủ (IoU) nên người đó bị đặt tên mới. Còn các đợt trôi
thật (16–18 px/frame, ra khỏi khung) đều dài 24–81 frame: track sinh trong khung bão, vận tốc bị detection nhảy thổi lên.

Dừng sau K frame thì track trôi K frame đầu rồi "đóng băng", có khi nằm nửa ngoài khung (hành lang cam_a: dòng static
lệch ra ngoài khung > 30 px tăng từ 135 lên 378 khi chỉ dùng K = 5). Nên thêm luật thứ hai:

    phần nằm trong ảnh = diện tích (box ∩ ảnh) / diện tích box
    track static có phần nằm trong ảnh < static_min_visible_fraction  →  lost

Người đứng yên trong khung thì phải nhìn thấy được; box static nằm quá nửa ngoài ảnh chỉ có thể là track đã trôi ra.

### 4. Bảng chiều cao dự phòng (dùng khi không có đường thẳng)
Cùng các khoảng y_chân như mô hình đường thẳng (`height_bins`, `bin_px`). Mỗi khoảng có ≥ `min_count` box:

    h_i = P90 chiều cao;   tản_i = (P90 − P75) / P90     (độ tản phần trên)

Khoảng có tản_i > `fallback_max_spread` là mơ hồ (người nguyên vẹn cao thấp lẫn lộn), bị bỏ. Giữa hai khoảng được
giữ liền nhau:

    h(y) = h_i + (h_{i+1} − h_i)·(y − y_i)/(y_{i+1} − y_i)

Ngoài vùng đo, ở khoảng mơ hồ hoặc khoảng thiếu box: không biết → cửa mở. Cửa sinh track theo bảng:
h ≥ `fallback_min_height_ratio`·h(y) hoặc box chạm mép. Chỉ dùng cho cửa sinh track, không dùng để gộp mảnh và
không dùng cho điểm chân trên sàn (bảng thô hơn đường thẳng, gộp sai thì hai người thành một).

Vì sao độ tản phần trên mà không phải (P75 − P25)/P50: nửa dưới khoảng toàn mảnh vụn, nên (P75 − P25)/P50 lớn cả ở
sàn phẳng (EPFL tới 1,84) và không phân biệt được gì; (P90 − P75)/P90 ở EPFL ≤ 0,15.

### 5. Làm sạch box trước khi ước lượng chiều cao (hàm có sẵn, nối vào hệ thống ở đợt 2)
`usable_height_boxes`: bỏ cả frame bão (tỉ lệ foreground > `max_frame_foreground_share`), bỏ box chạm mép
(≤ `clean_border_px`), bỏ box có w·h ≥ `clean_max_area_fraction`·max_area. Theo bậc thang (đợt 2):
box thô cho đường thẳng được chấp nhận thì dùng → không thì làm sạch rồi kẻ lại → không thì bảng dự phòng →
không thì không có gì.

## Tham số
| Khóa | Ý nghĩa | Đơn vị | Mặc định |
|---|---|---|---|
| `people_tracker.birth_max_foreground_share` | tỉ lệ foreground trên mức này là khung bão, không sinh track; 1 = tắt | 0–1 | 0,3 |
| `people_tracker.tentative_max_misses` | số frame mất liên tiếp track tentative chịu được | frame | 0 |
| `people_tracker.static_stop_after_frames` | static bấy nhiêu frame (kể từ lần cuối có detection) thì vận tốc Kalman = 0; 0 = tắt | frame | 5 |
| `people_tracker.static_min_visible_fraction` | track static có phần box trong ảnh nhỏ hơn mức này thì kết thúc; 0 = tắt | 0–1 | 0,85 |
| `detection.height_model.max_frame_foreground_share` | frame bão bị bỏ khỏi lượt ước lượng chiều cao | 0–1 | 0,3 |
| `detection.height_model.clean_border_px` | box cách mép ≤ mức này bị bỏ khi làm sạch | pixel ảnh xử lý | 2 |
| `detection.height_model.clean_max_area_fraction` | box có diện tích ≥ tỉ lệ này × `max_area` bị bỏ | 0–1 | 0,95 |
| `detection.height_model.fallback_max_spread` | khoảng có độ tản phần trên lớn hơn mức này là mơ hồ | tỉ lệ | 0,2 |
| `detection.height_model.fallback_min_height_ratio` | box phải cao ≥ tỉ lệ này × chiều cao bảng | tỉ lệ | 0,5 |

## Kết quả (so mốc; ID thô = số ID trong tracks.csv; "đỉnh" = số ID mới nhiều nhất trong 1 giây)
| Cảnh / camera | ID thô mốc → mới | đỉnh mốc → mới | so_id | phu_nguoi | track_ma | nhay | frame bị chặn |
|---|---|---|---|---|---|---|---|
| EPFL c0_c1 a / b | 232 → 232 / 142 → 141 | 10 → 10 / 6 → 6 | 36→37 / 16→15 | 0,911→0,910 / 0,928 | 0,034 / 0,020→0,019 | 4 / 5 | 0 / 0 |
| EPFL c2_c3 a / b | 290 → 288 / 360 → 359 | 16 / 12→13 | 55→56 / 81→79 | 0,886→0,883 / 0,874→0,878 | 0,051→0,049 / 0,065→0,063 | 3 / 3→2 | 51 / 5 |
| hành lang a / b | 101 → 86 / 180 → 158 | 24 → 20 / 26 → 23 | 31→30 / 35→31 | 0,795→0,780 / 0,750→0,747 | 0,044→0,044 / 0,077→0,071 | 1 / 1 | 104 / 39 |
| MEVA a / b / c | 110→75 / 668→624 / 150 | (không đo mốc) → 18 / 42 / 6 | 26→25 / 91→84 / 7 | 0,528→0,530 / 0,503→0,495 / 0,629 | 0,048→0,045 / 0,120→0,118 / 0,037 | 0 | 103 / 48 / 0 |

Track static ra khỏi khung > 30 px (dòng tracks.csv): hành lang cam_a 135 → 5; MEVA cam_b 429 → 0; EPFL c2_c3 cam_a 328 → 2.
EPFL c0_c1: file CSV giống mốc từng byte khi tắt luật static (birth guard 0,3 không chặn frame nào); luật static K = 5
làm so_id cam_a 36 → 37 (trong dung sai +2). `static_stop_after_frames` = 1 (dừng ngay) làm 36 → 41: loại.
Chọn 0,3 cho khung bão (không chọn giá trị nhỏ hơn): ở EPFL c2_c3 cam_a chặn 51 frame bão, so_id 55 → 54, phu_nguoi −0,001;
các ID bị chặn là ID ma của bão phơi sáng. `static_min_visible_fraction` 0,5 để hành lang cam_a tệ hơn (135 → 378 dòng
static lệch > 30 px) vì box đóng băng nửa ngoài khung; 0,85 sửa còn 5.
`tentative_max_misses`: hành lang 1: so_id cam_b 31 → 33, nhay 1 → 3; 2: cam_b 36. MEVA 1: cam_b so_id 84 → 99, track_ma 0,118 → 0,143,
cam_c 7 → 10. Không qua luật QĐ-34 → giữ 0. Phu_nguoi hành lang cam_a giảm 0,015 (0,795 → 0,780) vì bớt track ma của bão (cái giá chấp nhận được).

## Khi nào hỏng
- Cửa mở hay đèn chỉ làm sáng MỘT VÙNG nhỏ: tỉ lệ foreground cả ảnh vẫn thấp, bão cục bộ vẫn sinh track.
- Ở mép thời gian của bão (tỉ lệ 0,2–0,3) box giả vẫn lọt; người thật bước vào đúng lúc bão bị chậm tạo track vài frame.
- Đám đông thật chiếm > 30% ảnh (người đứng rất gần camera) cũng bị coi là bão: không sinh track mới khi đó.
- Track tentative giữ lâu hơn có thể làm một blob bị nhận nhầm là blob gộp (chứa hai track).
- Bảng dự phòng: khoảng lệch hẳn khỏi hai khoảng bên cạnh mà phần trên vẫn đều (ví dụ chỉ toàn mảnh) không bị phát hiện.

## Câu thầy có thể hỏi
- Khung bão là gì, vì sao không sinh track trong khung bão? (Camera tự chỉnh sáng, nền vỡ, box giả; track đang có vẫn bám.)
- Ngưỡng 30% lấy ở đâu? (Đo tỉ lệ foreground mỗi frame trên 4 cảnh thật; xem bảng.)
- Vì sao track đứng yên phải đặt vận tốc 0? (Kalman vận tốc hằng: không đặt thì box tiếp tục trôi theo vận tốc cũ.)
- Bảng chiều cao dự phòng có phải học máy không? (Không: phân vị và nội suy tuyến tính, thống kê đếm.)

## Đợt 2 (C2): nối bảng dự phòng vào hệ thống — bậc thang ước lượng chiều cao (QĐ-43 bổ sung)

### Vấn đề
Đợt 1 có đủ bộ phận (làm sạch box, bảng dự phòng, cửa sinh track) nhưng `estimate_heights` chưa gọi chúng. MEVA cam_b (camera nhìn cầu thang, bão ánh sáng) bị loại mô hình đường thẳng, nên cửa chặn mảnh vụn mở hẳn: 431 ID thô.

### Thuật toán: bậc thang "thô trước, sạch sau"
`src/he_thong/mot_camera.py::choose_height_estimate` dừng ở bậc đầu tiên được chấp nhận:
1. `duong_thang_tho`: đường thẳng Theil–Sen trên box thô (như cũ).
2. `duong_thang_sach`: đường thẳng trên box đã làm sạch (`usable_height_boxes`: bỏ frame bão, box chạm mép, box kẹt trần diện tích).
3. `bang_du_phong`: bảng chiều cao theo khoảng (`fit_height_table`) trên box sạch; chỉ dùng cho cửa sinh track.
4. `khong`: cửa sinh track mở.
Vì sao thô trước: ở EPFL, bỏ box chạm mép làm đường TỆ đi (lệch 0,018 → 0,091), nên cảnh tốt phải đi đúng đường cũ. Bậc 2 dùng lại `max_residual` = 0,15.
Bậc đã dùng của từng camera ghi ở `height_tier.json` (cạnh `height_model.json` / `height_table.json`, tọa độ gốc) và in một dòng khi khởi tạo.

### Kết quả (chay.py --che-do goc; so với HEAD trước khi nối)
| Camera | Bậc | ID thô | ID sau nối | phu_nguoi | track_ma | nhay |
|---|---|---|---|---|---|---|
| EPFL c0_c1, c2_c3 (4 camera) | duong_thang_tho | giống từng byte | giống | giống | giống | giống |
| hành lang a, b | duong_thang_tho | giống từng byte | 14 / 22 | 0,873 / 0,783 | 0,024 / 0,046 | 0 |
| MEVA cam_a | duong_thang_tho | 47 → 47 (byte giống) | 20 | 0,536 | 0,042 | 0 |
| MEVA cam_b | duong_thang_sach | 431 → 136 | 58 → 35 | 0,548 → 0,533 | 0,102 → 0,063 | 0 |
| MEVA cam_c | bang_du_phong | 150 → 150 (byte giống) | 7 | 0,629 | 0,037 | 0 |
MEVA cam_b ngoài cửa sổ bão (±1 s quanh 21–23, 196–199, 290–292): 332 → 101 ID thô; trong bão 99 → 35. ID mới/giây max 34 → 18 (chưa đạt ≤ 6).
`phu_nguoi` cam_b giảm 0,015 (> 0,01): kiểm mắt các đoạn chỉ có ở HEAD thì là box ma (lan can, biển exit, bậc thang trống), số frame có ít nhất một track hoạt động không giảm (2341 → 2349). Hai đoạn nhỏ gần cửa kính (người nhỏ sau kính) chưa chắc là ghost hay người thật.
Bảng dự phòng của cam_c không chặn lần sinh track nào (byte giống): 150 ID thô của cam_c không do cửa chiều cao.

### Hai thí nghiệm bị loại (giữ mặc định)
- `birth_max_foreground_share` thấp hơn 0,3 (MEVA cam_b): 0,2 → ID thô 110, so_id 29, phu_nguoi 0,508; 0,15 → ID thô 92, so_id 27, phu_nguoi 0,486 (so với 0,533 ở 0,3). Mất > 0,01 phu_nguoi nên giữ 0,3. Hành lang ở 0,15: gần như không đổi (cam_b ID thô 89 → 86, phu_nguoi 0,783 → 0,781; cam_a giống).
- `new_track_max_inside_ratio` = 0,85 (cửa mới: detection nằm gọn trong box track đã xác nhận không sinh track): MEVA cam_b chỉ 136 → 134; hành lang cam_b 89 → 76 ID thô nhưng so_id 22 → 25 (vượt dung sai +2 của QĐ-34), track_ma 0,046 → 0,048. Mặc định 1,01 (tắt, byte giống).

### Chẩn đoán mảnh vụn khi đông người
Hành lang cam_b giây 18–23 (41 ID): 22 là tentative sống ≤ 5 frame có ≥ 60% diện tích nằm trong box một track ở frame trước, 4 là thay track vừa mất. MEVA cam_b giây 148–158: HEAD 120 ID (55 trong box track khác), bản mới 34 (14 độc lập ngắn, 11 thay track vừa mất, 3 trong box track khác). Chưa đạt chỉ tiêu "hành lang cam_b ≤ 6 ID mới/giây" (còn 14; 12 khi bật trong-box).

### Tham số mới
| Khóa | Ý nghĩa | Đơn vị | Mặc định |
|---|---|---|---|
| `people_tracker.new_track_max_inside_ratio` | detection nằm gọn (≥ mức này) trong box track đã xác nhận thì không sinh track; > 1 = tắt | 0–1 | 1,01 |

### Khi nào hỏng
- Đường thẳng sau làm sạch được chấp nhận ở cảnh nhiều độ cao (cầu thang) có thể chặn người đứng bậc cao (thấp hơn đường); đã kiểm mắt MEVA cam_b: người thật vẫn được bám.
- Bảng dự phòng khi cảnh không có khoảng nào rõ: bậc `khong`, cửa mở.

### Câu thầy có thể hỏi
- Vì sao không làm sạch ngay từ đầu? (Ở EPFL làm sạch bỏ box chạm mép lại làm đường tệ đi: 0,018 → 0,091; nên thô trước.)
- Bảng dự phòng khác đường thẳng thế nào? (Nối các điểm phân vị theo khoảng bằng đoạn thẳng, không ép cả cảnh thành một đường; chỉ cho cửa sinh track.)
- Vì sao không hạ ngưỡng khung bão xuống 0,15? (Người thật vào lúc cửa mở bị chặn: phu_nguoi MEVA cam_b mất 0,047.)
