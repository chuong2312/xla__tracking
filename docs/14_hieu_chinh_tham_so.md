# 14. Hiệu chỉnh tham số: những chỗ nhóm tự chỉnh

> Mọi tham số nằm trong `config.yaml`. Công cụ chấm điểm: `tools/hieu_chinh.py`.
> Gặp từ khó thì tra [tu_dien_thuat_ngu.md](tu_dien_thuat_ngu.md).
> Đây là **hiệu chỉnh tham số** (dò lưới bằng tay), **không phải huấn luyện**: máy không học gì, nhóm chạy thử vài giá trị rồi chọn giá trị tốt nhất.

## 1. Chấm điểm sau khi sửa config

Chỉ chấm trên **video thật** (QĐ-31): mọi cảnh trong `data/canh/` ([data/README.md](../data/README.md)).

```bash
python -m tools.hieu_chinh                    # chấm config.yaml hiện tại trên mọi cảnh (khoảng 5–10 phút)
python -m tools.hieu_chinh --chi-dap-an       # chỉ các cảnh có đáp án, nhanh hơn
python -m tools.hieu_chinh --set "people_tracker.max_misses=[2, 3, 5]"      # thử nhiều giá trị một lúc
python -m tools.hieu_chinh --set "reid.match_threshold=[0.1, 0.2]" --set "tracklet_linking.min_color_similarity=[0.5, 0.6]"
```

- Mỗi `--set` được thử **riêng**: chỉ đổi đúng tham số đó, các tham số khác giữ như `config.yaml`. Luôn có thêm lượt `hien_tai` để so.
- Kết quả in ra màn hình và ghi vào `outputs/hieu_chinh/<thời gian>/bang_diem.csv`. Config của từng lượt nằm trong thư mục con.

**Đọc bảng điểm.** Khi có đáp án:

| Cột | Nghĩa | Tốt khi |
|---|---|---|
| `MOTA` | Trung bình các camera của **cảnh có đáp án** (nhóm khoanh bằng `tools/khoanh_dap_an.py`; hiện chưa có): khoanh đúng người được bao nhiêu, đã trừ bỏ sót, báo nhầm và đổi tên | cao |
| `IDF1` | Giữ đúng tên được bao lâu | cao |
| `DIEM` | (MOTA + IDF1) / 2, **con số chính để so** | cao |
| `nhan_dang_lai` | Số người ghép đúng giữa 2 camera, cộng mọi cảnh có đáp án: chỉ ngoại hình \| ngoại hình + sàn | cao |

Khi **chưa có đáp án** (mọi cảnh hiện nay), chấm bằng bài chấm QĐ-34/35 (`python -m tools.cham_khong_dap_an --run <thư mục kết quả> --scene <cảnh>`):

| Cột | Nghĩa | Tốt khi |
|---|---|---|
| `so_id` | Số tên sau khi nối track bị đứt, mỗi camera | thấp, nhưng chỉ khi các cột dưới không xấu đi |
| `track_moi_frame` | Số track trung bình mỗi frame | không tụt mạnh (tụt là bỏ sót người) |
| `phu_nguoi` | Tỉ lệ khung đúng cỡ người (theo hiệu chỉnh camera) mà có track bám | cao |
| `track_ma` | Tỉ lệ track không đúng cỡ người (ma) | thấp |
| `nhay` | Số lần track dời tâm hơn 0,5 lần chiều cao khung giữa hai frame (dấu hiệu tráo người) | thấp |
| `cao_hop_ly` | Chiều cao khung so với người mong đợi (trung vị); chỉ có ở cảnh có hiệu chỉnh | gần 1 |
| `so_giay_bao`, `id_moi_max_giay` (QĐ-45, dùng `--do-ben`) | Số giây bão và số ID mới nhiều nhất trong một giây | thấp |
| Bất biến ID chung (`--che-do ... --max-nguoi N`) | `dat` = true: không có hai hộp cùng ID chung trong một ảnh, số người không vượt số track cục bộ và `max_people` | true |
| QĐ-35: `khop` / `lech` / `khong_kiem_duoc` | Cặp track được gán cùng ID chung: chân cách nhau không quá 0,75 m (khớp), quá nhiều hơn (lệch), hay quá ít frame chung. Chỉ cảnh có `camera.json` (EPFL) | khớp nhiều, lệch ít |

Một thay đổi chỉ được giữ khi `so_id` giảm mà `phu_nguoi` không giảm, `track_ma` và `nhay` không tăng. Chỉnh trên một cặp camera, kiểm lại trên cặp kia.

### Đo độ bền theo từng giây (QĐ-45, [22](22_do_ben.md))

Không có nút mới. Dùng khi sửa thứ liên quan tới nhiễu toàn khung, để thấy "bão ID" (vài giây sinh hàng trăm ID) và chắc rằng lúc yên không xấu đi:

```bash
python -m tools.hieu_chinh --scene <cảnh> --max-frames N --do-ben [--chay-them "--che-do goc"]
python -m tools.chan_doan_do_ben --scene <cảnh> --so-voi <thư mục mốc>      # thêm dong_y_luc_yen
```

Đọc: `so_giay_bao` và `id_moi_max_giay` càng thấp càng tốt; `dong_y_luc_yen` gần 1 là lúc yên không bị phá. **Ngưỡng của thước** (`BURST_FG` 0,2; `CALM_IOU` 0,5; `CALM_MARGIN_S` 1) là hằng trong code và **không chỉnh**, để không chỉnh thước cho đẹp số.

## 2. Quy trình nên làm

1. Đổi **một** tham số (dùng `--set` với 2–3 giá trị quanh giá trị hiện tại).
2. Giữ giá trị mới khi `DIEM` tăng, nhận dạng lại không giảm, và các cảnh chưa có đáp án không xấu đi (số ID không tăng nhiều, track mỗi frame không tụt).
3. Sửa giá trị đó trong `config.yaml`, chạy lại `python -m tools.hieu_chinh` để có mốc mới.
4. Gộp nhiều thay đổi tốt thì **phải chấm lại bản gộp**: các tham số ảnh hưởng lẫn nhau, hai thay đổi riêng lẻ đều tốt có khi gộp lại thì tệ.
5. Ghi giá trị đã thử và điểm vào mục 4 để báo cáo.

**Cẩn thận "học tủ":** đừng chỉnh chỉ cho một cảnh hay một cặp camera. Nên chỉnh trên một cặp camera rồi kiểm tra lại trên cặp kia. Thay đổi chỉ hơn 0,005 điểm thì coi như bằng nhau.

## 3. Danh sách các chỗ chỉnh

Ký hiệu: ↑ = tăng giá trị, ↓ = giảm giá trị. ★ = nên thử trước.

### Độ phân giải xử lý (`processing`)

Xem [20](20_co_xu_ly.md), QĐ-42.

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| `processing.max_width` | 640 | Khung rộng hơn mức này được thu nhỏ một lần ở đầu vào (pixel); 0 = không thu nhỏ | Giữ được người ở xa, nhưng chậm hơn và ngưỡng pixel lệch thang EPFL hơn | Nhanh hơn, mịn nhiễu hơn; hạ 480 nếu video vẫn nhiễu hoặc chậm; người ở xa dễ bị mất |
| `processing.interpolation` | area | `area` (trung bình theo vùng, mịn nhiễu nén) hoặc `linear` | | |

Video có chiều rộng ≤ `max_width` (EPFL 360, MEVA 640, `hanh_lang` cam_b 640) không bị thu nhỏ, nên kết quả không đổi. Đổi `max_width` thì chấm lại `phu_nguoi`, `track_ma`, `so_id`, nhất là ở cảnh có người xa.

### Ổn định hình (`stabilization`)

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| `enabled` | true | Bật bù camera trôi/rung | | false: tắt (chỉ nên tắt khi chắc camera đứng yên) |
| `min_shift_px` | 1,0 | Góc ảnh dời ít hơn bấy nhiêu thì coi như camera đứng yên | Bỏ qua rung nhẹ | Bù cả rung rất nhỏ (ảnh bị nội suy nhiều hơn) |
| `ransac_threshold_px` | 2,0 | Điểm lệch quá mức này bị coi là điểm trên người, không phải nền | | |
| `max_corners`, `min_inliers` | 300, 20 | Số điểm nền dùng để đo độ trôi; tối thiểu bấy nhiêu điểm khớp | | |

### Bước C: tìm người (`detection`)

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| ★ `mog2_learning_rate` | 0,001 | MOG2 "quên" nền cũ nhanh cỡ nào; cần khoảng 1/giá trị frame để theo kịp | Người đứng yên bị nuốt vào nền nhanh hơn; theo kịp ánh sáng đổi tốt hơn | Giữ người đứng yên lâu hơn; ánh sáng đổi thì báo nhầm lâu hơn, để lại "bóng ma" |
| ★ `mog2_var_threshold` | 16 | Khác nền bao nhiêu mới tính là chuyển động | Ít báo nhầm, nhưng người mặc màu gần nền bị thủng nhiều hơn | Thấy người rõ hơn, nhưng báo nhầm nhiều hơn |
| ★ `min_area` | 300 | Khung nhỏ hơn bấy nhiêu pixel thì bỏ | Bớt khung rác và mảnh vụn; người ở rất xa có thể bị bỏ | Giữ được người ở xa, nhưng thêm rác |
| `max_area`, `min_ratio`, `max_ratio` | 40000; 1,0; 6,0 | Khung to quá, hoặc dẹt/cao bất thường thì bỏ | | |
| `close_kernel` | [3, 9] | "Cây cọ" dựng đứng để nối thân với chân | Nối được chỗ đứt lớn hơn, nhưng dễ dính hai người | Ít dính người, nhưng người dễ vỡ mảnh |
| `group_max_height_ratio` | 1,15 | Gộp hai mảnh khi khung gộp không cao quá bấy nhiêu lần một người | Gộp được nhiều mảnh hơn, nhưng dễ gộp nhầm hai người đứng trước – sau | Gộp ít hơn, nhiều mảnh rời hơn |
| `group_max_gap_ratio` | 1,0 | Khoảng hở tối đa giữa hai mảnh (× chiều cao mảnh) | | |
| `height_model.max_residual` | 0,15 | Đường chiều cao lệch các điểm quá mức này thì không dùng mô hình (QĐ-30) | Dùng mô hình cả khi khớp kém | Tắt mô hình sớm hơn |
| `height_model.quantile` | 90 | Lấy mức cao bao nhiêu % trong mỗi dải làm "chiều cao một người" | Đường chiều cao cao hơn | Đường thấp hơn |
| `height_model.max_frame_foreground_share` | 0,3 | Frame có tỉ lệ foreground lớn hơn mức này (khung bão) thì không dùng để ước lượng chiều cao (QĐ-43) | Cho cả frame bão vào, đường chiều cao dễ lệch | Loại nhiều frame hơn, có thể thiếu điểm |
| `height_model.clean_border_px` | 2 | Box cách mép ảnh không quá chừng này (người bị cắt) thì bỏ khi ước lượng (px) | Bỏ nhiều box hơn | Giữ cả người bị cắt, kéo đường xuống thấp |
| `height_model.clean_max_area_fraction` | 0,95 | Box có diện tích ≥ tỉ lệ này × `max_area` ("kẹt trần" diện tích) thì bỏ khi ước lượng | Giữ cả box rất to | Bỏ nhiều box to hơn |
| `height_model.fallback_max_spread` | 0,2 | Bảng chiều cao dự phòng: dải y_chân có độ tản phần trên (P90 − P75)/P90 lớn hơn mức này là mơ hồ, bảng bỏ qua dải đó | Dùng cả dải mơ hồ | Bảng thưa hơn |
| `height_model.fallback_min_height_ratio` | 0,5 | Bảng dự phòng: box phải cao ≥ tỉ lệ này × chiều cao trong bảng mới được sinh track (yếu hơn 0,7 của đường thẳng) | Khắt khe hơn, ít track mảnh | Dễ sinh track mảnh. *(Từ QĐ-43 bổ sung, bảng dự phòng đã nối: chỉ dùng khi cả đường thẳng thô lẫn đường thẳng sạch đều bị loại, ví dụ MEVA cam_c; [21](21_sinh_track_ben_vung.md).)* |

### Bù phơi sáng / cân bằng trắng (`detection.exposure`, QĐ-41, [19](19_bu_phoi_sang.md))

Camera tự đổi độ sáng hoặc tông màu cả khung làm MOG2 coi gần hết ảnh là chuyển động (bão ID). Bước này đo hệ số sáng từng kênh rồi chia lại trước khi đưa vào mô hình nền.

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| ★ `enabled` | true | Bật / tắt bù | | Tắt: trở lại hành vi trước QĐ-41 (bão ID ở video tự quay) |
| `mode` | gain | `gain`: chia mỗi kênh cho một hệ số; `lut`: đường cong tông từng kênh | | `lut` bù mạnh hơn khi phơi sáng tăng rất nhiều (tốt hơn ở MEVA) nhưng làm EPFL c2_c3 xấu (`so_id` 55 → 71) |
| ★ `dead_band` | 0,02 | Mọi kênh lệch khỏi 1 (hệ số − 1, lấy giá trị tuyệt đối) nhỏ hơn mức này thì để nguyên frame | EPFL ít bị bù hơn, nhưng bão nhỏ lọt qua. **0,05 đã thử và loại**: video thật xấu hẳn (MEVA cam_a 64 ID) | Bù cả dao động nhỏ, EPFL lệch mốc nhiều hơn |
| `skip_uniform_darkening` | true | Cả ảnh tối đi đều (mọi kênh hệ số < 1, chênh nhau < `dead_band`) thì không bù, vì khử bóng của MOG2 tự lo | Tắt (false): bù cả trường hợp này, MEVA cam_c giây 131 xấu đi (foreground 3,3% → 6,6%) | |
| `smoothing` | 1,0 | α làm mượt hệ số: ĝ ← (1 − α)·ĝ + α·g; 1 = dùng ngay | Theo kịp camera đổi 3–4% mỗi frame | Mượt hơn nhưng trễ |
| `gain_min`, `gain_max` | 0,5; 2,0 | Kẹp hệ số mỗi kênh vào khoảng này (lần) | | |
| `sample_step_px` | 8 | Bước lưới lấy mẫu (px) | Ít mẫu, nhanh, kém chắc | Nhiều mẫu, chậm |
| `dark_min`, `bright_max` | 30; 250 | Bỏ mẫu có nền tối hơn / sáng hơn mức này (thang 0–255): tối thì tỉ số nhiễu, cháy sáng thì không đổi theo hệ số | | |
| `exclude_dilate_px` | 16 | Nới vùng loại trừ (mask thô frame trước + box người) thêm bấy nhiêu px mỗi phía | Loại người sạch hơn, mất mẫu | Người còn sót trong mẫu |
| `min_valid_share` | 0,2 | Tập mẫu ít hơn tỉ lệ này của lưới thì đo lại không loại trừ; vẫn ít thì giữ hệ số cũ | | |
| `lut_bin_px`, `lut_min_count` | 16; 30 | Chỉ khi `mode: lut`: bề rộng mỗi khoảng độ sáng nền (mức xám) và số mẫu tối thiểu mỗi khoảng | | |

### Ánh sáng cục bộ (`detection.local_light`, `detection.mog2_var_min`, QĐ-46, [19](19_bu_phoi_sang.md))

Nắng qua cửa mở hay đèn hắt lên tường chỉ làm sáng MỘT VÙNG, hệ số cả ảnh không bù được. Bộ lọc này trả về nền những pixel "chỉ sáng lên nhẹ mà vẫn giữ vân và màu". Không phải học máy: chỉ là tương quan chéo chuẩn hóa (NCC) và tỉ số sáng. **BẬT mặc định theo lựa chọn của người dùng (2026-11-30)**; giới hạn: EPFL c0_c1 cam_a `so_id` 34 → 37.

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| ★ `local_light.enabled` | true | Bật / tắt bộ lọc | | Tắt: EPFL c0_c1 cam_a về 34 ID, nhưng MEVA cam_b trở lại bão nắng (p99 0,299, `so_id` 58) |
| `local_light.window` | 7 | Cạnh cửa sổ tính thống kê cục bộ (px, số lẻ) | Mượt hơn, kém chi tiết | Nhiễu hơn |
| `local_light.ncc_min` | 0,85 | NCC tối thiểu giữa frame và nền để coi là "cùng vân" (−1…1) | Khắt khe: xóa ít pixel | Dễ xóa nhầm người áo sáng |
| `local_light.brighten_min`, `brighten_max` | 0,02; 2,5 | Tỉ số sáng r = I/B phải nằm trong [1 + brighten_min, brighten_max] | Tăng min: chỉ lọc vùng sáng hẳn; giảm max: sáng mạnh coi là vật thật | |
| `local_light.bright_max` | 250 | Pixel cháy sáng (kênh sáng nhất ≥ mức này) giữ là foreground | | Thử 0,03 / 0,05 cho `brighten_min` không giúp EPFL (vẫn 37) |
| `local_light.chroma_tol` | 0,05 | Lệch sắc độ tối đa so với nền (0–1); áo màu vượt mức này nên không bị xóa | Xóa nhiều hơn, dễ xóa nhầm người | Xóa ít |
| `local_light.texture_min`, `flat_rule`, `smooth_max` | 3,0; true; 0,10 | Nền nhẵn (độ lệch chuẩn xám < `texture_min`) thì NCC vô nghĩa, dùng luật "r mượt" (σ_r/μ_r < `smooth_max`) | Tăng `smooth_max`: xóa nhiều tường nắng hơn, dễ xóa nhầm | |
| `exposure.uniform_darkening_spread` | 0,02 | Độ tản tối đa giữa 3 kênh (lần) để còn gọi là "tối đi đều" cho `skip_uniform_darkening` (trước đây dùng `dead_band`) | Bỏ qua bù ở nhiều trường hợp hơn | |
| `mog2_var_min` | 4,0 | Sàn phương sai MOG2 cho mỗi pixel (độ nhiễu tối thiểu): nền quá "phẳng" thì thay đổi nhỏ cũng thành foreground | Ít nhạy, người áo giống nền dễ mất | Nhạy hơn, nhiều nhiễu |

Sau khi sửa, chấm cả bốn cảnh (EPFL c0_c1, c2_c3, hành lang, MEVA) bằng QĐ-34 và độ bền ([22](22_do_ben.md)); EPFL không được xấu hơn dung sai, vì camera EPFL cũng tự chỉnh sáng nhẹ.

### Bước D: bám người (`people_tracker`, `kalman`)

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| ★ `iou_gate` | 0,2 | Khung mới phải chồng lên khung cũ ít nhất bấy nhiêu mới được ghép | Ít ghép nhầm sang người khác; người đi nhanh dễ bị mất | Ghép được người đi nhanh, nhưng dễ ghép nhầm |
| ★ `max_misses` | 3 | Mất dấu quá bấy nhiêu frame thì bỏ track | Giữ track lâu hơn khi bị che; nhiều track "ma" trôi lâu hơn | Bỏ track ma sớm; người bị che lâu thì đổi tên |
| ★ `merge_max_frames` | 90 | Hai người dính nhau tối đa bấy nhiêu frame thì bỏ track đứng sau | Giữ tên qua lần dính lâu (IDF1); nhưng box sai lâu hơn (MOTA) | MOTA tăng nhưng IDF1 giảm |
| `confirm_hits` | 3 | Phải thấy liên tiếp bấy nhiêu frame mới tính là người thật | Ít track rác, nhưng nhận người chậm hơn | Nhận nhanh, thêm rác |
| `merge_coverage`, `merge_keep_coverage` | 0,6; 0,3 | Ngưỡng vào / ở lại trạng thái "đang dính" (độ trễ, QĐ-24) | | |
| `recover_min_color_similarity` | 0,5 | Lúc tách nhóm, màu áo phải giống ít nhất bấy nhiêu mới nhận lại tên | Ít tráo tên khác màu; ánh sáng đổi thì mất tên | |
| `new_track_min_height_ratio` | 0,7 | Khung phải cao ít nhất bấy nhiêu lần một người mới được đặt tên mới (QĐ-27) | Ít track mảnh, nhưng người bị che một phần chậm có tên | 0 = tắt |
| `new_track_max_iou` | 0,3 | Khung thừa chồng lên track đang có từ mức này thì không tạo tên mới | | |
| `static_max_frames` | 300 | Đứng yên tối đa bấy nhiêu frame thì bỏ track | | |
| `birth_max_foreground_share` | 0,3 | Frame có tỉ lệ foreground lớn hơn mức này (khung bão) thì không sinh track mới; track đang có vẫn cập nhật (QĐ-43) | Cho sinh track cả khi nhiễu nhiều: bão ID quay lại | Chặn cả khi có nhiều người thật; người mới vào chậm có ID. 1 = tắt |
| `new_track_max_inside_ratio` | 1,01 | Khung thừa nằm trong một track đang có từ tỉ lệ này trở lên (0–1) thì không sinh track mới; 1,01 = tắt (QĐ-43 bổ sung; 0,85 làm hành lang cam_b tăng 3 ID nên giữ tắt) | Ít chặn | Chặn nhiều mảnh vụn, dễ chặn nhầm người đứng sát nhau |
| `tentative_max_misses` | 0 | Track mới (`tentative`) được phép mất bấy nhiêu frame mà không bị bỏ. 1–2 đã thử: tăng ID và track ma, nên giữ 0 | Giữ mảnh chập chờn, nhưng nhiều ID và track ma hơn | 0 = bỏ ngay lần mất đầu |
| `static_stop_after_frames` | 5 | Track `static` quá bấy nhiêu frame thì đặt vận tốc Kalman về 0 để box không trôi (`stop()`); 0 = tắt | Box trôi lâu hơn trước khi dừng | Dừng sớm, có thể dừng nhầm khi người chỉ khuất ngắn |
| `static_min_visible_fraction` | 0,85 | Track `static` có dưới tỉ lệ này box nằm trong ảnh thì kết thúc; 0 = tắt | Kết thúc sớm hơn track trôi ra mép | Giữ lâu hơn track trôi ra ngoài |
| `kalman.acceleration_std_px` | 0,1 | Người đổi tốc độ, đổi hướng nhiều cỡ nào | Kalman bám nhanh theo khung mới; đoán khi bị che kém hơn | Đoán mượt khi bị che; chậm theo khi người đổi hướng |

### Nối các đoạn track bị đứt (`tracklet_linking`)

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| ★ `min_color_similarity` | 0,3 | Hai đoạn phải giống màu ít nhất bấy nhiêu mới nối | Ít nối nhầm, nhưng nối được ít | Nối được nhiều, có thể nối nhầm |
| `max_gap_frames` | 120 | Khoảng hở thời gian tối đa giữa hai đoạn | | |
| `max_dist_ratio` | 3,0 | Chỗ bắt đầu đoạn sau lệch khỏi chỗ đoán tối đa (× đường chéo khung) | | |
| `max_cost` | 1,3 | Chi phí tối đa để được nối (vị trí + màu) | Nối nhiều hơn, ít ID hơn; có thể nối nhầm | Nối ít hơn |

### Bước F, G: ngoại hình và ghép hai camera (`features`, `reid`)

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| `reid.match_threshold` | 0,3 | Điểm giống dưới mức này thì "không khớp ai" | Chắc chắn hơn, nhưng nhiều người không được ghép | Ghép được nhiều, dễ ghép nhầm |
| `reid.weight_feature`, `weight_color`, `weight_geometry` | 0,4; 0,4; 0,2 | Trọng số điểm keypoint, màu, vị trí sàn | | |
| `reid.geo_sigma_px` | 25 | Lệch bao nhiêu pixel thì điểm vị trí sàn còn khoảng 0,6 | Dễ dãi với sai số sàn | Khắt khe |
| `features.method` | sift | sift, orb, sift_auto, asift (QĐ-14) | | |
| `features.max_keypoints` | 200 | Số điểm đặc trưng tối đa mỗi ảnh | | |

### ID chung: hai chế độ (`system`, `identity`, `identity_online`, `identity_offline`, `floor_map`)

Hướng dẫn chung: [16](16_ban_do_san.md), [17](17_ngoai_tuyen.md), [18](18_truc_tuyen.md). *(Giá trị theo `config.yaml` hiện tại, đã gộp hai chế độ, QĐ-44.)*

**Chấm riêng từng chế độ:**
```bash
python chay.py --scene data/canh/epfl_lab4p_c0_c1 --out outputs/<thư mục> [--che-do truc_tuyen|ngoai_tuyen|ca_hai|goc] [--cameras cam_a,cam_c]
python -m tools.cham_khong_dap_an --run outputs/<thư mục> --scene data/canh/epfl_lab4p_c0_c1 --che-do ngoai_tuyen   # hoặc truc_tuyen
python -m tools.cham_khong_dap_an --run ... --scene ... --che-do truc_tuyen --max-nguoi 4   # kiểm số người không vượt 4
```
`--che-do goc` (mặc định) chấm kết quả cũ (`tracks_linked.csv`). Hai chế độ mới được chấm cho từng biến thể (`ngoai_hinh`, `ngoai_hinh_san`), ghi `<chế độ>/khong_dap_an.json`. Nhớ: kiểm tra sàn QĐ-35 chỉ độc lập với biến thể `ngoai_hinh`.

| Tham số | Hiện tại | Nghĩa | ↑ thì | ↓ thì |
|---|---|---|---|---|
| `system.mode` | ca_hai | `truc_tuyen`, `ngoai_tuyen`, `ca_hai` (một lượt bám người, ra cả hai) hoặc `goc` (đường cũ ghép một-một cam_a ↔ cam_b, để so sánh). `chay.py --che-do` ghi đè | | |
| ★ `system.max_people` | −1 | Số người tối đa; −1 = không giới hạn | Gần như không tác dụng | Ít ID hơn, nhưng track ma có thể bị ép vào người thật (đặt đúng số người nếu biết chắc) |
| `identity.max_speed_mps` | 2,0 | Tốc độ đi nhanh nhất (m/giây) | Vòng tròn với tới to: dễ ghép, dễ ghép nhầm | Khắt khe; người đi nhanh bị cấm ghép |
| `identity.base_radius_m` | 0,5 | Sai số đo chân khi vừa thấy (m) | Dễ dãi với chân đo lệch | Khắt khe |
| `identity.max_radius_m` | 5,0 | Bán kính với tới lớn nhất (m) | Mất dấu lâu vẫn ghép được | Mất dấu lâu thì người cũ thành người mới |
| ★ `identity.weight_floor`, `weight_color` | 0,7; 0,3 | Trọng số vị trí sàn và màu áo | Tăng sàn: tin hình học hơn; tăng màu: tin ngoại hình hơn (ở 360×288 màu phân biệt kém) | |
| ★ `identity.min_color_similarity` | 0,3 | Màu giống dưới mức này thì cấm ghép (đo: cùng người 0,82–0,86, khác người 0,48–0,64) | Ít ghép nhầm; ánh sáng đổi thì mất người | Dễ dãi |
| ★ `identity.max_cost` | 1,0 | Chi phí gộp lớn nhất để được ghép | Ghép nhiều hơn, ít ID hơn; dễ ghép nhầm | Ghép ít, nhiều ID hơn |
| `identity.covis_min_frames` | 10 | Hai camera cùng thấy ít nhất bấy nhiêu frame mới kết luận "cùng lúc" hay "xung đột" | Chắc chắn hơn, ít cặp được xét | Nhiều cặp xét hơn, dễ nhầm do vài frame đo sai |
| `identity.covis_cost_scale` | 0,01 | Hệ số nhân chi phí cạnh "cùng lúc" (ngoại tuyến): nhỏ hơn 1 thì cạnh cùng lúc được gộp TRƯỚC cạnh nối tiếp (QĐ-47) | 1 = như cũ: nhóm lẫn người | |
| ★ `identity.appearance_max_cost` | 0,6 | Như `max_cost` nhưng riêng biến thể `ngoai_hinh` (chi phí = 1 − độ giống màu) | Ghép nhiều hơn, dễ nhầm (1,0: lệch 34/24; 0,5: lệch 11/8 nhưng bắt ít cặp) | Khắt khe |
| `identity.gray_world_per_frame` | false | true: cân màu gray-world tính lại từ chính frame lấy mẫu (camera tự đổi cân bằng trắng); false: một lần từ frame 0 | Theo kịp camera đổi màu, chậm hơn | |
| `identity.covis_match_m` | 0,75 | Cùng thấy mà chân cách ≤ mức này thì có thể cùng người (m) | Dễ gộp, dễ nhầm hai người đứng gần | Khắt khe |
| `identity.covis_conflict_m` | 1,5 | Cùng thấy mà chân cách > mức này thì chắc chắn khác người (m) | Cấm ít, dễ gộp nhầm | Cấm nhiều, có thể cấm nhầm khi chân đo lệch |
| `identity.max_overlap_frames` | 3 | Hai track cùng camera được chung tối đa bấy nhiêu frame mà vẫn có thể cùng người | Cho phép track cũ trôi lâu hơn | Hai track chung 4 frame bị cấm; một người bị cắt có thể thành hai |
| `identity_offline.min_person_frames` | 25 | Nhóm ít frame hơn mức này nhận −1 (ngoại tuyến) | Bỏ nhiều track ma, mất người đi nhanh qua | Giữ nhiều người ma |
| `identity_online.covis_first` | true | Track chờ được ghép trước với người ĐANG được camera khác theo dõi (cùng lúc), rồi mới tới người đã mất dấu (QĐ-47) | false: ghép chung một lượt như cũ, dễ nhầm hơn | |
| `identity_online.bind_after_frames` | 10 | Track phải thấy chân tin được bấy nhiêu lần mới được gắn | Gắn chậm nhưng chắc | Gắn sớm, dễ gắn nhầm |
| `identity_online.max_wait_frames` | 50 | Chờ quá bấy nhiêu frame mà chưa ghép được thì tạo người mới | Chờ lâu hơn: ít người mới thừa, nhưng người mới thật bị trễ ID | Nhiều người thừa |
| `identity_online.color_every_frames` | 5 | Lấy mẫu màu mỗi bấy nhiêu frame | Nhanh hơn, ít mẫu | Nhiều mẫu hơn, chậm |
| `identity_online.split_distance_m`, `split_frames` | 1,0; 10 | Chân hai track cùng người lệch quá mức này liên tục bấy nhiêu frame thì tách | Tách ít | Tách nhiều, có thể tách nhầm khi chân đo lệch |
| `identity_online.kalman_*` | 0,02; 0,15; 0,1 | Nhiễu gia tốc (m/frame²), sai số đo (m), vận tốc ban đầu (m/frame) | | |
| `floor_map.epfl_metres_per_unit` | 0,0185 | Mét mỗi đơn vị file EPFL (ước lượng QĐ-35) | Mọi khoảng cách mét lớn lên | Nhỏ đi |
| `floor_map.foot_border_px` | 2 | Hộp cách mép ảnh ≤ mức này thì chân không tin | Bỏ nhiều chân hơn | Giữ cả chân bị cắt |
| `floor_map.min_height_ratio`, `max_height_ratio` | 0,7; 1,4 | Chân chỉ tin khi chiều cao hộp trong khoảng này so với người mong đợi | Khắt khe hơn khi tăng min / giảm max | Dễ dãi |

Quy trình: đổi một tham số, chạy lại `chay.py`, chấm cả hai chế độ và cả hai biến thể; giữ khi số ID giảm mà `phu_nguoi`, `khop` không xấu đi và `lech`, `track_ma`, `nhay` không tăng.

### Không nên đụng

Các công tắc sau chỉ để làm thí nghiệm so sánh; bật lên thì kết quả xấu đi (đã thử, xem [11](11_tracker_moi.md), QĐ-24, QĐ-26):
- `appearance_weight` (0), `appearance_update_rate` (1,0), `template_search` (false);
- `fragment_max_vertical_overlap` (−1), `guard_shrink` (true).

> **Giá trị trong bảng trên là giá trị đang dùng sau hai vòng hiệu chỉnh (QĐ-29).** Mục 4–6 ghi lại quá trình.

## 4. Mốc hiện tại và lịch sử

**Mốc trên video của nhóm** (2026-11-23, EPFL 4 người, chưa có đáp án): số ID sau khi nối 42 / 26 (c0 + c1) và
56 / 75 (c2 + c3); chi tiết ở [12](12_he_thong.md). Vì **chưa có cảnh nào có đáp án**, cột `MOTA`, `IDF1`, `DIEM`
trong bảng điểm còn trống. Khi chưa có đáp án, chỉ nên chỉnh những thay đổi làm giảm số ID mà không làm tụt số
track mỗi frame, và phải xem lại video debug.

**Mốc đợt 0** (2026-11-29, code commit cc98b07, `config.yaml` hiện tại; mọi cảnh chưa có đáp án, chấm bằng bài chấm QĐ-34/35). Chi tiết: `outputs/moc_truoc_khi_sua/BANG_MOC.md`. ID thô là số tên trong `tracks.csv`; `so_id` là sau khi nối track bị đứt.

| Cảnh / camera | ID thô | so_id | track/frame | phu_nguoi | track_ma | nhay | cao_hop_ly |
|---|---|---|---|---|---|---|---|
| epfl c0_c1 / cam_a | | 36 | 3,27 | 0,911 | 0,034 | 4 | 0,99 |
| epfl c0_c1 / cam_b | | 16 | 3,02 | 0,928 | 0,020 | 5 | 1,02 |
| epfl c2_c3 / cam_a | | 55 | 3,11 | 0,886 | 0,051 | 3 | 0,99 |
| epfl c2_c3 / cam_b | | 81 | 3,00 | 0,874 | 0,065 | 3 | 1,00 |
| hanh_lang / cam_a | 860 | 132 | 3,66 | 0,573 | 0,167 | 3 | không có |
| hanh_lang / cam_b | 180 | 35 | 2,73 | 0,750 | 0,077 | 1 | không có |
| meva / cam_a | 110 | 26 | 1,52 | 0,528 | 0,048 | 0 | không có |
| meva / cam_b | 668 | 91 | 2,24 | 0,503 | 0,120 | 0 | không có |
| meva / cam_c | 150 | 7 | 0,70 | 0,629 | 0,037 | 0 | không có |

Ghép hai camera theo sàn (QĐ-35, đường cũ ghép một-một; chế độ ID chung mới chưa nối vào `chay.py` ở mốc này):

| Cảnh | Biến thể | Ghép | Khớp | Lệch | Không kiểm được | Cặp hình học | Bắt được |
|---|---|---|---|---|---|---|---|
| c0_c1 | ngoai_hinh | 14 | 0 | 5 | 9 | 15 | 0 |
| c0_c1 | ngoai_hinh_san | 15 | 3 | 2 | 10 | 15 | 3 |
| c2_c3 | ngoai_hinh | 21 | 3 | 5 | 13 | 27 | 2 |
| c2_c3 | ngoai_hinh_san | 22 | 6 | 2 | 14 | 27 | 4 |

**Lịch sử:** các vòng dò ngày 2026-11-22 (QĐ-29) chấm chủ yếu trên video máy vẽ, nên **không còn dùng làm căn cứ**
(QĐ-31). Các giá trị đang dùng trong `config.yaml` là kết quả của các vòng đó, nên **cần dò lại khi có đáp án**.
Nên dò trước các tham số sau:
- `reid.match_threshold` (0,3): trên video thật, điểm ghép thường thấp hơn trên video máy vẽ;
- `tracklet_linking.min_color_similarity` (0,3): đo trên video của nhóm, cùng người giống màu 0,82–0,86, khác người 0,48–0,64, nên 0,3 có thể quá dễ dãi;
- `people_tracker.recover_min_color_similarity` (0,5): cùng lý do;
- `reid.weight_feature` / `weight_color` / `weight_geometry` (0,4 / 0,4 / 0,2): ở ảnh 360×288 điểm đặc trưng khớp ít, nên có thể cần tăng trọng số vị trí sàn.
