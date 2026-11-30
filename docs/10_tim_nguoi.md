# 10. Tìm người trong ảnh (bước C)

> Code: `src/tim_nguoi/mo_hinh_nen.py` (mô hình nền), `src/tim_nguoi/phat_hien.py` (tìm box). Tham số ở section `detection` của `config.yaml`.
> Gặp từ khó thì tra [tu_dien_thuat_ngu.md](tu_dien_thuat_ngu.md).

## Bài toán

Ở mỗi tấm ảnh, tìm những vùng **đang có vật chuyển động** và có hình dạng giống người. Kết quả là các box. Bước này **chưa biết ai là ai**; việc đó do tracker làm.

## Cách làm

0a. **Thu nhỏ khung** (QĐ-42, [20](20_co_xu_ly.md)). Khung rộng hơn `processing.max_width` (640) được thu nhỏ một lần ở đầu vào (`INTER_AREA`), để mọi ngưỡng pixel giữ nghĩa ở thang EPFL 360×288. Hộp ghi ra vẫn ở tọa độ video gốc.
0b. **Ổn định hình** (QĐ-30, `src/tim_nguoi/on_dinh_hinh.py`). Nếu camera trôi hoặc rung (quay cầm tay, chân máy không chắc), mỗi frame được dời và xoay lại cho khớp frame đầu. Cách làm: bám các điểm góc trên nền (tường, cột, lan can) bằng Lucas-Kanade, tính phép dời + xoay bằng RANSAC (bỏ các điểm nằm trên người đang đi). Camera đứng yên thì không đổi gì. Khung tìm được đổi ngược về tọa độ video gốc khi ghi ra file.
1. **Ảnh nền.** Mặc định dùng MOG2 (`detection.background: mog2`, QĐ-25). Cách còn lại: lấy trung vị của 30 tấm đầu (1 giây cảnh trống) làm ảnh nền.
1b. **Bù phơi sáng / cân bằng trắng** (QĐ-41, [19](19_bu_phoi_sang.md)). Camera tự đổi độ sáng hoặc tông màu cả khung thì gần như cả ảnh khác nền. Trước khi so với nền, đo hệ số sáng từng kênh `g_c = trung vị(I_c / B_c)` trên lưới mẫu ngoài vùng có người, rồi chia mỗi kênh cho hệ số đó. Không bù khi hệ số lệch khỏi 1 dưới 0,02 (vùng chết), khi cả ảnh tối đi đều (khử bóng lo), và trong giai đoạn khởi động của MOG2.
2. **So với nền.** Pixel nào khác nền nhiều (độ dài vector chênh lệch 3 kênh màu > 30) là foreground, tức "vùng chuyển động".
3. **Khử bóng.** Bóng làm sàn tối đi nhưng gần như giữ màu. Pixel nào như vậy thì bỏ.
4. **Làm sạch mask:**
   - opening để xóa chấm nhiễu;
   - closing với kernel **dựng đứng 3×9**, để nối thân với chân mà ít nối hai người đứng cạnh nhau.
5. **Gom cụm** (connected components). Mỗi cụm là một **mảnh**.
6. **Gộp mảnh của cùng một người** (QĐ-26). Người mặc áo trùng màu nền bị đứt thành đầu và chân. Trước khi chạy, hệ thống tự ước lượng **chiều cao người mong đợi theo vị trí chân** từ các frame đầu (`src/tim_nguoi/chieu_cao.py`). Hai mảnh xếp trên – dưới chỉ được gộp khi box gộp **không cao hơn một người**. Hai người đứng trước – sau gộp lại thì cao hơn hẳn, nên không bị gộp nhầm.
7. Lọc theo diện tích và tỉ lệ cao/rộng của người.
8. **Cập nhật nền có chọn lọc:** sau khi tracker chạy xong, nền chỉ được cập nhật ở những chỗ **không có người đang theo dõi**. Nhờ vậy người đứng yên không bị "nuốt" vào nền.

## Công thức

- Bù sáng: `g_c = trung vị_{p∈S} I_c(p) / B_c(p)`, `I'_c = I_c / g_c`; S là lưới mẫu ngoài vùng có người.
- Foreground: `‖I(x) − B(x)‖ > diff_threshold`.
- Bóng: `0,5 ≤ V_I / V_B ≤ 0,95`, `|S_I − S_B| ≤ 40` và `|H_I − H_B| ≤ 10`.
- Cập nhật nền: `B ← (1 − a)·B + a·I`, chỉ ở pixel không thuộc người. a = `update_rate`.
- Chiều cao mong đợi: `h(y) = a·y + b`, kẻ qua phân vị 90% chiều cao box trong từng khoảng 25 px của y_chân, bằng Theil–Sen: `a = trung vị((h_j − h_i)/(y_j − y_i))`, `b = trung vị(h_i − a·y_i)`.
- Ổn định hình: `M = estimateAffinePartial2D(điểm ở frame hiện tại → điểm ở frame đầu, RANSAC)`; frame dùng để tìm người là `warpAffine(frame, M)`; box gốc = box đã ổn định biến đổi bằng `M⁻¹`.
- Mô hình chiều cao chỉ được dùng khi `trung vị(|h_i − (a·y_i + b)| / h_i) ≤ 0,15`.
- Minh họa ổn định hình: `python -m tools.minh_hoa_on_dinh_hinh --video <video có camera bị trôi>` (ghi `outputs/explain/on_dinh_hinh/`).
- Minh họa: `python -m tools.minh_hoa_chieu_cao --video data/canh/epfl_lab4p_c0_c1/cam_b/video.avi --frame 1800` (ghi `outputs/explain/chieu_cao/`).
- Gộp hai mảnh khi: thẳng hàng dọc (chung ≥ 50% bề rộng), khoảng hở ≤ 1 × chiều cao mảnh cao hơn, và `cao_gộp ≤ 1,15 · h(y_chân_gộp)`.

## Kết quả trên video của nhóm (QĐ-32)

Bộ video EPFL 4 người chưa có đáp án, nên chưa tính được precision và recall. Kiểm tra bằng hình học thật của
camera: từ chân mỗi khung tìm được, file hiệu chỉnh EPFL cho biết người đứng đó cao khoảng bao nhiêu pixel. Ở
camera 0, frame 900–1300:
- **Khung đúng cỡ người:** chiều cao khung bằng trung vị **0,90 lần** chiều cao mong đợi (một nửa số khung nằm trong
  khoảng 0,60–1,02). Khung thấp hơn nhiều là mảnh người hoặc người bị che.
- **Tìm thấy người:** 40/41 frame được kiểm tra có ít nhất một khung.

Hai con số này nằm trong test `tests/test_that_tim_nguoi.py`. Recall thật (bao nhiêu người bị bỏ sót) chỉ đo được
khi nhóm khoanh đáp án ([15](15_du_lieu_that_va_dap_an.md)).

## Trên video thật EPFL

- Trừ nền trung vị báo nhầm khoảng 15% ảnh (tường, thảm), do video không có cảnh trống ở đầu và ánh sáng nhấp nháy. MOG2 chỉ báo nhầm 5%, nên MOG2 là mặc định (QĐ-25).
- MOG2 cập nhật nền ở mọi chỗ, kể cả chỗ có người. Với learning rate 0,005, người đứng yên khoảng 8 giây là bị nuốt vào nền. Hạ xuống 0,001 (khoảng 40 giây) thì người đứng yên được giữ (QĐ-28).
- Người mặc áo đen trước tường tối bị mất phần thân. Gộp mảnh theo chiều cao (bước 6) giảm số box mỗi frame từ 4,6 xuống 3,5.

## Nhiễu toàn khung (bão ID)

Trên video tự quay, camera đổi cân bằng trắng hoặc phơi sáng làm MOG2 coi 60–79% khung là foreground. Bước 1b làm foreground đỉnh ở hành lang giảm 79% → 8% (QĐ-41); phần bộ bám chặn sinh track khi khung bão ở [11](11_tracker_moi.md) (QĐ-43), thước đo ở [22](22_do_ben.md).

## Khi nào hỏng

- Camera rung hoặc trôi: cả ảnh khác nền.
- Hai người đi sát nhau: thành một cụm.
- Quần áo trùng màu nền: người bị "thủng", vỡ thành nhiều mảnh. Gộp theo chiều cao chữa được khi hai mảnh cách nhau không quá xa; mất hẳn cả người thì không chữa được. Hai người cùng áo đen chồng trước – sau có thể vẫn bị gộp nhầm.
- Sàn không phẳng hoặc camera nhìn ngang (không nhìn xuống): chiều cao không tăng đều theo vị trí chân, nên mô hình chiều cao sai.
- Phản chiếu trên kính, cửa đóng mở: báo nhầm.
- Ánh sáng đổi cục bộ (nắng qua cửa chỉ rọi một góc): bù phơi sáng đo hệ số chung cả khung nên không sửa được (QĐ-41, giới hạn).
- Cả ảnh tối đi đều: để MOG2 tự coi là bóng, không bù.
- Camera lia theo người hoặc rung mạnh: ổn định hình không bù nổi (nền thay đổi hẳn).

## Thầy có thể hỏi

- *"Vì sao không cập nhật nền ở chỗ có người?"* Để người đứng yên lâu không bị coi là một phần của nền rồi biến mất.
- *"Vì sao kernel closing dựng đứng?"* Để nối thân với chân (nằm trên dưới nhau), mà không nối hai người đứng cạnh nhau (nằm ngang hàng).
- *"Mô hình chiều cao có phải học máy không?"* Không. Đó là thống kê: lấy phân vị 90% chiều cao trong từng dải vị trí chân, rồi kẻ một đường thẳng qua các điểm đó (Theil–Sen, dùng trung vị). Không có nhãn, không có bộ phân loại.
- *"Sao không gộp mọi mảnh nằm trên – dưới?"* Vì trong hành lang nhìn dọc, người ở xa nằm ngay trên đầu người ở gần. Đã thử và điểm giảm (QĐ-26). Chiều cao mới phân biệt được: hai mảnh của một người gộp lại vẫn cao bằng một người.
- *"Bù sáng có phải học máy không?"* Không: tỉ số độ sáng frame so với nền và trung vị, tính lại ở từng frame ([19](19_bu_phoi_sang.md)).
- *"Camera không đứng yên thì sao?"* Thêm bước ổn định hình: bám các điểm trên nền bằng Lucas-Kanade, dùng RANSAC tính phép dời + xoay của cả khung hình (bỏ điểm trên người đang đi), rồi đưa frame về đúng chỗ của frame đầu. Video của nhóm quay bằng camera cố định nên bước này không làm thay đổi frame.
