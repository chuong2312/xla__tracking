# 16. Bản đồ sàn: đổi chỗ chân trong ảnh thành chỗ đứng trên sàn (mét)

> Code: `src/san/ban_do.py` (`FloorMap`, `load_floor_map`), `src/san/diem_chan.py` (`reliable_foot`), `src/san/phep_chieu.py`, `src/san/camera_epfl.py`. Tham số: section `floor_map` của `config.yaml`.
> Quyết định: QĐ-37 (vị trí chân là manh mối chính), QĐ-35 (thang đo mét của EPFL).
> Gặp từ khó thì tra [tu_dien_thuat_ngu.md](tu_dien_thuat_ngu.md).
> Khác với [02_homography_san.md](02_homography_san.md): file 02 đổi điểm sàn **từ ảnh camera A sang ảnh camera B** (cần click tay điểm mốc). File này đổi điểm chân **từ ảnh sang bản đồ sàn có đơn vị mét**, dùng ma trận do EPFL đo sẵn, và là nền cho hai chế độ ID chung ([17](17_ngoai_tuyen.md), [18](18_truc_tuyen.md)).

## Bài toán

Cùng một người nhìn từ hai camera có hai toạ độ ảnh khác hẳn nhau, nên không so được "người này ở pixel (120, 240) của camera A có phải người kia ở pixel (300, 200) của camera B không". Nhưng nếu nhìn từ trên xuống thì hai camera thấy người đó đứng **đúng một chỗ trên sàn**. "Bản đồ sàn" là tấm bản đồ nhìn từ trên xuống đó, và đơn vị là mét nên có thể nói "người này đi nhanh nhất 2 m/giây, nên 3 giây sau không thể xa quá 6 m" (dùng ở [17](17_ngoai_tuyen.md) và [18](18_truc_tuyen.md)).

## Cách làm

**1. Ma trận ảnh → sàn.** Mỗi camera có một ma trận G cỡ 3×3 (EPFL đo sẵn trong `calibration-4p.txt`, mục "ground"). Cảnh ghi file hiệu chỉnh và chỉ số camera trong `camera.json` (do `tools/tao_san_epfl.py` ghi). `load_floor_map` đọc chúng. Thiếu `camera.json`, thiếu camera hay thiếu file hiệu chỉnh thì trả `None` (không báo lỗi): hệ thống bỏ biến thể "ngoại hình + sàn" và chỉ chạy "chỉ ngoại hình". Cảnh `hanh_lang_tu_quay` và `meva_truong_hoc` chưa có `camera.json`, nên hiện chỉ chạy được biến thể ngoại hình.

**2. Chỉ chiếu điểm chân.** Phép đổi chỉ đúng cho điểm nằm **trên mặt sàn**. Đầu, vai, tay ở cao hơn sàn nên bị đổi sai chỗ (người đứng càng xa tâm ảnh thì sai càng nhiều). Chân là điểm duy nhất chắc chắn chạm sàn. Với hộp `(x, y, w, h)`, điểm chân là giữa cạnh dưới: `(x + w/2, y + h)`.

**3. Chọn chân đáng tin** (`reliable_foot`). Cạnh dưới của hộp chỉ là chân khi hộp bao trọn người. Bỏ điểm chân khi:
- track không ở trạng thái `confirmed` hoặc `static` (`RELIABLE_FOOT_STATES`), tức là chưa xác nhận hoặc đang dính người khác (`merged`): cạnh dưới có thể là chân người khác;
- hộp chạm mép dưới, trái hoặc phải ảnh (cách mép ≤ `foot_border_px`): người bị cắt. Mép trên không tính, vì chân nằm dưới;
- chiều cao hộp không hợp với chiều cao người mong đợi tại hàng chân đó (mô hình chiều cao, [10](10_tim_nguoi.md)). Nếu mô hình cho chiều cao mong đợi ≤ 0 (quá xa, ngoài vùng ước lượng) thì cũng không tin. Nếu camera không có mô hình chiều cao (bị loại, QĐ-30) thì bỏ qua luật này.

## Công thức

Với điểm chân `(u₀, v₀)` trong ảnh:

```
[u, v, t]ᵀ = G · (u₀, v₀, 1)ᵀ          p = (u / t, v / t)          (đơn vị của file hiệu chỉnh)
vị trí sàn (mét) = p × epfl_metres_per_unit
```

Điều kiện chân tin được:

```
min_height_ratio  ≤  h / chiều_cao_mong_đợi(y + h)  ≤  max_height_ratio
```

Dưới 0,7 là mảnh vụn hoặc người bị che. Trên 1,4 là hộp dính nhiều người hoặc dính bóng.

Khoảng cách giữa hai người trên sàn là khoảng cách Euclid giữa hai điểm `p` (mét).

## Tham số (`floor_map`)

| Tham số | Giá trị | Nghĩa |
|---|---|---|
| `epfl_metres_per_unit` | 0,0185 | Mét ứng với 1 đơn vị của file EPFL (QĐ-35: 1,8–1,9 cm). `camera.json` ghi đè được bằng khoá `met_moi_don_vi` |
| `foot_border_px` | 2 | Hộp cách mép dưới/trái/phải ảnh không quá bấy nhiêu pixel thì coi là bị cắt |
| `min_height_ratio` | 0,7 | Hộp thấp hơn mức này (so với người mong đợi) thì chân không tin |
| `max_height_ratio` | 1,4 | Hộp cao hơn mức này thì chân không tin |

Hướng dẫn chỉnh: [14](14_hieu_chinh_tham_so.md), mục "ID chung".

## Khi nào hỏng

- **Sàn không phẳng** (bậc thang, dốc): phép chiếu giả định mặt phẳng, chân ở chỗ khác độ cao bị chiếu lệch.
- **Chân bị che** (bàn, người đứng trước): cạnh dưới hộp không phải chân thật mà vẫn qua bộ lọc chiều cao.
- **Dính bóng**: bóng dưới chân kéo cạnh dưới hộp xuống, chân bị đo xa hơn thật.
- **Thang mét chỉ là ước lượng** (QĐ-35). Sai thang thì mọi khoảng cách sai theo cùng tỉ lệ, nên các ngưỡng mét ở `identity` lệch theo.
- **Camera không có mô hình chiều cao** (nhiều video của nhóm bị loại, QĐ-30): chân tin được chỉ còn dựa vào trạng thái và mép ảnh, dễ lẫn mảnh vụn.
- **Cảnh chưa có `camera.json`**: không có bản đồ sàn, không có biến thể sàn.

## Câu thầy có thể hỏi

- *Vì sao chỉ chiếu điểm chân, không chiếu tâm hộp?* Vì ma trận chỉ đúng cho điểm trên mặt sàn; tâm hộp ở cao cỡ nửa người.
- *Ma trận G lấy ở đâu, có phải học từ dữ liệu không?* Do EPFL đo sẵn bằng hiệu chỉnh camera (hình học), nhóm không học gì. Cảnh tự quay muốn có thì phải hiệu chỉnh riêng.
- *Sai số khoảng bao nhiêu?* Chưa đo trực tiếp (không có đáp án vị trí). Gián tiếp: ở EPFL, cặp track cùng người cho khoảng cách chân trung vị không quá 0,75 m (QĐ-35).
- *Sàn không phẳng thì sao?* Báo trong phần giới hạn; vì vậy sàn chỉ là manh mối chính, màu áo là manh mối phụ, và luôn báo cáo riêng biến thể không dùng sàn (QĐ-02).
- *Vì sao 0,0185 m mỗi đơn vị?* Suy ra hai cách độc lập (QĐ-35): dựng lại ma trận camera và đòi tiêu cự ngang bằng tiêu cự dọc; và bề rộng người đo trên sàn khoảng 0,55 m.
