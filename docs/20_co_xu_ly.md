# 20. Độ phân giải xử lý (QĐ-42)

Code: `src/tim_nguoi/co_xu_ly.py`, dùng trong `src/he_thong/mot_camera.py`. Cấu hình: section `processing`.
Minh họa: `python -m tools.minh_hoa_co_xu_ly` (ảnh vào `outputs/explain/co_xu_ly/`).

## Vấn đề
Mọi ngưỡng tính bằng pixel (`min_area` 300, `max_area` 40000, `min_piece_area`, kernel hình thái,
`exclude_margin_px`, `height_model.bin_px`, `new_track_border_px`, cửa sổ Lucas-Kanade...) được hiệu chỉnh trên ảnh
EPFL 360×288. Video tự quay `hanh_lang_tu_quay/cam_a` là 1280×720: người đứng gần có diện tích vượt `max_area` nên
bị bỏ mất, còn nhiễu nén nhỏ vẫn lọt qua `min_area`.

## Thuật toán
Thu nhỏ khung MỘT LẦN ở đầu vào, thay vì nhân khoảng 25 ngưỡng với hệ số thu phóng (diện tích theo s², kernel theo s,
dễ sót hoặc sai). Mọi ngưỡng giữ nguyên nghĩa của thang EPFL.

    s = min(1, max_width / W);  W_p = round(W·s);  H_p = round(H·s)
    s_x = W_p / W;  s_y = H_p / H

Thu nhỏ bằng `cv2.INTER_AREA` (trung bình theo vùng) nên còn làm mịn nhiễu nén.
Thứ tự: frame gốc → thu nhỏ → ổn định hình → tìm người → bám người.

### Đổi tọa độ về ảnh gốc
- Box: 4 góc → M⁻¹ của ổn định hình (nếu có) → chia (s_x, s_y) → min/max → làm tròn MỘT lần (làm tròn hai lần
  làm lệch 1–2 px).
- Mô hình chiều cao h = a·y + b: vì y_p = s_y·y và h_p = s_y·h nên h = a·y + b/s_y (a′ = a, b′ = b/s_y).
- Hợp đồng: `CameraProcessor.heights`, `.image_size`, `FrameResult.image`, mọi box ghi ra (`tracks.csv`,
  `detections.csv` kể cả cột `area` = w×h gốc) đều ở tọa độ GỐC. Detector và tracker giữ bản mô hình chiều cao ở
  tọa độ xử lý. `height_model.json` ghi tọa độ gốc, thêm khóa `he_so_thu_nho` = [s_x, s_y] chỉ khi s ≠ 1.
- `last_foreground` (mặt nạ foreground) ở tọa độ XỬ LÝ.

## Tham số (`config.yaml`, section `processing`)
| Khóa | Ý nghĩa | Đơn vị |
|---|---|---|
| `max_width` | chiều rộng tối đa khi xử lý; 0 = không thu nhỏ | pixel |
| `interpolation` | `area` (mịn nhiễu) hoặc `linear` | |

EPFL (360), MEVA (640), hanh_lang cam_b (640) có s = 1: đường code không đổi, kết quả giống từng byte.

## Khi nào hỏng
- Người rất xa, vốn nhỏ: thu nhỏ làm còn ít pixel hơn nữa (nay là ngưỡng `min_area` đúng thang EPFL).
- Camera có cỡ lẻ: s_x và s_y hơi khác nhau; vì vậy dùng hai hệ số riêng.

## Câu thầy có thể hỏi
- Vì sao thu nhỏ ảnh mà không chỉnh từng ngưỡng? (Một phép đổi, ngưỡng giữ nghĩa; chỉnh 25 ngưỡng dễ sai.)
- Thu nhỏ có mất người nhỏ không? (Có thể, đo bằng độ phủ `phu_nguoi` so với mốc.)
- Đây có phải học máy không? (Không: chỉ là nội suy ảnh INTER_AREA.)
