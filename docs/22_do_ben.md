# 22. Thước đo độ bền: "bão ID" (QĐ-45)

Code: `src/cham_diem/do_ben.py` (hàm thuần, chỉ nhận con số), `tools/chan_doan_do_ben.py` (chạy pipeline thật và đo),
`tools/hieu_chinh.py --do-ben` (bản nhẹ suy từ CSV), `tools/so_khop_moc.py --tat-ca` (so mã băm mọi CSV/JSON).
Test: `tests/test_do_ben.py`. Ảnh minh họa: `do_ben.png` do `chan_doan_do_ben` ghi (không có công cụ vẽ riêng).

## Vấn đề
Video tự quay bị nhiễu TOÀN KHUNG trong vài giây: điện thoại đổi cân bằng trắng (hanh_lang cam_a giây 26–29) hoặc đổi
phơi sáng (cam_b giây 44–45). MOG2 thấy gần như mọi pixel "thay đổi" nên coi 60–78% khung là foreground; bộ bám sinh
hàng trăm ID trong vài giây ("bão ID": cam_a có 860 ID thô, 155 ID mới trong MỘT giây). Các số QĐ-34 (so_id, phu_nguoi,
...) là một con số cho cả video nên không thấy được bão và không cho biết sửa có đúng chỗ hay không.

## Các chỉ số (mỗi camera, trong `do_ben.json`)
| Khóa | Cách tính | Ý nghĩa |
|---|---|---|
| `fg_p99_giay` | phân vị 99 của tỉ lệ foreground trung bình mỗi giây | độ nặng của bão (số lớn nhất, bỏ 1% ngoại lai) |
| `fg_tb_cua_so` | trung bình theo giây trong `--tu-giay..--den-giay` | chỉ có khi đặt cửa sổ; cửa sổ dài hơn bão thì số bị loãng |
| `so_giay_bao`, `cua_so_bao` | giây có fg > `BURST_FG` = 0,2 và các đoạn liền nhau | bão kéo dài bao lâu, ở đâu |
| `id_moi_max_giay` | số ID mới sinh nhiều nhất trong một giây (frame đầu tiên của `track_id`) | cường độ bão ID |
| `id_xac_nhan_moi_max_giay` | như trên nhưng tính ở lần đầu ở trạng thái confirmed/merged/static | bão lọt qua được bước xác nhận |
| `so_id_tho` | số `track_id` khác nhau trong tracks.csv (mọi trạng thái) | đúng định nghĩa mốc (860/180; meva 110/668/150) |
| `he_so_sang_min/max` | trung vị (frame / ảnh nền) từng kênh B/G/R | nguyên nhân: đổi trắng làm kênh lệch nhau, đổi sáng làm cả ba cùng lên |
| `rung_px_max`, `lech_on_dinh_px_max` | dời lớn nhất của 4 góc ảnh giữa hai frame (LK + RANSAC) / độ lệch bộ ổn định | loại trừ nguyên nhân rung tay |
| `so_voi.dong_y_luc_yen` | `calm_agreement`: tỉ lệ detection mốc được tìm lại (Hungarian, IoU ≥ 0,5) ở frame cách mọi cửa sổ bão ≥ 1 giây | sửa lúc bão không được phá lúc yên (gần 1 là tốt) |

Ảnh nền để tính hệ số sáng và vùng "sát cạnh": trung vị các frame cách nhau 25 frame trên cả video (không lấy frame đầu
vì có cảnh có người đứng sẵn). Ngưỡng đo (`BURST_FG`, `CALM_IOU`, `CALM_MARGIN_S`) là hằng trong code, không đưa vào config
để không ai chỉnh thước cho đẹp số.

## Cách dùng
    python -m tools.chan_doan_do_ben --scene hanh_lang_tu_quay --cameras cam_a --tu-giay 26 --den-giay 37 \
        --so-voi outputs/moc_truoc_khi_sua/do_ben/hanh_lang_tu_quay --out outputs/agent_X/NN_ten
    python -m tools.hieu_chinh --scene hanh_lang_tu_quay --max-frames 600 --do-ben --set "detection.min_area=[200, 400]"
    python -m tools.so_khop_moc --moc <mốc> --moi <mới> --tat-ca

## Mốc (code cc98b07, `outputs/moc_truoc_khi_sua/do_ben/`)
- hanh_lang cam_a: giây 26 = 0,32; 27 = 0,77; 28 = 0,78; 29 = 0,66; mọi giây khác ≤ 0,08. cam_b: giây 44 = 0,78; 45 = 0,32.
- meva cam_b: tối đa 47 ID mới mỗi giây; ID thô 110 / 668 / 150.
- Cổng của thước: đỉnh fg theo giây ≥ 0,6 và `cua_so_bao` phủ đúng các giây bão. (Cổng "trung bình ≥ 60% cả cửa sổ
  26–37" sai về số học vì bão chỉ dài 4 giây.)

## Khi nào hỏng / hạn chế
- Nhiễu cục bộ (một vùng nhỏ) không vượt 0,2 nên không bị tính là giây bão.
- Cảnh quá đông người: fg cao thật, không phải bão; đối chiếu `he_so_sang` để phân biệt.
- `hieu_chinh --do-ben` không có fg/hệ số sáng (cần video); `dong_y_phat_hien` của nó tính trên MỌI frame.
- Mốc `calm_agreement` phụ thuộc cửa sổ bão của cả hai lượt (hợp của hai tập).

## Câu thầy có thể hỏi
- "Thước này có phải học máy không?" Không: chỉ đếm, trung vị, phân vị và ghép Hungarian trên số liệu.
- "Vì sao không chỉ đếm số ID?" Gộp nhầm cũng làm số ID giảm; thước cắt theo giây và kiểm lúc yên.

## Kiểm lượt chuyển camera bằng mắt (E2, QĐ-45 bổ sung)

**Vấn đề.** Không có đáp án nên không đo được "người rời camera A rồi xuất hiện ở camera B có giữ ID chung không".
Cách khách quan nhất có thể: công cụ chỉ liệt kê và dựng clip, người dùng xem rồi ghi dung / sai / khong_ro.

**Lệnh** (`tools/danh_sach_chuyen_camera.py`, logic ở `src/cham_diem/chuyen_camera.py`):
```bash
python -m tools.danh_sach_chuyen_camera --run outputs/he_thong/<cảnh> --scene data/canh/<cảnh> \
    --che-do ngoai_tuyen --bien-the ngoai_hinh_san [--toi-da 20] [--clip-giay 3] [--ca-chong]
python -m tools.danh_sach_chuyen_camera --doc-danh-gia <chuyen_camera.csv> [...]
```
Ghi `<run>/<chế độ>/chuyen_camera_<biến thể>/chuyen_camera.csv`, `clip_NNN.mp4`, `README.txt`.

**Định nghĩa.** Đoạn = các frame liền nhau của cùng (ID chung, camera); mất dấu ≤ 1 giây (`MERGE_GAP_S`) vẫn là một đoạn.
Lượt `noi_tiep`: đoạn ở camera X kết thúc, đoạn kế tiếp của cùng ID ở camera Y ≠ X bắt đầu sau đó, khoảng trống
= (frame_dau − frame_cuoi)/fps ≤ 10 giây (`MAX_GAP_S`). Lượt `chong` (chỉ với `--ca-chong`): hai camera cùng thấy ID đó cùng lúc.
`track_tu`, `track_den` là track gốc (tracks.csv) ở frame cuối / đầu của hai đoạn.

**Chọn mẫu.** `--toi-da N` lấy N lượt rải đều theo thời gian, chỉ số round(k·(n−1)/(N−1)), không ngẫu nhiên, nên cùng
kết quả thì ra cùng mẫu.

**Chấm.** % đúng = dung / (dung + sai); `khong_ro` và dòng chưa điền không tính (công cụ in số dòng chưa đánh giá).
Mục tiêu đợt 3: ≥ 15 lượt `noi_tiep` được xem, đạt khi ≥ 70% lượt đã đánh giá là đúng.

**Hạn chế.** Người xem có thể thiên vị; ID chung giữ đúng nhưng người bị che cũng khiến khó xác nhận; chỉ lượt nào
hệ thống đã gán mới được liệt kê, nên lượt BỎ SÓT (người sang camera B mà không giữ ID) không hiện ở đây.

**`tools/khoanh_dap_an.py`** nay đọc bằng `src/chung/doc_frame.FrameReader`: chỉ đọc tuần tự (lùi thì mở lại từ đầu), không
dùng tua của bộ giải mã nên không lệch frame, không nạp cả video vào RAM. ID gõ nhiều chữ số rồi Enter.
