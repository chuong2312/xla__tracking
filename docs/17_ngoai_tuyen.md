# 17. Gán ID chung ngoại tuyến: chạy hết video rồi mới gộp đoạn track thành người

> Code: `src/danh_tinh/gop_kruskal.py`, `src/danh_tinh/union_find.py`, `src/danh_tinh/do_thi_tracklet.py`, `src/danh_tinh/doan_track.py`, `src/he_thong/ngoai_tuyen.py`; phần dùng chung `src/danh_tinh/chi_phi.py` (cả `pair_cost`, `relaxed_pair_cost` cho chi phí nới lỏng và `usable_variants` chọn biến thể chạy được), `rang_buoc.py`, `cung_luc.py`, `quan_sat.py`. Ghi kết quả: `src/he_thong/ghi_danh_tinh.py`.
> Tham số: sections `system`, `identity`, `identity_offline` (cộng `reid` và `features` cho biến thể chỉ ngoại hình) của `config.yaml`.
> Quyết định: QĐ-37, QĐ-38, QĐ-39.
> Đã đối chiếu với code đã gộp vào `danh-tinh` (2026-11-29). Chạy bằng `python chay.py --che-do ngoai_tuyen` (hoặc `ca_hai`), QĐ-44.
> Gặp từ khó thì tra [tu_dien_thuat_ngu.md](tu_dien_thuat_ngu.md). Chế độ kia: [18_truc_tuyen.md](18_truc_tuyen.md). Bản đồ sàn: [16_ban_do_san.md](16_ban_do_san.md).

## Bài toán

Sau khi bám người, một người thật thường bị cắt thành nhiều **tracklet** (đoạn track): bị che, đi ra rồi vào lại, đi sang vùng camera khác. Mỗi tracklet có tên riêng. Cần chia mọi tracklet của mọi camera thành các nhóm, mỗi nhóm là **một người thật**, rồi đánh số nhóm 1, 2, … (đó là **ID chung**, `global_id`).

Cách cũ (`ghep_mot_mot.py`) ghép một-một hai danh sách track, nên một người bị cắt thành nhiều mảnh thì phần lớn mảnh nhận −1 (QĐ-38). Chế độ ngoại tuyến được **nhìn cả trước lẫn sau**, nên so được hai đoạn cách nhau lâu, và gộp được nhiều đoạn thành một người.

## Cách làm

**Bước 1. Đồ thị.** Mỗi tracklet là một **đỉnh**. Hàm `build_edges` xét mọi cặp tracklet **một lần** và cho ra ba thứ:
- **cạnh**: "có thể là cùng một người", kèm chi phí (nhỏ = càng có thể);
- **cạnh nới lỏng**: cùng cặp nhưng bỏ các cổng mềm, chỉ tính khi bật giới hạn số người;
- **cặp cấm** (cannot-link): hai tracklet **không thể** là cùng một người, dù chi phí thấp đến đâu.

**Hai loại cạnh** (biến thể "ngoại hình + sàn", `ngoai_hinh_san`):
1. **Cùng lúc**: hai tracklet ở hai camera **khác nhau**, cùng có chân tin được ở ít nhất `covis_min_frames` frame. d = trung vị khoảng cách chân (mét) ở các frame đó. Có cạnh khi d ≤ `covis_match_m`.
2. **Nối tiếp**: tracklet sau bắt đầu sau khi tracklet trước kết thúc (chồng tối đa `max_overlap_frames` frame), cùng camera hay khác camera. d = khoảng cách từ chân tin được **cuối** của đoạn trước tới chân tin được **đầu** của đoạn sau, Δt = số frame giữa hai lần thấy đó.

Cặp nào có cả hai loại thì lấy cạnh rẻ hơn.

**Cạnh cùng lúc được gộp trước (QĐ-47).** Chi phí cạnh cùng lúc = `covis_cost_scale · d / covis_match_m` với `covis_cost_scale` = 0,01. Vì sao: hai camera cùng thấy chân ở cùng một chỗ trong cùng một khoảnh khắc là bằng chứng mạnh nhất (không phải đoán đường đi). Nếu để chung thang chi phí, cạnh nối tiếp rẻ nhưng yếu (Δt lớn thì R lớn nên ai cũng "gần" ai) được gộp trước và tạo nhóm lẫn nhiều người (đo trên EPFL: nhóm 19–23 tracklet cho cảnh 4 người); sau đó cặp cấm cùng camera chặn đúng những cạnh cùng lúc đáng lẽ ghép được. Đưa cạnh cùng lúc lên trước: số "cặp hình học" bắt được tăng từ 11/40 lên 33/40 (c0_c1) và từ 6/37 lên khoảng 31/37 (c2_c3) với cặp lệch không tăng.

**Biến thể "chỉ ngoại hình"** (`ngoai_hinh`, báo cáo riêng): bỏ hẳn sàn. Chi phí = 1 − điểm ngoại hình, có cổng màu. Vì ngoại hình không phụ thuộc thời gian, hai tracklet khác camera được nối cả khi chồng thời gian; cùng camera vẫn phải nối tiếp.

**Cặp cấm:**
- cùng camera mà có mặt chung quá `max_overlap_frames` frame (một camera không thấy một người ở hai chỗ trong cùng một ảnh; cho chồng vài frame vì track cũ còn trôi theo Kalman trong lúc track mới đã bắt đầu);
- (biến thể sàn) hai camera cùng thấy ≥ `covis_min_frames` frame mà d > `covis_conflict_m`: chắc chắn hai người khác nhau;
- hai camera **không chung khung nhìn** (file `bo_tri_camera.json`, [data/README.md](../data/README.md)) mà có mặt chung quá `max_overlap_frames` frame: một người không thể ở hai vùng rời nhau cùng lúc (mọi biến thể; không có file thì bỏ luật này).

**Bước 2. Kruskal có cặp cấm** (`group_tracklets`).
1. Sắp mọi cạnh theo (chi phí, khoá tracklet) để mọi lần chạy ra cùng thứ tự.
2. Mỗi tracklet là một nhóm riêng, quản lý bằng **union-find** (`ConstrainedForest`): mỗi nhóm là một cây, gốc đại diện cho nhóm; `find` đi theo cha tới gốc và nén đường đi; gộp hai nhóm thì nối gốc này vào gốc kia. Thêm so với union-find thường: mỗi nhóm giữ tập thành viên, tập frame có mặt, và tập tracklet bị cấm ghép với bất kỳ thành viên nào.
3. Duyệt cạnh từ rẻ đến đắt, dừng khi chi phí > `identity.max_cost`. Với cạnh (i, j): nếu đã cùng nhóm thì bỏ; nếu một thành viên nhóm i bị cấm với một thành viên nhóm j thì bỏ; ngược lại gộp.
4. **Giới hạn số người** (`system.max_people` > 0): nếu số nhóm "là người" (có ít nhất `min_person_frames` frame) vẫn nhiều hơn, duyệt tiếp các cạnh nới lỏng và chỉ gộp hai nhóm đều "là người", mỗi lần bớt đúng một người. Cặp cấm vẫn được giữ. Hết cạnh mà vẫn thừa thì chỉ giữ `max_people` nhóm có nhiều frame nhất, các nhóm còn lại nhận −1.
5. Nhóm có ít hơn `identity_offline.min_person_frames` frame (đếm frame khác nhau) nhận −1 (thường là track ma). Các nhóm còn lại đánh số 1, 2, … theo frame xuất hiện đầu tiên.

Vì sao duyệt **một lượt** là đủ: gộp hai nhóm chỉ làm nhóm lớn thêm, nên cặp đã cấm thì mãi cấm, cặp đã cùng nhóm thì mãi cùng nhóm.

**Bước 3. Ghi kết quả.** Hai tracklet cùng nhóm, cùng camera, chồng vài frame: ở các frame chồng đó, ID chung thuộc tracklet **bắt đầu sau** (thường là track đang thấy người thật), tracklet trước ghi −1, để một ảnh không bao giờ có hai hộp cùng ID. Ra `ngoai_tuyen/danh_tinh_<biến thể>.csv`, `global_ids_<biến thể>.csv`, `cam_x/tracks_<biến thể>.csv`. `tracks_linked.csv` (nối pixel kiểu cũ, QĐ-23, [13](13_noi_tracklet.md)) vẫn được ghi như trước để so với mốc.

## Công thức

Bán kính với tới (người đi bộ không nhanh hơn `v_max`, nên sau Δt frame không thấy chỉ ở trong vòng tròn này):

```
R(Δt) = min( r₀ + v_max · Δt / fps ,  R_max )          (mét)
```

Chi phí **nối tiếp** (biến thể sàn), với s = độ giống màu (0–1):

```
chi phí = ( w_f · d / R(Δt)  +  w_c · (1 − s) ) / ( w_f + w_c )
cấm nếu d > R(Δt)  hoặc  (cả hai bên có màu mà s < min_color_similarity)
```

Một bên không có chân tin được thì chỉ còn thành phần màu (chia cho w_c).

Chi phí **cùng lúc**: `d / covis_match_m` (trong [0, 1]).

Chi phí biến thể **chỉ ngoại hình**:

```
điểm ngoại hình = ( w_kp · điểm keypoint + w_màu · s ) / ( w_kp + w_màu )          (w lấy từ reid.weight_feature, reid.weight_color)
chi phí = 1 − điểm ngoại hình          (chỉ có cạnh khi s ≥ min_color_similarity)
```

Tracklet quá ngắn không giữ keypoint (`reid.min_track_frames`) thì điểm keypoint = 0, để mọi cạnh của biến thể này dùng chung một thang.

Chi phí **nới lỏng** (chỉ khi ép giới hạn số người): cùng công thức nhưng d/R có thể lớn hơn 1 và không cấm theo d > R hay màu.

Độ phức tạp: xét mọi cặp tracklet là O(n²); sắp cạnh O(E log E); union-find gần như hằng số mỗi thao tác (n = số tracklet, E = số cạnh).

## Tham số

| Tham số | Giá trị | Nghĩa |
|---|---|---|
| `system.max_people` | −1 | Số người tối đa trong cảnh; −1 = không giới hạn |
| `identity.max_speed_mps` | 2,0 | `v_max`, tốc độ đi nhanh nhất (m/giây) |
| `identity.base_radius_m` | 0,5 | `r₀`, sai số đo vị trí chân (m) |
| `identity.max_radius_m` | 5,0 | `R_max` (m) |
| `identity.weight_floor`, `weight_color` | 0,7; 0,3 | `w_f`, `w_c` |
| `identity.min_color_similarity` | 0,3 | Màu giống dưới mức này thì cấm ghép |
| `identity.max_cost` | 1,0 | Chi phí gộp lớn nhất để được gộp (biến thể sàn) |
| `identity.appearance_max_cost` | (xem config) | Như `max_cost` nhưng riêng biến thể chỉ ngoại hình (chi phí 1 − độ giống) |
| `identity.covis_cost_scale` | 0,01 | Hệ số nhân chi phí cạnh cùng lúc; nhỏ hơn 1 = gộp cạnh cùng lúc trước cạnh nối tiếp |
| `identity.gray_world_per_frame` | false | true = cân màu gray-world theo từng frame lấy mẫu (chỉ màu của bước ID chung) |
| `identity.covis_min_frames` | 5 | Hai camera phải cùng thấy ít nhất bấy nhiêu frame mới kết luận được |
| `identity.covis_match_m` | 0,75 | Cùng thấy mà d ≤ mức này thì có thể cùng người |
| `identity.covis_conflict_m` | 1,5 | Cùng thấy mà d > mức này thì chắc chắn khác người |
| `identity.max_overlap_frames` | 3 | Hai đoạn chồng thời gian tối đa bấy nhiêu frame mà vẫn có thể là một người |
| `identity_offline.min_person_frames` | 25 | Nhóm có ít frame hơn mức này thì nhận −1 |

Hướng dẫn chỉnh và tăng/giảm thì sao: [14](14_hieu_chinh_tham_so.md), mục "ID chung".

## Khi nào hỏng

- **Gộp sai ở đầu kéo theo cả chuỗi**: Kruskal không bao giờ tách nhóm đã gộp. Hai người mặc cùng màu đi qua cùng một chỗ, cách nhau lâu, có thể bị gộp.
- **Gap lớn làm R lớn nên d/R nhỏ**: cạnh nối hai đoạn cách nhau rất lâu có thể rẻ hơn cạnh nối hai đoạn liền nhau.
- **Thiếu chân tin được** thì cạnh nối tiếp chỉ còn màu, thường **rẻ hơn** cạnh có cả sàn, nên được xét trước.
- **Chân sai** (bóng, người bị che mà vẫn qua bộ lọc chiều cao) làm trung vị "cùng lúc" lệch, gây cấm nhầm hoặc nối nhầm.
- **Tracklet không có ảnh sạch** (luôn dính người khác hoặc chạm mép) thì không có màu: ở biến thể chỉ ngoại hình nó không có cạnh nào và đứng một mình.
- **Biến thể chỉ ngoại hình chỉ bị chặn bởi luật cùng camera**, nên dễ gộp nhiều người mặc giống nhau thành một.
- **`max_people` quá nhỏ**: ép gộp người thật khác nhau; quá lớn: ít tác dụng. Mặc định tắt.

## Có phải học máy không?

Không. Đây là bài toán chia đồ thị có ràng buộc, giải tham lam bằng Kruskal (tối ưu tổ hợp). Không có tâm cụm (khác k-means), không có tham số ước lượng từ dữ liệu, không có vòng lặp "học". Mọi ngưỡng do nhóm tự đặt và chỉnh bằng dò lưới tay ("hiệu chỉnh tham số").

## Câu thầy có thể hỏi

- *Vì sao dùng Kruskal?* Cần gộp nhiều đoạn thành một người, nên dùng "gộp từ cặp giống nhất trước" (giống Kruskal tìm rừng khung nhỏ nhất); thêm luật cấm để không gộp hai người chắc chắn khác nhau.
- *Khác k-means chỗ nào?* Không biết trước tâm, không tính khoảng cách tới tâm, không lặp tới hội tụ; thứ tự gộp theo chi phí cặp, số nhóm ra từ dữ liệu (không phải tham số k).
- *Tham lam có tối ưu không?* Không đảm bảo tối ưu toàn cục, vì không sửa lại nhóm đã gộp. Nhóm chấp nhận và báo giới hạn ở trên.
- *Nếu biết cảnh có đúng 4 người thì sao?* Đặt `system.max_people = 4` (bước 4), nhưng track ma có thể bị ép vào người thật.
- *Khác chế độ trực tuyến thế nào?* Xem [18](18_truc_tuyen.md): trực tuyến không nhìn trước nên tránh được "nhìn tương lai", nhưng không sửa được quyết định cũ.
- *Vì sao ngoại tuyến vẫn dùng chân tin được chứ không dùng cả hộp?* Xem [16](16_ban_do_san.md).
