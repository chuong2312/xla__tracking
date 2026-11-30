# 18. Gán ID chung trực tuyến: gán ngay từng frame, không nhìn trước

> Code: `src/danh_tinh/quan_ly.py` (`IdentityManager`), `src/danh_tinh/nguoi.py` (`Person`, `TrackMemory`), `src/danh_tinh/luat_tach.py` (`SplitRule`, bước 4 luật tách), `src/he_thong/truc_tuyen.py` (`OnlineIdentitySink`); phần dùng chung `src/danh_tinh/chi_phi.py`, `rang_buoc.py`, `quan_sat.py`.
> Tham số: sections `system`, `identity`, `identity_online` của `config.yaml`.
> Quyết định: QĐ-37, QĐ-38, QĐ-40.
> Đã đối chiếu với code đã gộp vào `danh-tinh` (2026-11-29). Chạy bằng `python chay.py --che-do truc_tuyen` (hoặc `ca_hai`), QĐ-44.
> Gặp từ khó thì tra [tu_dien_thuat_ngu.md](tu_dien_thuat_ngu.md). Chế độ kia: [17_ngoai_tuyen.md](17_ngoai_tuyen.md). Bản đồ sàn: [16_ban_do_san.md](16_ban_do_san.md).

## Bài toán

Mỗi người thật phải giữ **một ID chung** ở mọi camera và suốt video: khi bị che, khi đi ra rồi vào lại, khi đi từ camera này sang camera kia. Ở chế độ trực tuyến, các camera chạy **cùng nhịp** (lockstep) từng frame, và ở frame t chỉ được dùng dữ liệu của các frame ≤ t. Như một hệ thống chạy thật: quyết định ngay, không "xem tương lai" để sửa. (Riêng mô hình chiều cao người được ước lượng một lần ở các frame đầu lúc khởi động, QĐ-26.)

## Cách làm

Hai thứ được nhớ:
- **`Person`**: một người thật, mang một ID chung (`gid`). Giữ vị trí trên sàn (lọc Kalman), màu áo/quần cộng dồn, và `bound`: camera → track đang gắn. Mỗi camera tối đa **một** track, vì một camera không thể thấy một người ở hai chỗ.
- **`TrackMemory`**: những gì đã thấy về một track của một camera: frame đầu tiên, số frame đã thấy, vài điểm chân tin được gần nhất, màu cộng dồn, `gid` đang gắn (None = đang chờ), và những người nó tạm bị cấm gắn vào.

Mỗi frame t, `IdentityManager.step` chạy đúng **7 bước**:

1. **Nhả.** Track không còn trong danh sách đang sống (đã lost) thì nhả người nó đang gắn.
2. **Dự đoán.** Kalman của mỗi người còn được camera nào đó theo dõi dự đoán vị trí sàn ở frame t.
3. **Gắn chặt** (sticky). Track đã gắn ID thì **giữ ID đó, không xét lại**. Trung bình các điểm chân tin được của những track đang gắn cùng một người dùng để hiệu chỉnh Kalman của người đó; màu vừa lấy mẫu được cộng vào màu của người.
4. **Luật tách** (chỉ biến thể sàn). Hai track gắn cùng một người mà chân lệch nhau hơn `split_distance_m` **liên tục** `split_frames` frame thì là gắn nhầm. Frame nào một bên không có chân tin được thì không tính và không xoá đếm. Track được gắn **sau cùng** bị nhả và bị cấm gắn lại vào người này trong `split_frames` frame.
5. **Ghép.** Track đang chờ đã đủ bằng chứng được ghép với những người **chưa có track ở camera đó**, bằng Hungarian ([03](03_ghep_cap_hungarian.md)) trên chi phí bên dưới. Chỉ nhận cặp có chi phí ≤ `identity.max_cost` (biến thể ngoại hình: `identity.appearance_max_cost`). **Hai lượt (QĐ-47, `identity_online.covis_first`):** trước hết ghép với người **đang được camera khác theo dõi ngay lúc này** (bằng chứng cùng lúc, mạnh), rồi mới ghép phần còn lại với người đã mất dấu. Lý do: người đã mất dấu có bán kính với tới R(gap) lớn nên d/R nhỏ, dễ thắng người đang được theo dõi cách đó 0,3 m. Với người đang được theo dõi, bán kính tối thiểu là `identity.covis_match_m` (0,75 m) thay cho `base_radius_m` (0,5 m), vì hai camera đo chân cùng một người lệch nhau tới cỡ đó (sai số hiệu chỉnh hai camera). "Đủ bằng chứng": biến thể sàn cần ≥ `bind_after_frames` điểm chân tin được; biến thể ngoại hình cần đã thấy ≥ `bind_after_frames` frame và đã có màu.
6. **Chờ, rồi tạo người mới.** Track đủ bằng chứng đã chờ `max_wait_frames` frame kể từ lúc xuất hiện mà chưa ghép được ai thì thành **người mới**. Nếu đã có `max_people` người thì **ép** vào người có chi phí nới lỏng nhỏ nhất (người đó phải chưa có track ở camera này và không bị cấm); không có ai như vậy thì track giữ −1 và chờ tiếp.
7. **Ghi.** Mỗi track đang sống một dòng `(frame, cam, track_id, global_id, state, floor_x_m, floor_y_m)`; −1 = đang chờ.

Bước 5 và 6 chạy xong cho camera này rồi mới tới camera sau (theo tên). Nhờ vậy người vừa được tạo từ camera trước ở frame t thì camera sau ghép vào được ngay trong frame t, không sinh hai người cho một người đang đứng ở vùng hai camera cùng thấy.

**Kalman trên sàn** (`ConstantVelocityKalman.from_noise`, cùng họ với [04](04_kalman.md)): trạng thái `[x, y, vx, vy]` tính bằng mét và mét/frame.

```
dự đoán:   x ← x + vx,   y ← y + vy
hiệu chỉnh: z = trung bình các điểm chân tin được của mọi track đang gắn với người này ở frame t
```

Khi **không còn camera nào theo dõi** người đó, bộ lọc Kalman bị bỏ (không đoán thẳng theo vận tốc cũ nữa, vì người đi bộ hay dừng lại hoặc quay đầu). Lúc đó chỉ biết người ấy ở trong vòng tròn với tới quanh chỗ đo được cuối cùng. Có track gắn lại thì Kalman bắt đầu lại từ điểm đo mới.

**Màu** được lấy mẫu mỗi `color_every_frames` frame ở các hộp "sạch" (có chân tin được), sau khi cân màu gray-world bằng hệ số tính từ ảnh đầu tiên của camera (`OnlineIdentitySink`).

## Công thức

So track đang chờ với một người:

```
d   = ‖ trung vị(các điểm chân gần nhất của track) − vị trí người ‖          (mét)
gap = | frame đo chân cuối của track − frame đo chân cuối của người |       (frame)
R(gap) = min( r₀ + v_max · gap / fps ,  R_max )                              (mét)
```

Với s là độ giống màu (0–1):

```
biến thể sàn:       chi phí = ( w_f · d / R(gap) + w_c · (1 − s) ) / ( w_f + w_c )
                    cấm nếu d > R(gap)
biến thể ngoại hình: chi phí = 1 − s
cả hai biến thể:    cấm nếu hai bên đều có màu mà s < min_color_similarity
```

Bên nào chưa có màu thì bỏ thành phần màu. Lấy **trung vị** của vài điểm chân để một lần đo sai (dính bóng, lẫn chân người khác) không kéo lệch.

Chi phí **nới lỏng** (chỉ khi ép vì `max_people`): cùng công thức nhưng không cấm cặp nào (d/R có thể lớn hơn 1).

## Tham số

| Tham số | Giá trị | Nghĩa |
|---|---|---|
| `system.max_people` | −1 | Số người tối đa; −1 = không giới hạn |
| `identity.*` | xem [17](17_ngoai_tuyen.md) | `max_speed_mps`, `base_radius_m`, `max_radius_m`, `weight_floor`, `weight_color`, `min_color_similarity`, `max_cost` dùng chung |
| `identity_online.covis_first` | true | Ghép trước với người đang được camera khác theo dõi, rồi mới tới người mất dấu |
| `identity_online.bind_after_frames` | 10 | Track phải có bấy nhiêu lần thấy chân tin được mới được gắn (0,4 giây ở 25 fps) |
| `identity_online.max_wait_frames` | 50 | Chờ quá bấy nhiêu frame mà chưa ghép được thì tạo người mới (2 giây ở 25 fps) |
| `identity_online.color_every_frames` | 5 | Cứ bấy nhiêu frame lấy mẫu màu một lần |
| `identity_online.split_distance_m` | 1,0 | Hai camera cùng một người mà chân lệch quá mức này (m) ... |
| `identity_online.split_frames` | 10 | ... liên tục bấy nhiêu frame thì tách track gắn sau cùng |
| `identity_online.kalman_acceleration_std_m` | 0,02 | Độ lệch chuẩn gia tốc ngẫu nhiên (m/frame²) |
| `identity_online.kalman_measurement_noise_m` | 0,15 | Sai số đo vị trí chân (m) |
| `identity_online.kalman_initial_velocity_std_m` | 0,1 | Độ không chắc chắn ban đầu của vận tốc (m/frame) |

Hướng dẫn chỉnh: [14](14_hieu_chinh_tham_so.md), mục "ID chung".

## Vì sao các điều sau luôn đúng

- Trong một frame, hai track của một camera không bao giờ cùng `gid` (chỉ ghép với người chưa có track ở camera đó).
- Số người ≤ số track (người mới chỉ sinh từ một track chưa gắn, và gắn ngay vào người mới).
- Số người ≤ `max_people` khi bật.
- Không nhìn trước: `step()` chỉ nhận dữ liệu của frame t, và mọi thứ nhớ đều thuộc frame ≤ t.
- Chạy lại ra đúng kết quả cũ: camera, track, người đều duyệt theo thứ tự đã sắp; Hungarian và Kalman không có phần ngẫu nhiên.

Các điều này được kiểm bằng `tools/cham_khong_dap_an --che-do truc_tuyen` (bất biến của bảng `danh_tinh_<biến thể>.csv`).

## Khi nào hỏng

- **Hai người đứng rất gần nhau** (< `base_radius_m`): vị trí sàn không phân biệt được, chỉ còn màu. Mặc giống màu thì track mới có thể gắn nhầm. Luật tách chỉ sửa khi hai camera cùng thấy và chân lệch đủ lâu.
- **Track ma** (bóng, phản chiếu): biến thể sàn đòi đủ điểm chân tin được nên phần lớn track ma chờ mãi với −1. Biến thể ngoại hình không có bộ lọc này nên dễ sinh người ma. `max_people` là chốt chặn cuối nhưng có thể ép track ma vào người thật.
- **Người không camera nào thấy lâu**: R lớn tới `max_radius_m`, sàn gần như không giúp được, màu phải gánh; người mặc giống màu có thể bị tráo ID.
- **Track cũ còn "trôi" vài frame trong lúc track mới của chính người đó đã bắt đầu**: người vẫn đang gắn với track cũ, nên track mới phải chờ tới khi track cũ bị nhả.
- **Gắn nhầm ban đầu**: vì gắn chặt, chỉ luật tách mới sửa được, và chỉ khi có hai camera cùng thấy.
- **Track chưa gắn** mang mã `−(track_id + 1)` trong `tracks_<biến thể>.csv`, để bài chấm QĐ-34 đếm là một tên riêng, không bị "ăn gian" số tên.

## Có phải học máy không?

Không. Chỉ dùng Kalman (ước lượng), Hungarian (tối ưu tổ hợp) và các luật cố định. Không có bước nào học tham số từ dữ liệu, không gom cụm; mọi ngưỡng do nhóm đặt trong `config.yaml`.

## Câu thầy có thể hỏi

- *Khác ngoại tuyến thế nào?* Trực tuyến quyết ngay từng frame, dùng được ngoài đời thật nhưng không sửa được quyết định cũ; ngoại tuyến nhìn cả video nên gộp được các đoạn cách xa, nhưng phải chạy hết video.
- *Vì sao gắn chặt, không xét lại mỗi frame?* Xét lại sẽ làm ID nhảy qua lại khi hai người đi gần nhau; gắn chặt giữ ổn định, và luật tách là chỗ duy nhất sửa nhầm.
- *Vì sao Hungarian mà không tham lam?* Cùng lý do ở [03](03_ghep_cap_hungarian.md): ghép tham lam có thể khoá một cặp tệ làm cặp sau phải trả giá đắt.
- *Luật tách để làm gì?* Hai camera cùng thấy chỗ chân hai track gắn cùng người cách nhau > 1 m trong 10 frame liên tục thì không thể cùng người.
- *Kalman ở đây có phải học máy không?* Không, là bộ lọc ước lượng với nhiễu do nhóm đặt.
- *Vì sao bỏ Kalman khi không camera nào thấy?* Đoán thẳng theo vận tốc cũ vài giây sẽ sai; dùng vòng tròn với tới an toàn hơn.

## Bố trí camera (QĐ-47)

Nếu cảnh có `bo_tri_camera.json` ([data/README.md](../data/README.md)) thì một người đang được gắn với track ở camera X **không rảnh** cho camera Y khi X và Y không chung khung nhìn: chi phí ghép bị cấm (kể cả khi bị ép vì `max_people`). Một người thật không thể ở hai vùng rời nhau cùng lúc. Không có file thì như cũ.
