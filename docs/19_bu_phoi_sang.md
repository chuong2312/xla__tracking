# 19. Bù phơi sáng / cân bằng trắng trước mô hình nền (QĐ-41)

Code: `src/tim_nguoi/bu_phoi_sang.py` (`ExposureCompensator` và các hàm thuần), dùng trong cả hai mô hình nền của
`src/tim_nguoi/mo_hinh_nen.py`. Cấu hình: khối `detection.exposure`. Test: `tests/test_bu_phoi_sang.py`.
Minh họa: `python -m tools.minh_hoa_bu_phoi_sang` (ảnh vào `outputs/explain/bu_phoi_sang/`).

## Vấn đề
Camera thật tự chỉnh độ sáng (phơi sáng tự động, AE) và tông màu (cân bằng trắng tự động, AWB) của CẢ khung hình theo
những gì nó đang thấy: một người mặc đồ tối đi sát, cửa mở cho nắng vào... Cảnh không đổi nhưng mọi pixel đổi theo.
Mô hình nền (MOG2) so từng pixel với nền đã nhớ, nên gần như cả ảnh bị coi là "chuyển động" và bộ bám sinh hàng trăm
ID giả ("bão ID", docs/22). Đã đo trên video thật (MOG2, % ảnh là foreground, trung bình theo giây):
- `hanh_lang_tu_quay/cam_a` (điện thoại) giây 26–37 đổi cân bằng trắng: kênh xanh dương ×0,93–0,95, đỏ ×1,04–1,06,
  xanh lá gần như giữ nguyên. Foreground 77–78% ở giây 27–28.
- `hanh_lang_tu_quay/cam_b` giây 44–45 tự tăng phơi sáng tới ×1,29: foreground 76%, từng frame tới 98%.
- Camera EPFL cũng tự chỉnh sáng: |ĝ − 1| tới 0,07 / 0,085 / 0,20 / 0,13 (camera 0…3); `epfl_lab4p_c2_c3/cam_a` có một
  cơn bão ở giây 32 (51–61% foreground).
MOG2 tự "quên" nền cũ rất chậm (learningRate 0,001): thành phần Gaussian cũ chỉ rớt khỏi nhóm "nền" khi trọng số
(1 − 0,001)^n < 0,9 (= backgroundRatio), tức sau khoảng 105 frame. Vì thế mỗi cơn bão kéo dài khoảng 3,5 giây.
Trước QĐ-41 chỉ mô hình trung vị có bù, và chỉ một hệ số XÁM chung (tắt mặc định), lại dùng frame chưa bù cho khử bóng
và cập nhật nền; MOG2 (mặc định) không bù gì.

## Thuật toán
Mỗi frame, TRƯỚC khi đưa vào mô hình nền:
1. **Tập mẫu S** trên lưới bước `sample_step_px` (cho nhanh: ~1600 mẫu ở 360×288, ~3600 ở 640×360). Một điểm p vào S nếu
   - nền không quá tối: min_c B_c(p) ≥ `dark_min` (pixel tối có tỉ số nhiễu vì lượng tử hóa: 1 mức xám trên 10 là 10%);
   - không cháy sáng: max_c B_c(p) ≤ `bright_max` và max_c I_c(p) ≤ `bright_max` (pixel đã chạm 255 không tăng theo hệ số);
   - nằm NGOÀI vùng loại trừ E = (mask thô của mô hình nền ở frame trước, kể cả pixel bóng 127) ∪ (box người đang bám
     do `update_background` đưa vào), nới thêm `exclude_dilate_px` mỗi phía.
   S ít hơn `min_valid_share` của lưới (lúc bão, E phủ gần hết ảnh) thì lấy lại S không có E: trung vị vẫn đúng khi vật
   chuyển động chiếm dưới 50% số mẫu. Vẫn ít (ảnh gần như toàn tối hoặc cháy) thì giữ hệ số cũ.
2. **Hệ số từng kênh** c ∈ {B, G, R}, với B là ảnh nền của chính mô hình (`getBackgroundImage()` của MOG2; ảnh nền
   trung vị với `median_running`):

       g_c = trung vị_{p∈S}  I_c(p) / B_c(p)

   Trung vị chứ không trung bình: người còn sót trong S chỉ là số ít, không kéo lệch được trung vị.
3. **Làm mượt và kẹp:**   ĝ_c ← (1 − α)·ĝ_c + α·clip(g_c, `gain_min`, `gain_max`),  α = `smoothing`.
4. **Khi nào để NGUYÊN frame** (không làm tròn lại ảnh):
   - vùng chết: max_c |ĝ_c − 1| < `dead_band` (thay đổi quá nhỏ, mô hình nền tự chịu được);
   - cả ảnh tối đi ĐỀU (`skip_uniform_darkening`): max_c ĝ_c < 1 và max_c ĝ_c − min_c ĝ_c < `dead_band`. Bước khử bóng
     của MOG2 (và `shadow_mask` của mô hình trung vị) đã coi "tối đi mà giữ màu" là bóng, không phải chuyển động. Đo được:
     MOG2 chịu được tối đi 2–4% gần như không báo nhầm (cam_b giây 3–11: 1% foreground), còn sáng lên chỉ 3–4% đã thành
     bão (cam_b frame 1320: 23%). Bù trường hợp tối đi đều lại làm TỆ hơn: MEVA cam_c giây 131 (tối 4%) foreground
     3,3% → 6,6% và 25 ID mới trong một giây.
   Ngược lại, áp bảng tra 256 mức cho từng kênh (`cv2.LUT`), theo `mode`:
   - `gain` (mặc định):  I′_c = clip(round(I_c / ĝ_c), 0, 255). Đúng khi camera NHÂN mỗi kênh một hệ số (cân bằng trắng).
   - `lut` (tùy chọn, không phải mặc định): I′_c = f_c⁻¹(I_c), với f_c là **đường cong tông** "nền → frame" đo trên S: chia mẫu theo độ sáng
     nền B_c thành các khoảng rộng `lut_bin_px` mức xám; khoảng nào có ít nhất `lut_min_count` mẫu cho một điểm
     (x_k = trung vị B_c, y_k = trung vị I_c); ép y không giảm (y_k ← max(y_0..y_k)); nối các điểm bằng đoạn thẳng,
     ngoài khoảng có dữ liệu thì f(x) = x·y_mút / x_mút; lấy nghịch đảo bằng nội suy. Ít hơn 2 điểm thì quay về `gain`.
     Cần vì khi phơi sáng tăng mạnh, điện thoại nén vùng sáng: ở cam_b frame 1350 tỉ số I/B là 1,6–1,8 với nền tối,
     1,33 ở mức 120–150, 1,16 ở 180–210 và 1,00 ở vùng sáng; một hệ số mỗi kênh chỉ bù đúng phần giữa.
5. Trong `mog2_warmup_frames` frame đầu MOG2 đang học nhanh cảnh trống (QĐ-33) nên KHÔNG bù (ĝ = 1). Mô hình trung vị
   chỉ bù sau khi đã có ảnh nền; mọi bước sau dùng frame ĐÃ bù: phép trừ, khử bóng (`shadow_mask`) và cập nhật nền
   (`accumulateWeighted`), cho nhất quán.

**Vì sao không "đánh nhau" với MOG2:** ĝ đo so với CHÍNH ảnh nền mô hình đang nhớ và theo kịp ngay trong 1 frame, còn
MOG2 cần khoảng 105 frame mới đổi nền. Frame đưa vào MOG2 luôn đã được đưa về độ sáng của nền nó đang nhớ, nên MOG2
không phải học lại; khi camera chỉnh về như cũ, ĝ quay về 1.

## Tham số (`config.yaml`, khối `detection.exposure`)
| Khóa | Giá trị | Ý nghĩa | Đơn vị |
|---|---|---|---|
| `enabled` | true | bật bù cho cả `mog2` lẫn `median_running` | |
| `mode` | gain | `gain`: chia mỗi kênh một hệ số; `lut`: theo đường cong tông từng kênh | |
| `lut_bin_px` | 16 | bề rộng mỗi khoảng độ sáng nền khi dựng đường cong | mức xám 0–255 |
| `lut_min_count` | 30 | khoảng có ít mẫu hơn thì không cho điểm | mẫu |
| `sample_step_px` | 8 | bước lưới lấy mẫu | pixel ảnh xử lý |
| `dark_min` | 30 | bỏ mẫu có nền tối hơn (kênh tối nhất) | mức xám 0–255 |
| `bright_max` | 250 | bỏ mẫu có nền hoặc frame sáng hơn (kênh sáng nhất) | mức xám 0–255 |
| `exclude_dilate_px` | 16 | nới vùng loại trừ mỗi phía | pixel ảnh xử lý |
| `min_valid_share` | 0,2 | tỉ lệ lưới tối thiểu của tập mẫu | 0–1 |
| `gain_min`, `gain_max` | 0,5; 2,0 | kẹp hệ số mỗi kênh | lần |
| `smoothing` | 1,0 | α làm mượt; 1 = dùng ngay hệ số vừa đo | 0–1 |
| `dead_band` | 0,02 | dưới mức này để nguyên frame; cũng là độ lệch màu tối đa của "tối đi đều" | lần |
| `skip_uniform_darkening` | true | cả ảnh tối đi đều thì để nguyên frame (khử bóng tự lo) | |

Vì sao `smoothing` = 1: hệ số đo được mỗi frame chỉ dao động khoảng 1e-4 (trung vị của hàng nghìn mẫu), nên không cần
làm mượt để khử nhiễu; ngược lại, lúc camera đổi nhanh 3–4% mỗi frame (cam_b giây 44) làm mượt gây trễ. Độ nhạy đo bằng
MOG2 thật (% ảnh là foreground ở cam_b giây 44): chế độ `gain` α = 0,5 / 0,7 / 1,0 cho 9,5 / 7,9 / 5,9%; chế độ `lut`
cho 4,1% với cả ba giá trị (cam_a giây 26–31 cũng không đổi quá 0,1 điểm).

`valid_mask` của ổn định hình (QĐ-30) KHÔNG được đưa vào tập mẫu: ở cả 4 cảnh hiện có ổn định hình không kích hoạt
(camera đứng yên, lệch < `min_shift_px`). Nếu sau này có video bị trôi, vùng mép sau khi biến đổi được lặp từ mép ảnh
(`BORDER_REPLICATE`), chỉ chiếm vài phần trăm mẫu nên trung vị gần như không đổi.

## Số đo
Mốc: code trước QĐ-41 (hanh_lang: `outputs/luu_tru/bu_sang/00_moc_hanh_lang`; cảnh khác: `outputs/moc_truoc_khi_sua`). Mặc định `gain` + `skip_uniform_darkening`.

| Cảnh / camera | foreground đỉnh theo giây (mốc → bù) | ID mới đỉnh/giây | so_id | phu_nguoi | track_ma | nhay |
|---|---|---|---|---|---|---|
| hanh_lang cam_a | 79% → 8,0% | 24 → 8 | 132* → 14 | 0,573* → 0,873 | 0,167* → 0,024 | 3* → 0 |
| hanh_lang cam_b | 78% → 6,6% | 26 → 14 | 35 → 22 | 0,750 → 0,783 | 0,077 → 0,046 | 1 → 0 |
| meva cam_a | 50% → 12,5% | 23 → 5 | 26 → 20 | 0,528 → 0,550 | 0,048 → 0,041 | 0 → 0 |
| meva cam_b | 35% → 33% (p99 24,6% → 29,9%) | 47 → 38 | 91 → 58 | 0,503 → 0,537 | 0,120 → 0,111 | 0 → 0 |
| meva cam_c | 3,3% → 3,3% | 6 → 6 | 7 → 7 | 0,629 → 0,629 | 0,037 → 0,037 | 0 → 0 |
| epfl c0_c1 cam_a / cam_b | | | 36 → 33 / 16 → 20 | 0,911 → 0,913 / 0,928 → 0,931 | 0,034 → 0,033 / 0,020 → 0,022 | 4 → 2 / 5 → 5 |
| epfl c2_c3 cam_a / cam_b | | | 55 → 52 / 81 → 77 | 0,886 → 0,876 / 0,874 → 0,880 | 0,051 → 0,046 / 0,065 → 0,061 | 3 → 4 / 3 → 1 |

(*) mốc hanh_lang của bảng này chạy ở độ phân giải xử lý đã thu nhỏ; số ở `outputs/moc_truoc_khi_sua` (860 ID thô) là trước khi thu nhỏ.
Lúc yên (giây có foreground mốc ≤ 10%): foreground trung bình lệch < 0,1 điểm % ở mọi camera; tỉ lệ detection mốc còn
khớp (IoU ≥ 0,5) 0,90 / 0,89 (hanh_lang), 0,87 / 0,56 / 1,00 (meva): phần không khớp là các detection giả của mốc (bão,
vệt nắng) nên biến mất cùng ID thô giảm.
Ghép hai camera theo sàn (QĐ-35, `ngoai_hinh_san`; khop / lech / bat_duoc): c0_c1 3/2/3 → 3/0/2; c2_c3 6/2/4 → 2/1/1
(số cặp nhỏ, ghép đổi theo ID mới nên dao động mạnh).

So sánh `lut` (đã chạy đủ, `outputs/luu_tru/bu_sang/07_lut_cuoi`): meva so_id 18 / 26 / 7, track_ma 0,043 / 0,046 / 0,037, p99
cam_b 21,3%, ID mới đỉnh 10 — tốt hơn `gain` rõ rệt ở meva cam_b; nhưng EPFL c2_c3 xấu đi (cam_a so_id 55 → 71, phu_nguoi
0,886 → 0,847, track_ma 0,051 → 0,093) nên không làm mặc định. Giới hạn dùng lut khi thay đổi lớn (`max|ĝ − 1| ≥ 0,08`) không
cứu được (so_id 80 / 83), nên đã bỏ.

## Khi nào hỏng
- **Ánh sáng đổi CỤC BỘ** (nắng qua cửa chiếu một vệt lên tường, sàn): một hệ số cho cả ảnh không bù được; đó là việc
  của bước chặn sinh track khi khung "bão" (QĐ-43) hoặc vùng bỏ qua do nhóm tự vẽ.
- **Đường cong tông không phải phép nhân:** khi phơi sáng tăng mạnh (cam_b frame 1342–1352, ×1,29), vùng tối tăng
  ×1,6–1,8 nhưng vùng sáng chỉ ×1,0–1,1 (điện thoại nén vùng sáng). Một hệ số mỗi kênh chỉ bù đúng phần giữa.
- **Người chiếm quá nửa số mẫu** (đứng sát camera): trung vị bị kéo; vùng loại trừ E giảm rủi ro này.
- **Đổi đèn thật và vĩnh viễn** vượt `gain_min`/`gain_max`: hệ số bị kẹp, phần còn lại MOG2 phải tự học (~105 frame).
- EPFL không còn giống từng byte với mốc: camera EPFL tự chỉnh sáng thật, nên frame bị bù (xem QĐ-41).

## Câu thầy có thể hỏi
- **"Đây có phải học máy không?"** Không. Chỉ là tỉ số độ sáng frame / nền và trung vị của các tỉ số đó; không có
  trọng số nào học từ dữ liệu, không có mô hình phân loại.
- **"Sao không để MOG2 tự học nhanh hơn?"** Học nhanh thì người đứng yên bị nuốt vào nền (QĐ-28). Bù sáng sửa đúng
  nguyên nhân (cả ảnh đổi theo một hệ số) mà không đổi tốc độ học.
- **"Lỡ hệ số đo sai vì có người?"** Trung vị bỏ qua thiểu số; vùng có người (mask frame trước + box đang bám) bị loại
  khỏi tập mẫu.
- **"Vì sao từng kênh mà không một hệ số xám?"** Cân bằng trắng đổi các kênh NGƯỢC chiều nhau (xanh dương giảm, đỏ
  tăng), một hệ số xám chung không bù được.

---

# Mục mới: ánh sáng cục bộ (QĐ-46)

Code: `src/tim_nguoi/doi_sang_cuc_bo.py` (`classify`, `LocalLightFilter`), gắn vào cả hai mô hình nền của `mo_hinh_nen.py`
ngay sau khi có mask thô. Cấu hình: `detection.local_light.*`. Test: `tests/test_doi_sang_cuc_bo.py` (frame thật MEVA cam_b).
Minh họa: `python -m tools.minh_hoa_doi_sang_cuc_bo --frame 645` (ảnh vào `outputs/explain/doi_sang_cuc_bo/`).
**Mặc định BẬT** (`enabled: true`, người dùng chọn 2026-11-30): xem mục "Giới hạn" bên dưới.

## Vấn đề
MEVA cam_b (G419) nhìn ra cánh cửa ngoài. Mỗi lần cửa mở, nắng rọi thành vệt trên sàn và hắt lên bức tường trái:
những vùng đó sáng lên cục bộ (0–50%) nhưng vẫn giữ nguyên vân và màu, phần còn lại của ảnh thì tối đi đều (camera tự
chỉnh). Một hệ số toàn ảnh (QĐ-41) không bù được cục bộ; khử bóng của MOG2 chỉ xử lý pixel TỐI hơn nền. Kết quả đo
(HEAD): 10 giây "bão", fg p99 theo giây 0,299, 183/431 ID thô sinh trong bão. Phân rã fg ở frame bão (645): phần lớn là
mảng TƯỜNG TRÁI PHẲNG (độ lệch chuẩn nền σ_B < 3) sáng lên chỉ 0–10%; MOG2 có phương sai rất nhỏ ở mặt phẳng nên chênh 5%
đã thành foreground.

## Thuật toán (chỉ xét pixel đang là foreground)
Cửa sổ w×w (7), tính bằng `cv2.blur` (O(N)) trên ảnh xám I (frame đã bù) và B (nền của MOG2):
- μ_I, μ_B, σ_I, σ_B; σ_IB = E[I·B] − μ_I·μ_B; NCC = σ_IB / (σ_I·σ_B) (tương quan chéo chuẩn hóa, −1…1);
- r = μ_I / μ_B (tỉ số sáng); lệch sắc độ = max_c |I_c/ΣI − B_c/ΣB| (trên ảnh làm mượt cửa sổ).
Pixel được trả về nền (là "đổi sáng", không phải vật) khi KHÔNG cháy sáng (max(I,B) < `bright_max`), r ∈ [1 + `brighten_min`,
`brighten_max`], sắc độ lệch ≤ `chroma_tol`, và một trong hai:
- có vân (σ_B ≥ `texture_min`): NCC ≥ `ncc_min` (cùng vân, chỉ nhân độ sáng); hoặc
- mặt phẳng không vân (σ_B < `texture_min`, `flat_rule`): NCC vô nghĩa nên dùng luật "r mượt": σ_r/μ_r trong cửa sổ <
  `smooth_max` (ranh giới người/nền tạo bước nhảy r; vùng sáng lan tỏa thì r đổi chậm).
Đây là phép đo cổ điển (nhân độ sáng giữ nguyên vân), không có trọng số học từ dữ liệu.

## Tham số (`detection.local_light`)
| Khóa | Giá trị | Ý nghĩa | Đơn vị |
|---|---|---|---|
| `enabled` | false | bật bộ lọc | |
| `window` | 7 | cạnh cửa sổ thống kê cục bộ | pixel ảnh xử lý |
| `ncc_min` | 0,85 | NCC tối thiểu để coi là "cùng vân" | −1…1 |
| `brighten_min` | 0,02 | r phải ≥ 1 + giá trị này | lần |
| `brighten_max` | 2,5 | r tối đa | lần |
| `bright_max` | 250 | pixel nền/frame ≥ mức này là cháy sáng, giữ foreground | mức xám 0–255 |
| `chroma_tol` | 0,05 | lệch sắc độ tối đa | 0–1 |
| `texture_min` | 3,0 | σ_B nhỏ hơn mức này là mặt phẳng | mức xám |
| `flat_rule` | true | mặt phẳng dùng luật r mượt | |
| `smooth_max` | 0,10 | σ_r/μ_r tối đa của luật r mượt | |
Khóa liên quan: `detection.exposure.uniform_darkening_spread` (0,02: độ tản kênh tối đa để coi ảnh "tối đi đều"; 1,0 = bỏ qua
mọi trường hợp cả 3 kênh ĝ < 1) và `detection.mog2_var_min` (4,0 = mặc định OpenCV: sàn phương sai mỗi pixel của MOG2).

## Số đo (cùng code, bật / tắt `local_light`; ngoài ra là HEAD)
| Cảnh / camera | Chỉ số | Tắt (HEAD) | Bật |
|---|---|---|---|
| MEVA cam_b | fg p99 theo giây; giây bão | 0,299; 10 | 0,146; 0 |
| MEVA cam_b | ID mới đỉnh/giây (xác nhận); ID thô | 34 (8); 431 | 15 (5); 144 |
| MEVA cam_b (QĐ-34) | so_id; phu_nguoi; track_ma; nhay | 58; 0,537; 0,111; 0 | 33; 0,542; 0,055; 0 |
| MEVA cam_a | so_id; phu_nguoi; track_ma | 20; 0,536; 0,042 | 22; 0,595; 0,037 |
| MEVA cam_c | so_id; phu_nguoi; track_ma | 7; 0,629; 0,037 | 7; 0,623; 0,042 |
| hanh_lang cam_a / cam_b | fg p99; ID thô | 0,080; 51 / 0,066; 89 | 0,0785; 44 / 0,053; 38 |
| EPFL c0_c1 cam_a | so_id; phu; track_ma; nhay | 34; 0,916; 0,032; 2 | **37**; 0,916; 0,034; 1 |
| EPFL c0_c1 cam_b | so_id; phu; nhay | 19; 0,932; 5 | 19; 0,933; 5 |
| EPFL c2_c3 cam_a | so_id; phu; nhay | 52; 0,873; 6 | 50; 0,873; 6 |
| EPFL c2_c3 cam_b | so_id; phu; track_ma; nhay | 74; 0,885; 0,061; 1 | 76; 0,880; 0,061; 1 |
Chạy MEVA/hành lang ở thư mục `outputs/luu_tru/bu_sang/w2_20_cuc_bo/`; EPFL "tắt" là lượt cùng code `cay_c0c1a_off`, `cay_c2c3b_off`
(giống mốc HEAD). Chi phí: khoảng 47 ms mỗi frame 640×358 khi có nhiều foreground (một luồng); frame không có
foreground thì bỏ qua.

## Giới hạn
- Bật lên thì EPFL c0_c1 cam_a có `so_id` 34 → 37, vượt dung sai +2 của QĐ-34 (các chỉ số khác trong dung sai). Hai biến thể
  `brighten_min` 0,03 và `smooth_max` 0,05 vẫn cho 37. Người dùng chấp nhận vượt 1 ID ở một camera EPFL để đổi lấy MEVA cam_b tốt hơn hẳn nên
  mặc định BẬT (tắt bằng `enabled: false`).
- Khung cửa cháy sáng và người bước vào là thay đổi THẬT của cảnh, không bù được: nó vẫn là foreground (nên giữ đích "fg ≤ 10%
  trong cửa sổ bão" là không thực tế; p99 0,146 đạt đích ≤ 0,20).
- Với mô hình chiều cao tắt, ID sinh trong các cửa sổ bão cũ lại là 150 (mốc 99): tường trái hết, foreground tách thành nhiều
  mảnh nhỏ quanh cửa/sàn; cổng chiều cao (QĐ-43) xử lý phần này.
- Người áo sáng trước nền tối có r > 1,1 và sắc độ giữ gần nền thì có nguy cơ bị xóa: đã đo `phu_nguoi` MEVA không giảm.

## Phương án đã thử và loại
- **NCC thuần** (chỉ nhánh có vân): trả về nền chỉ ~1% pixel foreground bão, vì thứ cần lọc là mặt phẳng không vân.
- **Luật phẳng với `brighten_min` 0,10** (bản đầu): còn 88% foreground; hạ xuống 0,02 + `chroma_tol` 0,05 còn 42% (bốn frame bão).
- **`mog2_var_min`** 4 / 9 / 16 / 25: fg trung bình frame 625–700 là 0,295 / 0,271 / 0,274 / 0,225, không đủ và có rủi ro mất người
  tương phản thấp; giữ 4,0.
- **`uniform_darkening_spread`** 0,05 / 0,08 / 1,0: p99 cam_b 0,286 / 0,257 / 0,255 nhưng (chiều cao tắt) ID thô trong bão 99 → 120 /
  303 / –; EPFL c2_c3 cam_b nhay 1 → 3; không đổi ở MEVA cam_a/c và hành lang. Giữ 0,02.

## Câu thầy có thể hỏi
- **"NCC có phải học máy không?"** Không: là một công thức thống kê của hai cửa sổ ảnh (hiệp phương sai chia tích độ lệch chuẩn), không có
  trọng số học từ dữ liệu.
- **"Vì sao không bù được khung cửa mở?"** Đó không phải đổi sáng mà là cảnh thật thay đổi (cửa mở lộ ngoài trời, người bước vào), pixel lại cháy sáng nên
  mất vân; chỉ chặn được bằng luật sinh track.
- **"Sao tường phẳng dùng luật khác?"** Mặt phẳng không có vân nên NCC vô nghĩa; thay bằng điều kiện tỉ số sáng thay đổi mượt.
