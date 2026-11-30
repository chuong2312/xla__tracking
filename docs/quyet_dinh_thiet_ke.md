# Nhật ký quyết định thiết kế

> Mỗi quyết định ghi lại: bối cảnh, quyết định, lý do, hệ quả và tham chiếu XLA.md.
> Khi bảo vệ, câu "vì sao em chọn cách này?" được trả lời từ file này.
> Có ba trạng thái:
> - **đã chốt:** nhóm đã đồng ý.
> - **đề xuất:** chờ nhóm duyệt.
> - **chờ thầy:** phụ thuộc vào [cau_hoi_thay.md](cau_hoi_thay.md). Từ 2026-11-21 không còn quyết định nào ở trạng thái này, vì thầy đã trả lời hết.

## QĐ-01: Quay lại dữ liệu bằng chân máy
- **Trạng thái:** đã chốt (2026-11-21).
- **Bối cảnh:** video `data/real/dev/S1/cam_a` được quay cầm tay. Đo bằng `cv2.phaseCorrelate` thì khung hình trôi khoảng 25 px (ở độ rộng 640) sau 15 giây, kèm theo xoay. Trừ nền vì thế bắt toàn bộ cạnh tường, sinh tới 13 detection mỗi frame và 134 track ID.
- **Quyết định:** quay lại toàn bộ dữ liệu theo [ke_hoach_quay_video.md](ke_hoach_quay_video.md).
- **Lý do:** mọi phương pháp trừ nền đều giả định camera cố định. Chỉnh tham số không sửa được lỗi của dữ liệu. Ổn định ảnh bằng phần mềm thì tốn thêm khoảng 1 tuần và vẫn có rủi ro.
- **Hệ quả:** video S1 cũ và các kết quả trong `outputs/real_dev_S1/` chỉ còn giá trị minh họa cho lý do phải quay lại.

## QĐ-02: Hai camera chồng vùng nhìn
- **Trạng thái:** đã chốt (2026-11-21). Thầy cho dùng homography (câu 8 trong [cau_hoi_thay.md](cau_hoi_thay.md)). Số camera chốt là 2, xem QĐ-13.
- **Bối cảnh:** XLA 2.11 yêu cầu chốt cách bố trí camera, vì bố trí quyết định toàn bộ chiến lược Re-ID.
- **Quyết định:** hai camera cùng nhìn một khu vực từ hai góc lệch nhau 45–90°.
- **Lý do:**
  - Có thể dùng homography mặt sàn làm **thông tin hình học bổ trợ**. Cách này đúng chủ đề xử lý ảnh, và RANSAC được dùng đúng chỗ vì mặt sàn gần như là một mặt phẳng.
  - Không được mặc định homography luôn đúng. Nó dựa trên giả định mặt sàn gần phẳng, và sẽ sai khi chân bị che, box lệch, hai video đồng bộ lệch, hoặc hai người đứng sát nhau.
  - Ground truth Re-ID dễ gán hơn.
- **Hệ quả:**
  - Phải đồng bộ thời gian chính xác giữa hai video (vỗ tay, chuyển sang frame rate cố định).
  - Phải dán điểm mốc trên sàn.
  - Phải **báo cáo tách riêng** kết quả "chỉ ngoại hình" và "ngoại hình + hình học".

## QĐ-03: Cài cả trừ nền trung vị lẫn MOG2, chọn cái mặc định theo kết quả trên dev
- **Trạng thái:** đề xuất. Cập nhật ngày 2026-11-21, sau khi thầy cho dùng MOG2 (câu 2).
- **Bối cảnh:**
  - MOG2 là mô hình nền hỗn hợp Gaussian thích nghi, dùng để phát hiện foreground. Nó không trực tiếp xác định pixel nào là người. XLA 1 xếp MOG2 vào vùng xám, nhưng thầy đã cho dùng.
  - MOG2 của OpenCV dùng chung một `learningRate` cho cả ảnh, nên không cập nhật nền có chọn lọc được. Hệ quả là người đứng yên có thể dần bị "nuốt" vào nền (XLA 2.2).
- **Quyết định:** interface `BackgroundModel` có hai cài đặt:
  - `median_running`: khởi tạo nền bằng trung vị, cập nhật có chọn lọc bằng `accumulateWeighted` kèm mask, khử bóng bằng luật HSV (XLA 1.1).
  - `mog2`: tái dùng code có sẵn trong `legacy/detector.py`.

  Cài đặt nào làm mặc định sẽ chọn theo kết quả ablation trên dev, dựa trên hai chỉ số: tỉ lệ frame đếm đúng số người, và kết quả riêng trên S3.
- **Lý do:**
  - Chưa có dữ liệu thật thì chưa biết cách nào tốt hơn.
  - `median_running` có lợi thế khi người đứng yên. MOG2 có sẵn phát hiện bóng và chịu được nền dao động.
  - Bản thân phép so sánh cũng là một kết quả để đưa vào báo cáo.
- **Hệ quả:** vẫn phải quay 3–5 giây cảnh trống ở đầu mỗi video, vì `median_running` cần đoạn này để khởi tạo nền.

## QĐ-04: Xóa HOG+SVM
- **Trạng thái:** đề xuất (bắt buộc theo XLA 1).
- **Bối cảnh:** `legacy/detector.py` có tùy chọn `use_hog_baseline`, dùng bộ SVM đã được huấn luyện sẵn của OpenCV.
- **Quyết định:** xóa hẳn khỏi code và khỏi config, không chỉ tắt đi.
- **Lý do:** dù đang tắt, hội đồng đọc code vẫn thấy SVM, tức là ML.

## QĐ-05: Viết lại tracker theo Kalman + LK
- **Trạng thái:** đã chốt (2026-11-21). Thầy cho dùng Kalman (câu 5).
- **Bối cảnh:** tracker LK cũ dài 777 dòng, khoảng 1/3 là diagnostics, có logic ownership nhiều nhánh. Nó vẫn đổi ID 3 lần trong test giao cắt dù dùng detection chuẩn. Nhóm cần giải thích được từng bước khi bảo vệ.
- **Quyết định:**
  - Kalman vận tốc hằng dùng `cv2.KalmanFilter`; nhóm tự đặt các ma trận `F`, `H`, `Q`, `R`.
  - LK đóng vai trò một phép đo chuyển động, lấy điểm trên vùng box ∩ erode(foreground).
  - Máy trạng thái rõ ràng: `tentative / confirmed / merged / static / lost`.
  - Phân loại blob gộp và blob tách trước khi chạy Hungarian.
  - Khi hai người tách ra, ghép lại bằng nhiều tín hiệu.
- **Lý do:** Kalman cho dự đoán khi bị che (tính liên tục chuyển động, XLA 2.4). Máy trạng thái thay cho các cờ rời rạc. Mỗi file làm một việc nên dễ giải thích.
- **Hệ quả:**
  - Tracker cũ được giữ trong git bằng một tag.
  - `tests/legacy/test_tracker_crossing.py` được tái sử dụng làm test chấp nhận.
  - Định dạng `tracks.csv` giữ nguyên.

## QĐ-06: Ràng buộc dọc là mặc định, RANSAC chỉ để ablation
- **Trạng thái:** đề xuất.
- **Bối cảnh:** `estimateAffinePartial2D` giả định quan hệ đồng dạng, không đúng với người là vật không cứng. Khi chỉ có ít cặp khớp, RANSAC luôn "tìm được" một mô hình (XLA 2.8).
- **Quyết định:**
  - Yêu cầu tối thiểu 6–8 cặp khớp.
  - Ràng buộc mặc định là `|y_A/H − y_B/H| < δ`.
  - RANSAC chỉ là một nhánh trong ablation.
- **Hệ quả:** nếu RANSAC làm giảm rank-1 thì đó cũng là một phát hiện đáng báo cáo.

## QĐ-07: Resize giữ tỉ lệ về 640×360
- **Trạng thái:** đề xuất.
- **Bối cảnh:** config cũ dùng 640×480 (4:3), làm méo video 16:9 và sai lệch mọi ngưỡng tính bằng pixel (XLA 2.15).
- **Quyết định:** resize giữ tỉ lệ. Ngưỡng pixel ghi ở độ phân giải tham chiếu và quy đổi bằng `scaled()`.

## QĐ-08: Hiệu chỉnh tham số bằng quét lưới, không dùng chữ "train"
- **Trạng thái:** bắt buộc (XLA 1, 5).
- **Quyết định:**
  - Trọng số và ngưỡng chỉ chọn bằng quét lưới thủ công trên dev, có ghi lại.
  - Không dùng hồi quy hay tối ưu gradient để "fit".
  - Trong báo cáo dùng các từ "hiệu chỉnh tham số", "tập hiệu chỉnh", "tập đánh giá".

## QĐ-09: Làm bản tối thiểu chạy từ đầu đến cuối trước, cổng nghiệm thu có hạn thời gian
- **Trạng thái:** đề xuất.
- **Bối cảnh:**
  - Công sức trước đây dồn vào tối ưu tracker trên video tổng hợp qua 5 vòng sửa và 2 vòng audit, trong khi Re-ID (phần chính của đề tài) chưa có.
  - Cổng nghiệm thu cứng có thể chặn cả dự án (XLA 4.2).
- **Quyết định:**
  - Thứ tự ưu tiên: C (bản tối thiểu) → D → F (chỉ SIFT) → G → H (XLA 4.4).
  - Mỗi cổng có giới hạn tối đa 5 ngày. Quá hạn thì ghi nhận là hạn chế rồi làm tiếp.

## QĐ-10: Ưu tiên code dễ hiểu và có tài liệu cho từng module
- **Trạng thái:** đã chốt (2026-11-21).
- **Bối cảnh:** nhóm viết code cùng AI (thầy không cấm, xác nhận ngày 2026-11-21). Vì vậy mục tiêu số 1 là hiểu và bảo vệ được.
- **Quyết định:**
  - Áp dụng quy tắc code và quy trình bàn giao ở mục 6 của [de_xuat_phuong_an.md](de_xuat_phuong_an.md).
  - Mỗi module bàn giao kèm tài liệu, lệnh `--explain` xuất ảnh minh họa, câu hỏi bảo vệ và một buổi tự kiểm tra.

## QĐ-11: Dùng hàm có sẵn của OpenCV và SciPy
- **Trạng thái:** đã chốt. Thầy cho phép (2026-11-21).
- **Quyết định:** dùng các hàm có sẵn thay vì tự cài: `calcOpticalFlowPyrLK`, `KalmanFilter`, `linear_sum_assignment`, `findHomography`, `createBackgroundSubtractorMOG2`, SIFT/ORB… Nhóm chỉ tự viết những phần ngắn và là ý tưởng riêng của nhóm: trừ nền trung vị, gating, máy trạng thái, cách tính điểm tương đồng.
- **Lý do:** dành thời gian cho phần chính là Re-ID và đếm qua cửa.
- **Hệ quả:** vẫn phải giải thích được thuật toán bên trong từng hàm. Hàm thư viện nào được dùng thì có mục giải thích trong tài liệu của module tương ứng.

## QĐ-12: Đếm người IN/OUT là bắt buộc *(ĐÃ BỎ theo QĐ-21)*
- **Trạng thái:** đã chốt. Thầy yêu cầu (2026-11-21).
- **Quyết định:**
  - Phần E (`door.py`) nằm trong phạm vi bắt buộc.
  - Cảnh cửa là kịch bản bắt buộc trong [ke_hoach_quay_video.md](ke_hoach_quay_video.md), và phải có lúc 2 người qua cửa cùng lúc theo hai chiều ngược nhau.

## QĐ-13: 2 camera, 4 người
- **Trạng thái:** đã chốt (nhóm, 2026-11-21). Thầy cho tối đa 4 camera cố định và không nói gì về số người.
- **Quyết định:** dùng 2 camera chồng vùng nhìn, mỗi cảnh có 4 người. Config và code Re-ID vẫn thiết kế cho tối đa 4 camera, ghép theo từng cặp camera.
- **Lý do:**
  - 2 camera là cách bố trí đơn giản nhất để đồng bộ, tính homography và gán nhãn.
  - 4 người cho nhiều cặp ghép hơn 3 người, nên kết quả ít bị "nhảy bậc" hơn (XLA 3.2). Cụ thể, khi hai camera đều phát hiện đủ người và ghép một-một trọn vẹn: với 3 người, số cặp đúng chỉ có thể là 0, 1 hoặc 3; với 4 người là 0, 1, 2 hoặc 4.
- **Hệ quả:** che khuất nhiều hơn, và công gán nhãn tăng khoảng 1/3 (còn khoảng 10,5–17,5 giờ).

## QĐ-14: Auto SIFT: làm cả hai nghĩa rồi so sánh
- **Trạng thái:** đã chốt (nhóm, 2026-11-21). Thầy cho dùng auto SIFT nhưng không nói rõ là nghĩa nào.
- **Quyết định:** bảng ablation của phần F/G có ba nhánh, nhánh nào cũng chỉ giữ N keypoint mạnh nhất:
  - SIFT thường: `SIFT(nfeatures=N)`.
  - `sift_auto`: khi crop có quá ít keypoint thì hạ `contrastThreshold` rồi chạy lại (XLA 2.18).
  - ASIFT: `cv2.AffineFeature_create(cv2.SIFT_create())` (Morel và Yu, 2009).
- **Lý do:** hai nghĩa giải hai vấn đề khác nhau. `sift_auto` giải chuyện crop có quá ít keypoint. ASIFT giải chuyện hai camera nhìn lệch góc nhau.
- **Hệ quả:**
  - Không phải phiên bản OpenCV nào cũng có ASIFT. Nhóm đã chạy thử thành công trên OpenCV 5.1.0, nên phải ghim đúng phiên bản này.
  - ASIFT chậm hơn và sinh nhiều keypoint hơn hẳn. Trên crop 128×256, ASIFT ra 8.206 keypoint trong 64 ms, còn SIFT ra 501 keypoint trong 19 ms. Vì vậy ASIFT chỉ chạy trên các crop của gallery.

## QĐ-15: File đáp án có thêm cột `occluded` và `keyframe`
- **Trạng thái:** đã làm (2026-11-21).
- **Bối cảnh:** XLA 3.3 yêu cầu:
  - ghi rõ người bị che hay không;
  - chỉ chấm precision/recall của detector trên frame gán tay;
  - bỏ qua frame bị che nặng.
- **Quyết định:** đáp án có các cột `frame,gt_id,x,y,w,h,occluded,keyframe`.
  - `occluded`: 0 là không che, 1 là che một phần, 2 là che nặng.
  - `keyframe`: 1 là box gán tay, 0 là box nội suy. Frame nội suy lấy mức che lớn hơn của hai keyframe hai bên.
  - Công cụ gán nhãn có thêm phím `o` để đổi mức che.
- **Hệ quả:**
  - `detection_pr` chỉ chấm frame mà mọi box đều gán tay và không box nào bị che nặng.
  - File đáp án cũ (không có hai cột này) vẫn đọc và chấm được như trước.

## QĐ-16: Video tổng hợp v2 vẽ theo tọa độ sàn và homography *(ĐÃ BỎ theo QĐ-31: chỉ dùng video thật)*
- **Trạng thái:** đã làm (2026-11-21).
- **Bối cảnh:** chưa có video thật. Video tổng hợp cũ chỉ có đáp án cho một camera, các hộp màu trên nền phẳng, và chỉ 3 "người".
- **Quyết định:**
  - Đặt 4 người trên một mặt sàn tính bằng mét; mỗi camera là một homography sàn → ảnh.
  - Vẽ người ở xa trước để có che khuất tự nhiên.
  - Dùng bản đồ "ai ở pixel nào" để tính box phần nhìn thấy và mức che.
  - 5 kịch bản: `s1`, `s2`, `s3`, `s4`, `door`.
- **Lý do:** có đáp án chính xác cho cả hai camera, cho Re-ID (ai là ai) và cho sự kiện qua cửa, cùng với homography A → B biết trước để kiểm tra công cụ click điểm sàn.
- **Hệ quả:** người là hình chữ nhật đi thẳng đều, nên kết quả trên video tổng hợp chỉ dùng để kiểm tra code. Tham số phải hiệu chỉnh lại trên video thật.

## QĐ-17: Cảnh cửa dùng bố trí "hành lang + cửa" *(ĐÃ BỎ theo QĐ-21)*
- **Trạng thái:** đã chốt cho cảnh cửa (2026-11-21). Các kịch bản S1–S4 vẫn theo QĐ-02 (hai camera cùng nhìn một khu vực). Nếu sau này muốn dùng bố trí này cho cả đồ án thì chỉ cần sửa kế hoạch quay; code đã hỗ trợ cả hai.
- **Bối cảnh:** nhóm đề xuất bố trí giống camera an ninh thật: camera A ở đầu hành lang thấy người đi tới rồi rẽ vào cửa; camera B gắn đối diện cửa, thấy người đi qua cửa.
- **Quyết định:** quay cảnh cửa theo bố trí này ([ke_hoach_quay_video.md](ke_hoach_quay_video.md), mục 3b). Video tổng hợp có kịch bản `hanh_lang_cua` mô phỏng đúng bố trí này.
- **Lý do:**
  - Sát thực tế.
  - Camera B nhìn thẳng cửa nên đếm VÀO/RA tốt.
  - Có thêm một cách nhận ra cùng một người mà không cần nhìn quần áo (QĐ-18).
- **Hệ quả:**
  - Hai camera chỉ chung vùng quanh cửa, nên homography chỉ dùng được ở vùng đó.
  - Camera A nhìn cửa rất nghiêng, nên đếm ở camera A kém tin cậy hơn camera B.
  - Đồng bộ giờ trở thành bắt buộc.

## QĐ-18: Ghép người giữa hai camera bằng thời gian qua cửa *(ĐÃ BỎ theo QĐ-21)*
- **Trạng thái:** đã làm (2026-11-21), `src/door_matching.py`.
- **Bối cảnh:** XLA 2.11 gợi ý dùng thời gian làm ràng buộc khi các camera không cùng nhìn một khu vực. Với bố trí QĐ-17, thời điểm qua cửa là tín hiệu rất rõ.
- **Quyết định:** hai lượt qua cửa **cùng chiều**, lệch nhau không quá `reid.door_event_max_gap_s` giây, được phép ghép. Ghép một-một bằng Hungarian để tổng độ lệch nhỏ nhất.
- **Lý do:** đơn giản, không dùng màu, nên giải được cả trường hợp hai người mặc giống nhau.
- **Hệ quả:**
  - Bó tay khi hai người qua cửa gần như cùng lúc; khi đó kết hợp thêm ngoại hình và homography.
  - Trong báo cáo, kết quả "chỉ dùng thời gian" được báo riêng, giống cách báo riêng kết quả homography.

## QĐ-19: Cách tính và gộp điểm giống nhau khi nhận dạng lại
- **Trạng thái:** đã làm (2026-11-21). Các con số phải hiệu chỉnh lại trên dev thật.
- **Quyết định:**
  - **Điểm keypoint** = 0 nếu có ít hơn 6 cặp khớp tốt, ngược lại `min(1, n/30)`. Lấy cặp ảnh mẫu tốt nhất giữa hai gallery.
  - **Điểm màu** = 1 − trung bình khoảng cách Bhattacharyya của thân trên và thân dưới.
  - **Điểm sàn** = trung bình `exp(−d²/2σ²)`.
  - **Gộp** bằng trung bình có trọng số 0,4 / 0,4 / 0,2, chỉ tính các điểm đang có.
  - Ghép bằng Hungarian; **ngưỡng 0,3**.
  - Luôn báo riêng "chỉ ngoại hình" và "ngoại hình + sàn".
- **Lý do:**
  - Đổi số cặp khớp thành điểm 0–1 có "mức đủ", để không bị phụ thuộc vào tổng số keypoint.
  - Ngưỡng 0,3 nằm giữa điểm của cùng người (0,42–0,94) và khác người (≤ 0,14) trên video tổng hợp.

## QĐ-20: Giai đoạn 2 bắt đầu; tracker mới đặt trong file riêng, tracker cũ giữ lại
- **Trạng thái:** đã làm (2026-11-21). Nhóm yêu cầu làm phần hệ thống trước, chưa cần dữ liệu thật.
- **Quyết định:**
  - Hệ thống mới gồm `src/detect/detection.py`, `src/tracking/people_tracker.py`, `src/pipeline.py` và `run.py`.
  - Tracker cũ (`legacy/tracker.py`) cùng detector cũ được giữ nguyên, để báo cáo có thể so sánh cũ với mới.
  - Hệ thống được thử trên video tổng hợp v2.
- **Ba quy tắc của tracker**, rút ra khi thử ([11_tracker_moi.md](11_tracker_moi.md)):
  1. Box mới to hoặc nhỏ bất thường **và** chồng lên người khác thì không lấy vị trí, kích thước từ box đó.
  2. Chỉ gộp các mảnh nằm trên dưới nhau.
  3. Khi hai người dính nhau, chỉ người đứng trước giữ Lucas-Kanade. Thí nghiệm so sánh: MOTA 0,758, IDF1 0,84, tốt nhất trong 3 cách thử.
- **Hệ quả:** `src/evaluation/metrics.py` giờ chấm cả các trạng thái `merged` và `static` (`SCORED_TRACK_STATES`), vì tracker mới vẫn báo vị trí người trong hai trạng thái đó.

## QĐ-21: Bỏ phần đếm VÀO/RA qua cửa
- **Trạng thái:** đã làm (nhóm quyết định, 2026-11-22).
- **Bối cảnh:** nhóm muốn tập trung vào video hành lang có nhiều người đi lại.
- **Quyết định:** bỏ hẳn:
  - đếm VÀO/RA (`src/door.py`);
  - ghép hai camera theo thời gian qua cửa (`src/door_matching.py`);
  - các cảnh `door`, `hanh_lang_cua`;
  - tài liệu 05, 07.
  Các mục QĐ-12, QĐ-17, QĐ-18 hết hiệu lực.
- **Rủi ro:** ngày 2026-11-21 thầy đã trả lời rằng đếm VÀO/RA là **bắt buộc** (câu 6 trong [cau_hoi_thay.md](cau_hoi_thay.md)). Bỏ phần này là trái yêu cầu đó. **Nhóm cần trao đổi lại với thầy.**
- **Lấy lại khi cần:** toàn bộ code, test và tài liệu của phần cửa còn trong commit `827121c` trên nhánh `redesign`.

## QĐ-22: Chỉ một bố trí: hành lang, hai camera ở cùng một đầu *(phần video máy vẽ ĐÃ BỎ theo QĐ-31; bố trí vẫn dùng cho kế hoạch quay)*
- **Trạng thái:** đã làm (nhóm chốt, 2026-11-22).
- **Quyết định:**
  - Hành lang rộng 3 m, dài 10 m.
  - Hai camera ở cùng một đầu (góc trái, góc phải), cùng nhìn dọc vào trong.
  - Mỗi cảnh có 4 người.
  - Video tổng hợp có 5 kịch bản: `s1` đi thưa, `s2` cắt nhau, `s3` đứng yên, `s4` mặc giống, `s5` đi thành nhóm.
  - Bố trí `san_chung` cũ cũng bỏ.
- **Lý do:** hai camera cùng thấy mặt trước người, nên vẫn dùng được vị trí sàn (QĐ-02). Bố trí này cũng giống camera an ninh hành lang thật.
- **Hệ quả:** trong hành lang nhìn dọc, nhiều người đi ngược chiều sẽ chồng lên nhau lâu, nên khó giữ đúng tên ([11](11_tracker_moi.md), [12](12_he_thong.md)).

## QĐ-23: Nối các đoạn track bị đứt sau khi bám người
- **Trạng thái:** đã làm (2026-11-22), `src/tracking/tracklet_linking.py`.
- **Quyết định:**
  - Nối đoạn sau với đoạn trước khi đoạn sau bắt đầu sau đoạn trước không quá 120 frame, ở gần chỗ đoán theo vận tốc (không quá 3 lần đường chéo box), và có màu áo giống.
  - Ghép bằng Hungarian.
  - Báo MOTA/IDF1 cả trước lẫn sau khi nối.
- **Kết quả:** IDF1 trung bình tăng 0,783 → 0,796 ([13](13_noi_tracklet.md)). Giúp ít, vì lỗi chính là tráo tên chứ không phải track bị đứt.

## QĐ-24: Sửa lỗi tráo tên khi nhiều người dính nhau lâu
- **Trạng thái:** đã làm (2026-11-22).
- **Nguyên nhân tìm được:** người ở mép cụm gộp chập chờn quanh ngưỡng 60% "trong cụm / ngoài cụm", bị tính là mất dấu rồi bị xóa. Khi người đó hiện ra, track của người khác (vẫn còn khuất) "cướp" box của họ.
- **Quyết định:**
  - **Ngưỡng có độ trễ:** vào cụm cần 60%, ở lại cụm chỉ cần 30% (`merge_keep_coverage`).
  - **Chặn ghép lại khác màu:** độ giống màu < 0,5 thì cấm (`recover_min_color_similarity`).
- **Đã thử nhưng không giữ** (bảng ở [11](11_tracker_moi.md)):
  - thêm màu vào bước ghép bình thường;
  - cập nhật màu và ảnh mẫu từ từ;
  - đổi trọng số khi ghép lại;
  - so khớp ảnh mẫu NCC trong cụm.

  Các công tắc vẫn còn trong config để chạy lại thí nghiệm.
- **Kết quả:** IDF1 trung bình 0,783 → 0,806. Trên toàn hệ thống: `s2` cam B 0,66 → 0,78, `s4` cam B 0,69 → 0,78, nhận dạng lại ở `s4` từ 1/4 lên 2/4 (chỉ ngoại hình) và 4/4 (có vị trí sàn).

## QĐ-25: Dùng MOG2 làm mô hình nền mặc định
- **Trạng thái:** đã làm (2026-11-22), `detection.background: mog2`.
- **Bối cảnh:** lần đầu chạy trên video thật (EPFL "4p", camera c0/c1, 360×288, 25 fps). Không có cảnh trống ở đầu video, ánh sáng nhấp nháy.
- **Đo được** (tỉ lệ pixel bị coi là foreground, c1, 1800 frame đầu; càng thấp càng ít báo nhầm):
  - trừ nền trung vị: 15,5%; báo nhầm cả mảng tường và thảm;
  - trừ nền trung vị kèm bù độ sáng (`exposure_compensation`): 14,8%, gần như không đỡ;
  - MOG2: 5,0%.
- **Quyết định:** chọn MOG2 làm mặc định. Trừ nền trung vị vẫn giữ để so sánh; `exposure_compensation` mặc định tắt. *(Ghi chú 2026-11-29: `exposure_compensation` đã được thay bằng `detection.exposure`, xem QĐ-41.)*
- **Đánh đổi:** trên video tổng hợp, MOG2 cho MOTA cao hơn nhưng nhận dạng lại ở `s2` kém hơn ([12](12_he_thong.md)). MOG2 cập nhật nền cả ảnh, nên người đứng yên lâu có thể bị "nuốt" dần vào nền.

## QĐ-26: Gộp mảnh người dựa trên mô hình chiều cao theo vị trí chân
- **Trạng thái:** đã làm (2026-11-22), `src/detect/height_model.py`, `src/detect/detection.py`.
- **Vấn đề:** trên EPFL, người mặc áo đen đứng trước ghế hay tường tối bị mất cả phần thân trong mask. Bước tìm người trả về hai mảnh, đầu và chân, và tracker tạo hai track cho cùng một người. Khoảng một nửa số khung là mảnh người (chiều cao trung vị chỉ bằng nửa chiều cao người nguyên vẹn).
- **Đã thử nhưng bỏ** (trung bình 5 cảnh tổng hợp, sau khi nối tracklet):
  - gộp mọi mảnh xếp trên – dưới: IDF1 0,82 → 0,77; nhận dạng lại `s2` còn 1/4;
  - bỏ track mảnh trong tracker (`fragment_max_vertical_overlap`, để lại trong config, mặc định tắt): IDF1 0,81 → 0,78.

  Lý do chung: trong hành lang nhìn dọc, người ở xa nằm ngay trên đầu người ở gần, nên "trên – dưới" không phân biệt được "mảnh của một người" với "hai người đứng trước – sau".
- **Quyết định:**
  - Ước lượng chiều cao người mong đợi `h(y_chân) = a·y_chân + b` từ 1500 frame đầu của chính video. Lấy phân vị 90% của chiều cao box trong từng khoảng y_chân, rồi kẻ đường thẳng qua các điểm đó bằng **Theil–Sen** (độ dốc = trung vị độ dốc của mọi cặp điểm). Lần đầu dùng bình phương tối thiểu thì khoảng sát mép dưới ảnh (người bị cắt chân) kéo cả đường xuống thấp; trung vị không bị kéo như vậy.
  - Chỉ gộp hai mảnh thẳng hàng khi box gộp cao không quá `1,15 × h(y_chân)`.
- **Không phải học máy:** chỉ là thống kê (phân vị, trung vị) và kẻ đường thẳng qua khoảng 10 điểm; không có nhãn, không có mô hình phân loại.
- **Kết quả:**
  - Tổng hợp (MOG2, trung bình 5 cảnh): MOTA 0,718 → 0,723, IDF1 0,814 → 0,822.
  - EPFL (không có đáp án, chỉ đếm): số track đang chạy mỗi frame giảm 5,9 → 4,8 (c0) và 5,9 → 4,6 (c1), trong cảnh có tối đa 4 người. Vẫn còn thừa track và đổi ID nhiều.
- **Ca còn sai:** hai người cùng mặc áo đen đứng chồng trước – sau. Box gộp "đầu người sau + chân người trước" chỉ cao hơn một người vài pixel nên vẫn bị gộp (`outputs/explain/chieu_cao/2_gop_manh.png`).

## QĐ-27: Chỉ tạo track mới từ khung đủ cao một người
- **Trạng thái:** đã làm (2026-11-22), `src/detect/height_model.py` (`tall_enough`), `src/tracking/people_tracker.py` (`_create_tracks`).
- **Bối cảnh:** sau QĐ-26, EPFL vẫn có khoảng 4,7 track mỗi frame (cảnh tối đa 4 người) và gần 200 ID mỗi camera. Phân tích các track:
  - khoảng 250 track mỗi camera chết khi còn `confirmed`, tuổi trung vị chỉ 36 frame (1,4 giây);
  - bỏ các track rời khỏi mép ảnh, còn khoảng 200 track; 11 frame trước khi chết, những track này đã không còn điểm LK, và ở frame cuối 85% box gần như trống.

  Đây là **track trùng** sinh ra từ một mảnh người (đầu hoặc chân). Khi người đó lại được tìm thấy nguyên vẹn, track chính nhận khung, còn track mảnh trôi vào chỗ trống rồi chết.
- **Quyết định:** detection chỉ được tạo track mới khi `h ≥ 0,6 · h_mong_đợi(y_chân)` (`new_track_min_height_ratio`), trừ khi box chạm mép ảnh (`new_track_border_px` = 5), vì người đang bước vào khung hình thì bị cắt. Khung mảnh vẫn được ghép với track đã có như cũ.
- **Hiệu chỉnh tham số** (tổng hợp: trung bình 10 camera sau khi nối; EPFL: track mỗi frame và số ID sau khi nối, A / B):

  | Ngưỡng | MOTA | IDF1 | EPFL track/frame | EPFL số ID |
  |---|---|---|---|---|
  | 0 (tắt) | 0,723 | 0,822 | 4,81 / 4,63 | 199 / 191 |
  | 0,4 | 0,723 | 0,822 | 3,92 / 3,78 | 112 / 98 |
  | 0,5 | 0,723 | 0,822 | 3,77 / 3,51 | 95 / 81 |
  | **0,6** | **0,723** | **0,822** | **3,61 / 3,26** | **85 / 66** |
  | 0,7 | 0,716 | 0,818 | 3,46 / 3,14 | 74 / 60 |

  Chọn 0,6: mức cao nhất mà điểm tổng hợp chưa giảm. Nhận dạng lại trên tổng hợp không đổi ở mọi mức.
- **Kiểm tra không bỏ sót:** tỉ lệ khung đủ cao một người mà không có track nào phủ (IoU > 0,3) **giảm** 23% → 16% (A) và 19% → 11% (B). Luật mới không làm mất người được tìm thấy nguyên vẹn; nó còn giúp, vì track mảnh không còn chiếm chỗ.
- **Còn lại:** mỗi frame EPFL chỉ có khoảng 2,3 khung đủ cao, trong khi có tới 4 người. Người mặc đồ tối trước nền tối, và người đứng yên bị MOG2 dần coi là nền, không được tìm thấy. Đó là giới hạn của bước tìm người, không phải của tracker.

## QĐ-28: MOG2 quên nền chậm hơn (learning rate 0,005 → 0,001)
- **Trạng thái:** đã làm (2026-11-22), `detection.mog2_learning_rate: 0.001`.
- **Vấn đề:** MOG2 cập nhật nền ở **mọi** pixel, kể cả chỗ có người (không cập nhật chọn lọc được). Với 0,005, nền theo kịp sau khoảng 200 frame (8 giây ở 25 fps), nên người đứng yên vài giây bị "nuốt" vào nền rồi biến mất. Trên EPFL, ảnh debug có nhiều người đứng yên không có khung.
- **Hiệu chỉnh tham số** (tổng hợp: trung bình 10 camera sau khi nối; EPFL: số ID sau khi nối A / B):

  | learning rate | MOTA | IDF1 | Nhận dạng lại s4 (ngoại hình) | EPFL số ID |
  |---|---|---|---|---|
  | 0,005 | 0,723 | 0,822 | 2/4 | 85 / 66 |
  | 0,002 | 0,747 | 0,837 | 4/4 | 62 / 48 |
  | **0,001** | **0,755** | **0,836** | **4/4** | **54 / 48** |
  | 0,0005 | 0,760 | 0,846 | 4/4 | 41 / 55 |

  Chỉ đo bước tìm người trên EPFL, số khung đủ cao một người mỗi frame tăng 2,47 → 2,64 (A) và 2,25 → 2,57 (B).
- **Vì sao chọn 0,001 mà không chọn 0,0005:**
  - Video tổng hợp không có ánh sáng đổi, nên luôn có lợi cho việc quên thật chậm.
  - 0,0005 cần khoảng 80 giây mới theo kịp khi đèn đổi hoặc khi người đứng lâu rời đi (để lại "bóng ma"); 0,001 cần khoảng 40 giây.
  - Trên EPFL hai mức ngang nhau (A tốt hơn ở 0,0005, B tốt hơn ở 0,001).
- **Đã thử và bỏ:** trừ nền trung vị có cập nhật chọn lọc trên EPFL: 14–20% ảnh bị coi là foreground (báo nhầm nhiều).
- **Rủi ro:** khi ánh sáng thay đổi nhanh (bật đèn, mây che nắng qua cửa sổ), nền theo không kịp và báo nhầm cả mảng lớn trong vài chục giây.

## QĐ-29: Áp dụng kết quả hai vòng hiệu chỉnh tham số *(chấm chủ yếu trên video máy vẽ; phải làm lại trên video thật, QĐ-31)*
- **Trạng thái:** đã làm (2026-11-22), bằng `tools/hieu_chinh.py`. Chi tiết từng lượt ở [14](14_hieu_chinh_tham_so.md).
- **Cách làm:** mỗi vòng đổi riêng từng tham số (2 giá trị quanh giá trị đang dùng). Một giá trị chỉ được giữ khi **cả hai** điều kiện đúng:
  - điểm trên 5 cảnh tổng hợp, `(MOTA + IDF1) / 2`, không giảm, và nhận dạng lại không giảm;
  - trên EPFL, số ID không tăng và số track mỗi frame không tụt mạnh.

  Sau đó chấm lại bản gộp, vì các tham số ảnh hưởng lẫn nhau.
- **Thay đổi đã áp dụng:**

  | Tham số | Cũ | Mới |
  |---|---|---|
  | `detection.min_area` | 150 | 300 |
  | `people_tracker.iou_gate` | 0,1 | 0,2 |
  | `people_tracker.max_misses` | 10 | 3 |
  | `people_tracker.new_track_min_height_ratio` | 0,6 | 0,7 |
  | `tracklet_linking.min_color_similarity` | 0,5 | 0,3 |
  | `tracklet_linking.max_cost` | 1,0 | 1,3 |
- **Kết quả:**

  | | Điểm tổng hợp | MOTA | IDF1 | Nhận dạng lại | EPFL số ID A / B | EPFL track ma A / B |
  |---|---|---|---|---|---|---|
  | Trước | 0,796 | 0,755 | 0,836 | 18/20 \| 18/20 | 54 / 48 | 12% / 13% |
  | Sau | **0,825** | **0,779** | **0,870** | **20/20 \| 20/20** | **34 / 31** | **7% / 8%** |

  "Track ma" là track không đứng trên khung tìm được nào (trôi ở chỗ không có ai). Tỉ lệ người nguyên vẹn được track bám giữ nguyên (89% / 92%), nên phần giảm số track là bớt track thừa, không phải bỏ sót thêm người.
- **Đã thử nhưng không giữ** (điểm tổng hợp tăng nhưng nhận dạng lại giảm 20/20 → 18/20): `mog2_var_threshold` 30, `merge_max_frames` 60, `kalman.acceleration_std_px` 0,2.
- **Để ngỏ** (tổng hợp không đổi, EPFL ít ID hơn, nhưng chưa kiểm chứng được là đúng hay chỉ là gộp nhầm): `mog2_learning_rate` 0,0005, `confirm_hits` 4, `tracklet_linking.max_cost` 1,6.
- **Rủi ro:** chỉnh trên 5 cảnh tổng hợp và một video thật; với video khác (ánh sáng, góc quay khác) có thể phải chỉnh lại.

## QĐ-30: Ổn định hình trước khi tìm người; chỉ dùng mô hình chiều cao khi nó khớp
- **Trạng thái:** đã làm (2026-11-22), `src/detect/stabilization.py`, `src/detect/height_model.py`.
- **Bối cảnh:** chạy hệ thống trên **mọi** video thật trong `data/real`, không chỉ EPFL c0+c1:
  - `dev/S1` (giếng trời nhiều tầng, 1024×576, 18 giây, một camera): 48 ID, khoảng 10 khung mỗi frame. So với frame đầu, khung hình **trôi dần tới khoảng 40 px** (đo bằng tương quan pha), dù giữa hai frame liền nhau chỉ trôi khoảng 0,15 px. Mép cửa sổ, cột, lan can bị coi là "đang chuyển động".
  - Mô hình chiều cao của S1 không khớp: người ở nhiều tầng nên "chân càng thấp thì người càng cao" sai. Mô hình đoán người cao 95–111 px trong khi người thật cao khoảng 52 px, nên khung người thật bị chặn, không được tạo track (QĐ-27).
- **Quyết định:**
  1. **Ổn định hình** (`stabilization`): bám các điểm góc của frame đầu sang frame hiện tại bằng Lucas-Kanade, ước lượng phép dời + xoay + co giãn đều bằng RANSAC (`cv2.estimateAffinePartial2D`; điểm trên người đang đi bị loại vì không theo chuyển động chung), rồi đưa frame về tọa độ frame đầu. Góc ảnh dời dưới 1 px thì giữ nguyên frame. Box ghi ra file được đổi ngược về tọa độ video gốc.
  2. **Kiểm tra mô hình chiều cao:** độ lệch tương đối trung vị của các điểm so với đường thẳng > 15% (`height_model.max_residual`) thì không dùng mô hình. Đo được: video hợp giả định 1–11%, S1 22%.
- **Kết quả** (`outputs/hieu_chinh/05_on_dinh_hinh/`):

  | | Không ổn định hình | Có ổn định hình |
  |---|---|---|
  | S1: foreground (frame 300) | 9,8% ảnh | 1,3% ảnh |
  | S1: số ID / track mỗi frame | 66 / 11,7 | **22 / 3,1** |
  | 5 cảnh tổng hợp | 0,825, 20/20 | 0,825, 20/20 (không đổi) |
  | EPFL c0+c1, c2+c3 (camera cố định) | 34/31, 63/89 ID | 34/31, 62/89 ID (không đổi) |
- **Không phải học máy:** Lucas-Kanade, RANSAC và phép biến đổi affine đều là xử lý ảnh / ước lượng cổ điển.
- **Ghi chú (QĐ-32):** video S1 dùng để đo ở trên đã bị xóa theo yêu cầu của nhóm. Hiện không còn video thật nào bị trôi để kiểm tra lại.
- **Còn lại ở S1 (lúc đo):** phản chiếu trên kính cửa sổ vẫn sinh vài khung nhầm. Ổn định hình chỉ bù được camera trôi chậm hoặc rung nhẹ; camera quay theo người (lia máy) thì nền thay đổi hẳn, cách trừ nền không dùng được.

## QĐ-31: Chỉ dùng video thật; xóa toàn bộ video và hình máy vẽ *(phần dữ liệu EPFL tải thêm đã bỏ theo QĐ-32)*
- **Trạng thái:** đã làm (2026-11-23). Đây là **quy tắc bắt buộc** của nhóm.
- **Quyết định:**
  - Không dùng ảnh hay video do máy vẽ cho **bất cứ việc gì**: chấm điểm, hiệu chỉnh tham số, test, minh họa, báo cáo.
  - Đã xóa video máy vẽ (`data/synthetic`, `data/synthetic_v2`), 5 công cụ sinh video, các test và tài liệu dựa trên chúng (`docs/01_video_tong_hop.md`). Các file này vẫn còn trong lịch sử git nếu cần tra lại.
  - **Test có hình ảnh** chạy trên video thật (EPFL, S1). **Test chỉ có con số** (tọa độ khung, ma trận chi phí, công thức) giữ nguyên, vì không phải hình ảnh. Máy thiếu dữ liệu thì test cần video tự bỏ qua kèm lời nhắc.
- **Dữ liệu:** lúc đầu nhóm tải thêm hai bộ EPFL có đáp án (phòng thí nghiệm 6 người, lối đi ngầm) để chấm điểm.
  Theo QĐ-32, hai bộ này và video S1 đã bị xóa; dự án chỉ dùng video do nhóm đưa. Các con số đo trên hai bộ đó
  không còn dùng.
- **Phát hiện vẫn đúng với video của nhóm** (cùng cỡ ảnh 360×288):
  - Hệ thống trên video thật yếu hơn nhiều so với con số trên video máy vẽ trước đây.
  - Điểm đặc trưng SIFT khớp ít, màu áo phân biệt kém khi người cùng tông màu.
  - Các ngưỡng chọn trên video máy vẽ (`reid.match_threshold`, `tracklet_linking.min_color_similarity`…) phải hiệu chỉnh lại trên video thật có đáp án.
- **Hệ quả:** các quyết định hiệu chỉnh trước đây (QĐ-25 … QĐ-29) có phần dựa trên điểm video máy vẽ, nên phải
  hiệu chỉnh lại khi video của nhóm có đáp án.

## QĐ-32: Chỉ dùng video do nhóm đưa
- **Trạng thái:** đã làm (2026-11-23), theo yêu cầu của nhóm.
- **Quyết định:**
  - Dự án chỉ dùng video thật **do nhóm đưa**. Hiện là bộ EPFL phòng thí nghiệm 4 người: 4 file avi gốc, 4 camera, mỗi file 3915 frame.
  - Đã xóa:
    - hai bộ EPFL tải thêm (phòng thí nghiệm 6 người, lối đi ngầm), kèm đáp án, file hiệu chỉnh và các cảnh của chúng;
    - video S1;
    - bản mp4 cũ của bộ 4 người, vì đã thay bằng bản avi gốc nhóm đưa;
    - công cụ đổi đáp án EPFL (`tools/epfl_dap_an.py`).
  - Không tự tải thêm video hay bộ dữ liệu nào nếu nhóm không yêu cầu.
- **Hệ quả:**
  - **Chưa có video nào có đáp án**, nên chưa tính được MOTA, IDF1 hay số người ghép đúng; hệ thống chỉ đếm được số ID và số track ([12](12_he_thong.md)).
  - Test tự động chạy trên 4 video của nhóm và kiểm tra những thứ không cần đáp án ([15](15_du_lieu_that_va_dap_an.md)):
    - khung đúng cỡ người theo hiệu chỉnh camera (trung vị 0,90);
    - số tên thừa (7 tên trong 1000 frame đầu);
    - màu áo cùng người giống hơn khác người;
    - …
  - Chế độ oracle của nhận dạng lại (`tools/run_reid.py`, `tools/explain_reid.py`) cần đáp án nên tạm chưa dùng được.
  - Không còn video thật nào có camera bị trôi, nên bước ổn định hình (QĐ-30) chỉ còn được kiểm tra bằng con số.
- **Bước tiếp theo:** nhóm khoanh đáp án cho một đoạn video bằng `tools/annotate.py`, rồi hiệu chỉnh lại tham số theo điểm thật.

## QĐ-33: Khởi động nhanh cho MOG2
- **Trạng thái:** đã làm (2026-11-23), `detection.mog2_warmup_frames: 50`.
- **Vấn đề:** MOG2 học nền chậm ngay từ frame đầu (`mog2_learning_rate` 0,001, QĐ-28). Nó chưa kịp nhớ căn phòng trống, nên trong 4 giây đầu khoảng 20% ảnh bị coi là chuyển động: khoảng 5 khung ma mỗi frame, và 101 tên ma ở camera 0.
- **Quyết định:** trong 50 frame đầu (2 giây), MOG2 tự học nhanh (learningRate = −1); sau đó mới học chậm như cũ.
- **Kết quả:**
  - Phòng trống ở 2 giây đầu: phần ảnh bị coi là chuyển động giảm từ 18–20% xuống 0,01–0,09%.
  - Số ID sau khi nối giảm 42 → 36 (camera 0) và 26 → 16 (camera 1).
- **Điều kiện:** vài giây đầu video ít người đi qua (đã có trong hướng dẫn quay, `data/README.md`).

## QĐ-34: Bài chấm không cần đáp án
- **Trạng thái:** đã làm (2026-11-23), `src/evaluation/khong_dap_an.py`, `tools/cham_khong_dap_an.py`; `tools/hieu_chinh.py` in bài chấm này cho cảnh chưa có đáp án.
- **Vấn đề:** video của nhóm chưa có đáp án. Nếu chỉ cố giảm số tên thì dễ "ăn gian": gộp nhầm nhiều người làm một cũng giảm số tên.
- **Quyết định:** chấm cùng lúc nhiều chỉ số kéo nhau:
  - số ID (ít là tốt);
  - độ phủ người: khung cao đúng cỡ người theo hiệu chỉnh camera mà có track bám (cao là tốt);
  - track ma (thấp là tốt);
  - cú nhảy: track dời tâm hơn 0,5 lần chiều cao khung giữa hai frame, dấu hiệu tráo người (thấp là tốt);
  - cỡ hợp lý.

  Mỗi cảnh có `camera.json` ghi file hiệu chỉnh và số camera (do `tools/epfl_homography.py` ghi).
- **Cách dùng khi cải thiện:** chỉnh trên cặp c0+c1, kiểm tra lại trên cặp c2+c3. Một thay đổi chỉ được giữ khi số ID giảm mà độ phủ không giảm, track ma và cú nhảy không tăng, và video debug không có lỗi mới.
- **Giới hạn:** đây chỉ là thước đo thay thế. Điểm thật (MOTA, IDF1) cần nhóm khoanh đáp án.
- **Mốc:** `outputs/hieu_chinh/00_moc_khoi_dong_nhanh/`.

  | Cảnh / camera | Số ID | Độ phủ | Track ma | Cú nhảy |
  |---|---|---|---|---|
  | c0+c1 A / B | 36 / 16 | 0,91 / 0,93 | 0,03 / 0,02 | 4 / 5 |
  | c2+c3 A / B | 55 / 81 | 0,89 / 0,87 | 0,05 / 0,07 | 3 / 3 |

## QĐ-35: Kiểm tra ghép hai camera bằng vị trí sàn
- **Trạng thái:** đã làm (2026-11-23), `src/evaluation/khop_hai_camera.py`. `tools/cham_khong_dap_an.py` và `tools/hieu_chinh.py` in kết quả cho cảnh có `camera.json`.
- **Vấn đề:** bài chấm QĐ-34 chỉ chấm từng camera. Bước ghép người giữa hai camera (bước G) chưa được kiểm tra gì, vì chưa có `gt_reid.csv`.
- **Quyết định:** cùng một người ở cùng một frame thì điểm chân ở hai camera phải rơi vào cùng một chỗ trên bản đồ sàn EPFL. Với mỗi cặp track được gán cùng global_id, lấy trung vị d của khoảng cách giữa hai điểm chân trên bản đồ sàn, ở các frame cả hai cùng có mặt. Chỉ tính frame mà track ở trạng thái confirmed hoặc static, và chân không bị cắt ở mép ảnh. Mỗi cặp được xếp loại:
  - **khớp:** có ít nhất 10 frame chung và d ≤ 40 đơn vị (khoảng 0,75 m);
  - **lệch:** có ít nhất 10 frame chung và d > 40, gần như chắc chắn ghép nhầm;
  - **không kiểm được:** quá ít frame chung.

  Đếm thêm **cặp hình học**: cặp track có ít nhất 25 frame chung (1 giây) với d ≤ 40, tức gần như chắc chắn cùng một người. Sau đó xem có bao nhiêu cặp hình học được gán cùng global_id.
- **Thang đo:** file EPFL không ghi đơn vị. Nhóm suy ra hai cách, cho kết quả khớp nhau:
  - dựng lại ma trận camera từ hai mặt phẳng (sàn, và đầu cao 1,75 m) của camera 0 và 1, rồi chọn thang đo sao cho tiêu cự ngang bằng tiêu cự dọc: 1,8–1,9 cm một đơn vị;
  - bề rộng người đo trên sàn có trung vị khoảng 30 đơn vị, tức khoảng 0,55 m, hợp với người thật.
- **Giới hạn:**
  - Kiểm tra này chỉ độc lập với biến thể `ngoai_hinh`. Biến thể `ngoai_hinh_san` đã dùng chính vị trí sàn để ghép, nên nó được điểm cao hơn là đương nhiên.
  - Đây là kiểm tra chéo bằng hình học camera do EPFL đo, không phải đáp án.
  - Các ngưỡng là định nghĩa của thước đo, nên để cố định trong code, không đưa vào config.
- **Mốc** (`outputs/hieu_chinh/00_moc_khoi_dong_nhanh/`):

  | Cảnh | Biến thể | Ghép | Khớp | Lệch | Không kiểm được | Cặp hình học được ghép |
  |---|---|---|---|---|---|---|
  | c0+c1 | ngoai_hinh | 14 | 0 | 5 | 9 | 0 / 15 |
  | c0+c1 | ngoai_hinh_san | 15 | 3 | 2 | 10 | 3 / 15 |
  | c2+c3 | ngoai_hinh | 21 | 3 | 5 | 13 | 2 / 27 |
  | c2+c3 | ngoai_hinh_san | 22 | 6 | 2 | 14 | 4 / 27 |

  Hiện ghép bằng ngoại hình gần như ngẫu nhiên, vì hai lý do:
  - một người bị tách thành nhiều track, mà mỗi track chỉ được ghép với đúng một track ở camera kia;
  - ở ảnh 360×288, keypoint và màu áo phân biệt người kém.

  Đây là việc của vòng cải thiện sau.

## QĐ-36: Tên file tiếng Việt không dấu và cấu trúc thư mục mới
- **Trạng thái:** đã chốt (2026-11-28), nhóm chọn.
- **Bối cảnh:** tên file lẫn tiếng Anh và tiếng Việt (`system_eval.py` cạnh `khop_hai_camera.py`, `run_reid.py` cạnh `tao_canh.py`). Vài file làm quá nhiều việc: bộ bám người 307 dòng, `metrics.py` 249 dòng, `run.py` chứa cả logic nhận dạng lại. Một số hàm bị viết lặp lại 4–6 lần (tâm box, chạm mép ảnh, đọc video, danh sách trạng thái track).
- **Quyết định:**
  - Mọi file trong `src/`, `tools/`, `tests/` đổi sang tên tiếng Việt không dấu; tên hàm, biến trong code vẫn là tiếng Anh. Thư mục khung (`src/ tools/ tests/ docs/ data/ outputs/`) và các file `config.yaml`, `README.md`, `requirements.txt` giữ tên. Tên riêng (Kalman, Hungarian, Kruskal, EPFL, track, tracklet) được giữ trong tên tiếng Việt. Tránh chữ mơ hồ khi bỏ dấu: `mau_sac` (màu), không dùng `mau`.
  - `src/` chia theo bước: `chung/` (dùng chung), `san/` (bản đồ sàn), `tim_nguoi/` (bước C), `bam_nguoi/` (bước D), `dac_trung/` (bước F), `danh_tinh/` (ID chung, bước G), `cham_diem/`, `he_thong/` (luồng chạy), `hien_thi/` (vẽ). `run.py` thành `chay.py`. `tools/` thành package, mọi công cụ chạy bằng `python -m tools.<tên>`.
  - Các hàm lặp được gom vào `src/chung/` (`hop.py`, `video.py`, `trang_thai.py`, `tep_csv.py`, `cau_hinh.py`). Bộ bám người tách thành `bo_bam.py` (thứ tự các bước) + `lien_ket.py`, `vong_doi.py`, `sinh_track.py`, `khuon_mau.py`.
  - Code cũ `legacy/` đóng băng: chỉ thêm `legacy/utils.py` (bản sao cố định của `iter_video`, `iou`) và sửa 4 dòng import; `trace_tracking.py` chuyển vào `legacy/`.
  - Các mục QĐ cũ trong file này giữ đường dẫn cũ vì là lịch sử. Bảng đổi tên ở [README.md](README.md) của docs.
- **Cách kiểm:** trước khi sửa, chạy hệ thống cũ hai lần (kết quả giống hệt nhau, nên so được bằng mã băm). Sau mỗi bước sắp xếp, chạy đủ 3915 frame trên cả hai cảnh: `tracks.csv`, `detections.csv`, `tracks_linked.csv`, `global_ids_*.csv`, `summary.json` trùng từng byte với mốc (`python -m tools.so_khop_moc`). Bộ bám người tách xong còn được chạy song song với bản cũ trên cùng frame, so toàn bộ trạng thái track sau từng frame, ở 5 cấu hình công tắc: không lệch frame nào.
- **Ghi chú:** giới hạn khoảng 200 dòng mỗi file và "mọi ngưỡng nằm trong config" là quy ước nên theo, không phải luật cứng (nhóm đính chính 2026-11-28). Luật cứng chỉ có hai: không học máy, chỉ video thật.

## QĐ-37: Vị trí chân trên sàn là manh mối chính để giữ ID chung
- **Trạng thái:** đã chốt (2026-11-28), nhóm chọn. Thay câu "homography là thông tin hình học **bổ trợ**" ở QĐ-02.
- **Bối cảnh:** QĐ-35 đo được: chỉ dùng ngoại hình (màu áo, keypoint) thì ghép giữa hai camera gần như đoán mò (c0+c1: 0 trên 5 cặp kiểm được là đúng). Ảnh 360×288 cho rất ít keypoint (6–9 cặp khớp cho cùng một người), màu áo của nhiều người gần nhau (đồ tối). Trong khi đó, hiệu chỉnh camera EPFL cho mỗi camera một bảng chiếu ảnh → sàn, và chân của cùng một người nhìn từ hai camera rơi vào cùng một chỗ.
- **Quyết định:** bước gán ID chung (cả hai chế độ, QĐ-38) dùng vị trí chân trên bản đồ sàn (mét) làm manh mối chính, màu áo/quần là manh mối phụ. Chi phí ghép (`src/danh_tinh/chi_phi.py`):
  - bán kính với tới R(gap) = min(r0 + v_max·gap/fps, R_max): sau gap frame không thấy, người đó chỉ có thể ở trong vòng tròn này;
  - chi phí sàn = d / R (cấm nếu d > R); chi phí màu = 1 − độ giống màu (cấm nếu quá khác);
  - gộp = (w_sàn·sàn + w_màu·màu) / (w_sàn + w_màu), mặc định 0,7 / 0,3. Khi mất dấu lâu, R lớn nên vị trí phân biệt kém đi và màu tự có trọng lượng hơn.
  - Chỉ tin điểm chân khi track đã xác nhận, không dính người khác, không chạm mép dưới/trái/phải ảnh, và cao 0,7–1,4 lần chiều cao người mong đợi (`src/san/diem_chan.py`).
- **Vẫn giữ báo cáo tách riêng (QĐ-02):** mỗi lần chạy ra hai biến thể, `ngoai_hinh_san` (sàn là chính) và `ngoai_hinh` (chỉ ngoại hình). Kiểm tra QĐ-35 chỉ độc lập với biến thể `ngoai_hinh`.
- **Giới hạn:** cần bản đồ sàn bằng mét (`camera.json` + file hiệu chỉnh). Thang 0,0185 m mỗi đơn vị EPFL là ước lượng của QĐ-35, nên để trong config (`floor_map.epfl_metres_per_unit`). Sàn không phẳng, chân bị che lâu, hai người đứng sát nhau vẫn có thể làm sai.

## QĐ-38: Hai chế độ gán ID chung, dùng chung một lượt bám người
- **Trạng thái:** đã chốt (2026-11-28), nhóm chọn.
- **Bối cảnh:** ý tưởng của nhóm: camera A bám một người, người đó đi sang vùng của camera B (hoặc bị che, hoặc ra rồi vào lại) thì vẫn giữ đúng ID, không bị mất. Trước đây mỗi camera chạy riêng, sau đó ghép một-một giữa hai danh sách track (`ghep_mot_mot.py`), nên một người bị tách thành nhiều track thì phần lớn các mảnh nhận −1.
- **Quyết định:** làm hai chế độ, nhóm so sánh cả hai:
  - **trực tuyến** (`truc_tuyen`): các camera chạy song song từng frame (`src/he_thong/dong_bo.py`); ở frame t, bộ quản lý ID chung chỉ dùng các frame ≤ t để gán ngay;
  - **ngoại tuyến** (`ngoai_tuyen`): chạy hết video rồi mới gán, được nhìn cả trước lẫn sau; giữ bước nối tracklet (QĐ-23).
  - Bước gán ID không tác động ngược lại vào bộ bám, nên một lượt tìm người + bám người cho kết quả của cả hai chế độ (`system.mode: ca_hai`, mặc định). `tracks.csv` và `detections.csv` vẫn giống hệt trước.
  - Hỗ trợ tối đa 4 camera (`cam_a` … `cam_d`), ghép theo mọi cặp camera.
- **Kết quả ghi ra:** `outputs/he_thong/<cảnh>/<chế độ>/danh_tinh_<biến thể>.csv` (ID chung theo từng frame), `global_ids_<biến thể>.csv` (cho phép nhiều track cùng một ID chung), `cam_x/tracks_<biến thể>.csv`; `danh_tinh.json` đếm số người. Video kiểm tra: `python -m tools.video_danh_tinh`.
- **Giới hạn:** chế độ trực tuyến vẫn "nhìn trước" 1500 frame đầu một lần để ước lượng chiều cao người (QĐ-26); đây là bước khởi động cho mỗi camera, giống hiệu chỉnh camera trước khi chạy thật.

## QĐ-39: Gộp ngoại tuyến bằng Kruskal + union-find, có ràng buộc "không thể cùng người"
- **Trạng thái:** đã chốt và đã gộp vào nhánh `danh-tinh` (2026-11-29). Chi tiết: [17_ngoai_tuyen.md](17_ngoai_tuyen.md).
- **Bối cảnh:** ghép một-một hai danh sách track (`ghep_mot_mot.py`) làm phần lớn mảnh của một người bị tách thành nhiều track nhận −1 (QĐ-38). Chế độ ngoại tuyến được nhìn cả trước lẫn sau, nên có thể gộp nhiều đoạn thành một người.
- **Quyết định:**
  - Mỗi tracklet (đoạn track của một camera) là một đỉnh. Cạnh "cùng lúc" (hai camera cùng thấy chân ở cùng chỗ) và cạnh "nối tiếp" (đoạn sau bắt đầu khi đoạn trước vừa hết, chân trong bán kính với tới), chi phí theo QĐ-37.
  - Cặp cấm (cannot-link): cùng camera mà có mặt chung quá `max_overlap_frames` frame; hai camera cùng thấy mà chân lệch hơn `covis_conflict_m`.
  - Gộp tham lam kiểu Kruskal: duyệt cạnh từ rẻ đến đắt, dừng khi chi phí > `max_cost`, bỏ cạnh nếu hai đầu đã cùng nhóm hoặc vướng cặp cấm. Nhóm quản lý bằng union-find có tập cấm.
  - Nút giới hạn số người `system.max_people` (−1 = tắt): ép gộp bằng cạnh nới lỏng; nhóm quá ngắn (`identity_offline.min_person_frames`) nhận −1.
- **Phương án đã loại:** k-means (là học máy, bị cấm); Hungarian một lượt (chỉ ghép một-một, không gộp được nhiều mảnh).
- **Không phải học máy:** không có tâm cụm, không ước lượng tham số từ dữ liệu; ngưỡng do nhóm đặt.
- **Giới hạn:** tham lam không sửa lại nhóm đã gộp (gộp sai ở đầu kéo theo cả chuỗi); cạnh nối xa có thể rẻ hơn cạnh nối gần vì R lớn; biến thể chỉ ngoại hình dễ gộp người mặc giống nhau; `max_people` có thể ép track ma vào người thật.
- **Mốc:** dùng chung số của QĐ-44 (phần bám người giống mốc 100%; bất biến ID chung đạt mọi tổ hợp; `system.max_people = 4` cho đúng 4 người; EPFL `ngoai_hinh_san` bắt được 11/40 cặp hình học).

## QĐ-40: Luật gán trực tuyến và nút giới hạn số người
- **Trạng thái:** đã chốt và đã gộp vào nhánh `danh-tinh` (2026-11-29). Chi tiết: [18_truc_tuyen.md](18_truc_tuyen.md).
- **Bối cảnh:** chế độ trực tuyến (QĐ-38) phải quyết ngay từng frame, chỉ dùng frame ≤ t, mà vẫn giữ một ID cho một người qua che khuất và qua các camera.
- **Quyết định:** `IdentityManager` chạy 7 bước mỗi frame: nhả track đã mất; Kalman trên sàn dự đoán; gắn chặt (track đã gắn giữ ID, không xét lại); luật tách (hai track cùng người mà chân lệch quá `split_distance_m` liên tục `split_frames` frame thì nhả track gắn sau); ghép bằng Hungarian giữa track đủ bằng chứng và người chưa có track ở camera đó; chờ quá `max_wait_frames` thì tạo người mới; ghi. Khi đã đủ `system.max_people` thì không tạo người mới mà ép vào người có chi phí nới lỏng nhỏ nhất, hoặc giữ −1.
- **Phương án đã loại:** xét lại mọi gắn kết mỗi frame (ID nhảy qua lại).
- **Giới hạn:** gắn nhầm ban đầu chỉ được sửa khi có hai camera cùng thấy; hai người đứng gần hơn `base_radius_m` hoặc mất dấu lâu thì chỉ còn màu; `max_people` mặc định −1 vì có thể ép track ma vào người thật.
- **Mốc:** dùng chung số của QĐ-44 (phần bám người giống mốc 100%; bất biến ID chung đạt mọi tổ hợp; `system.max_people = 4` cho đúng 4 người; EPFL `ngoai_hinh_san` bắt được 17/40 cặp hình học).

## QĐ-41: Bù phơi sáng / cân bằng trắng từng kênh trước mô hình nền
- **Trạng thái:** đã chốt và đã gộp (2026-11-29). `src/tim_nguoi/bu_phoi_sang.py`, khối `detection.exposure`. Chi tiết: [19_bu_phoi_sang.md](19_bu_phoi_sang.md). **Quyết định của người dùng: bật `gain` cho mọi cảnh, ghi rõ giới hạn.**
- **Bối cảnh:** camera tự chỉnh phơi sáng (AE) và cân bằng trắng (AWB) của cả khung hình. Cảnh không đổi mà mọi pixel đổi, MOG2 coi 20–79% khung là foreground, bộ bám sinh hàng trăm ID giả ("bão ID", QĐ-45).
- **Quyết định:** trước khi đưa frame vào mô hình nền, đo hệ số sáng từng kênh rồi bù:
  - `g_c = trung vị_{p∈S} I_c(p) / B_c(p)`, với B là ảnh nền của MOG2 và S là lưới mẫu nằm ngoài vùng có người;
  - áp bằng `cv2.LUT`; không bù trong giai đoạn khởi động (`mog2_warmup_frames`);
  - vùng chết `dead_band = 0,02`: mọi kênh |g − 1| nhỏ hơn mức này thì để nguyên frame;
  - `skip_uniform_darkening`: cả ảnh tối đi đều thì không bù, vì khử bóng của MOG2 tự lo (MEVA cam_c giây 131: bù làm foreground 3,3% → 6,6%);
  - mặc định `mode: gain`; `lut` (đường cong tông) là tùy chọn: tốt hơn ở MEVA nhưng làm EPFL c2_c3 xấu (`so_id` 55 → 71).
- **Phương án đã thử và loại:** vùng chết 0,05 (video thật xấu hẳn, MEVA cam_a 64 ID); `lut` làm mặc định.
- **Số đo** (gộp chung các agent A, C, D):

  | Cảnh | Trước | Sau |
  |---|---|---|
  | hành lang cam_a: `so_id` | 31 | 14 |
  | hành lang cam_a: `phu_nguoi` | 0,795 | 0,873 |
  | hành lang cam_a: `track_ma` | 0,044 | 0,024 |
  | hành lang cam_b: `so_id` | 35 | 22 |
  | hành lang cam_b: `phu_nguoi` | 0,750 | 0,783 |
  | MEVA cam_a: `so_id` | 26 | 20 |
  | MEVA cam_b: `so_id` | 91 | 58 |
  | foreground đỉnh hành lang | 79% | 8% |

- **Giới hạn** (xem lại ở đợt 2):
  - EPFL c0_c1 cam_b `so_id` 16 → 19 (dung sai +2);
  - EPFL c2_c3 cam_a `phu_nguoi` giảm 0,013 (dung sai −0,01) và `nhay` 3 → 6 (dung sai +1);
  - kiểm sàn của đường cũ (`goc`) ít cặp khớp hơn (3 → 2, 6 → 2; số nhỏ);
  - EPFL không còn giống mốc từng byte, vì camera EPFL cũng tự chỉnh sáng (|g − 1| tới 0,07–0,20);
  - chưa xử lý ánh sáng cục bộ (nắng qua cửa MEVA cam_b).
- **Không phải học máy:** chỉ là tỉ số độ sáng và trung vị; hệ số tính lại ở từng frame, không học gì từ dữ liệu.

## QĐ-42: Thu nhỏ khung một lần ở đầu vào (độ phân giải xử lý)
- **Trạng thái:** đã chốt và đã gộp (2026-11-29), `processing.max_width: 640`, `processing.interpolation: area`. Chi tiết: [20_co_xu_ly.md](20_co_xu_ly.md).
- **Bối cảnh:** khoảng 25 ngưỡng pixel (`min_area`, `max_area`, kernel hình thái, `exclude_margin_px`, `height_model.bin_px`...) được hiệu chỉnh ở thang EPFL 360×288. Video tự quay `hanh_lang_tu_quay/cam_a` là 1280×720: người đứng gần vượt `max_area` nên bị bỏ, nhiễu nén nhỏ lọt qua `min_area`.
- **Quyết định:** thu nhỏ khung một lần ở đầu vào (`s = min(1, max_width / W)`, `cv2.INTER_AREA`) thay vì nhân từng ngưỡng với s hoặc s².
- **Lý do:**
  - mọi ngưỡng đã hiệu chỉnh giữ nguyên nghĩa ở thang EPFL;
  - nhanh hơn khoảng 4 lần ở 1280×720;
  - INTER_AREA làm mịn nhiễu nén.
- **Tọa độ:** box, mô hình chiều cao, `image_size` và ảnh debug đều trả về tọa độ GỐC. Detector và tracker giữ mô hình chiều cao ở tọa độ xử lý.
- **Kết quả:**
  - EPFL, MEVA và `hanh_lang` cam_b có s = 1 nên kết quả giữ nguyên từng byte (đã kiểm);
  - `hanh_lang` cam_a: `so_id` 132 → 31, `phu_nguoi` 0,573 → 0,795, `track_ma` 0,167 → 0,044; mô hình chiều cao được chấp nhận (lệch 0,067, mốc bị loại ở 0,20).
- **Giới hạn:** người rất xa vốn nhỏ thì còn ít pixel hơn sau khi thu nhỏ; camera có cỡ lẻ thì s_x và s_y hơi khác nhau (dùng hai hệ số riêng). Không phải học máy: chỉ là nội suy ảnh.

## QĐ-43: Sinh track bền vững (khung bão, track đứng yên, bảng chiều cao dự phòng)
- **Trạng thái:** đã chốt và đã gộp (2026-11-29). `src/bam_nguoi/{sinh_track,vong_doi,bo_bam}.py`, `src/tim_nguoi/{chieu_cao,bang_chieu_cao}.py`, `ConstantVelocityKalman.stop()`. Chi tiết: [21_sinh_track_ben_vung.md](21_sinh_track_ben_vung.md).
- **Bối cảnh:** khi nhiễu toàn khung (QĐ-41, QĐ-45) hay người đứng yên lâu, bộ bám sinh track giả hoặc để box của track `static` trôi ra khỏi khung theo vận tốc cũ.
- **Quyết định:**
  - **Khung bão:** frame có tỉ lệ foreground > `people_tracker.birth_max_foreground_share` (0,3) thì không sinh track mới; track đang có vẫn cập nhật bình thường.
  - **Track đứng yên:** khi track `static` quá `static_stop_after_frames` (5) frame thì đặt vận tốc Kalman về 0 (`ConstantVelocityKalman.stop()`); track `static` có dưới `static_min_visible_fraction` (85%) box nằm trong ảnh thì kết thúc.
  - `tentative_max_misses` = 0 (giữ tắt): đã thử 1–2 thì tăng ID và track ma.
  - **Bảng chiều cao dự phòng** (`bang_chieu_cao.py`): dùng phân vị và nội suy tuyến tính khi không có đường thẳng chiều cao. Đã có code nhưng **CHƯA nối vào hệ thống** (để đợt 2).
- **Số đo** (agent C riêng):
  - EPFL nằm trong dung sai QĐ-34;
  - box track `static` lệch khỏi khung > 30 px: MEVA cam_b 434 → 0, hành lang cam_a 135 → 5;
  - hành lang `phu_nguoi` cả video giảm 0,015, nhưng trên frame yên giữ nguyên (0,845 = 0,845): phần giảm chỉ ở giây bão (box giả).
- **Giới hạn:** ngưỡng 0,3 là hiệu chỉnh tay, người đứng rất đông trong khung nhỏ có thể bị tính là bão; người thật bước vào đúng lúc khung bão chậm có ID. Không phải học máy: chỉ là tỉ lệ, đếm frame, phân vị.

## QĐ-44: Nối hai chế độ ID chung vào `chay.py`
- **Trạng thái:** đã chốt và đã gộp (2026-11-29). Chi tiết: [12_he_thong.md](12_he_thong.md), [17](17_ngoai_tuyen.md), [18](18_truc_tuyen.md).
- **Quyết định:**
  - `chay.py --che-do truc_tuyen|ngoai_tuyen|ca_hai|goc`: `goc` là đường cũ ghép một-một cam_a ↔ cam_b, giữ để so sánh;
  - kết quả mỗi chế độ nằm trong `truc_tuyen/`, `ngoai_tuyen/`; thêm `danh_tinh.json` (số liệu ID chung, không có thời gian) và `thoi_gian.json` (thời gian từng bước, riêng ra để các file khác so từng byte được);
  - cam_c cũng có ID chung; `tile()` ghép được các camera khác cỡ; `video_danh_tinh` bỏ khung bản đồ sàn khi không có vị trí sàn.
- **Số đo:**
  - phần bám người giống mốc 100% (bước ID chung không tác động ngược vào bộ bám), chạy lại cho kết quả giống hệt;
  - bất biến ID chung đạt ở mọi tổ hợp; `max_people = 4` cho đúng 4 người;
  - EPFL `ngoai_hinh_san`: bắt được 17/40 cặp hình học (trực tuyến), 11/40 (ngoại tuyến);
  - thời gian chế độ ngoại tuyến: 140–190 s mỗi cảnh.
- **Giới hạn:**
  - còn 7–13 cặp lệch trên sàn (đích đợt 3: khớp ≥ 0,6 / ≥ 0,8; lệch ≤ 2);
  - biến thể `ngoai_hinh` lệch gấp 3–6 lần số khớp (QĐ-35);
  - chế độ trực tuyến có track mang nhiều ID chung (`track_nhieu_gid`), vì gán theo từng frame.

## QĐ-45: Thước đo độ bền theo từng giây ("bão ID")
- **Trạng thái:** đã chốt (2026-11-29), đã gộp. `src/cham_diem/do_ben.py`, `tools/chan_doan_do_ben.py`, cột `--do-ben` của `tools/hieu_chinh.py`. Chi tiết: [22_do_ben.md](22_do_ben.md).
- **Bối cảnh:** video tự quay có nhiễu toàn khung kéo dài vài giây (đổi cân bằng trắng hoặc phơi sáng). MOG2 coi 60–78% khung là foreground, bộ bám sinh hàng trăm ID ("bão ID"; hành lang cam_a có 155 ID mới trong một giây). Bài chấm QĐ-34 chỉ cho một con số cả video nên không thấy bão.
- **Quyết định:** thêm thước đo độ bền cắt theo từng giây, chạy đúng pipeline thật. Các số đo: `fg_p99_giay`, `so_giay_bao`, `cua_so_bao`, `id_moi_max_giay`, `id_xac_nhan_moi_max_giay`, `so_id_tho`, hệ số sáng B/G/R, `dong_y_luc_yen`.
- **Ngưỡng đo là hằng trong code, không đưa vào config** (như QĐ-34/35, để không ai chỉnh thước cho đẹp số): `BURST_FG = 0,2`, `CALM_IOU = 0,5`, `CALM_MARGIN_S = 1`.
- **Cổng của thước:** đỉnh foreground theo giây ≥ 0,6 và `cua_so_bao` phải phủ đúng giây bão.
- **Mốc (commit cc98b07):**
  - hành lang cam_a: bão giây 26–29, đỉnh 0,78; cam_b: giây 44–45, đỉnh 0,78;
  - meva cam_b: tối đa 47 ID mới mỗi giây;
  - ID thô: hành lang 860 / 180, meva 110 / 668 / 150;
  - thêm: EPFL c2_c3 cam_a cũng có bão phơi sáng ở frame 803–855 (foreground 0,66), do người áo đen đi sát camera.
- **Giới hạn:** nhiễu cục bộ nhỏ (< 0,2) không tính là bão; cảnh đông người có foreground cao thật thì phải đối chiếu hệ số sáng. Không phải học máy: chỉ đếm, trung vị, phân vị và ghép Hungarian.

### QĐ-43 bổ sung (2026-11-30): bậc thang ước lượng chiều cao
- **Quyết định:** cửa sinh track chọn mô hình chiều cao theo bậc, thử từ trên xuống: (1) đường thẳng từ box thô; (2) đường thẳng từ box đã làm sạch (bỏ frame bão, box sát mép, box "kẹt trần" diện tích; dùng `max_residual` 0,15); (3) bảng chiều cao dự phòng theo dải y_chân (`bang_chieu_cao.py`, phân vị + nội suy); (4) không có mô hình. Bậc dùng được ghi ở `height_tier.json`. Thêm khóa `people_tracker.new_track_max_inside_ratio` (1,01 = tắt).
- **Vì sao thô trước làm sạch:** làm sạch cho EPFL làm đường tệ đi (độ lệch 0,018 → 0,091), nên chỉ làm sạch khi đường thô bị loại.
- **Số đo:** EPFL, hành lang, MEVA cam_a: bậc thô, kết quả giống từng byte; MEVA cam_b: bậc sạch, ID thô 431 → 136, sau nối 58 → 35, `track_ma` 0,102 → 0,063, `phu_nguoi` -0,015 (kiểm mắt: box ma ở lan can); MEVA cam_c: bảng dự phòng, giống HEAD.
- **Giới hạn:** ID mới mỗi giây còn MEVA cam_b 18, hành lang cam_b 14 (đích ≤ 6): mảnh "độc lập ngắn" và "thay track vừa mất". Giữ khung bão 0,3 (0,2: `phu_nguoi` -0,025; 0,15: -0,047). `new_track_max_inside_ratio` 0,85 làm hành lang cam_b tăng 3 ID nên để tắt. Không phải học máy: phân vị, hồi quy đường thẳng, nội suy.

### QĐ-45 bổ sung (2026-11-30): kiểm lượt chuyển camera bằng mắt
- **Quyết định:** `python -m tools.danh_sach_chuyen_camera` lấy mẫu rải đều các lượt một người rời camera này và hiện ở camera kia (`noi_tiep`), cắt clip cạnh nhau; người xem điền cột `danh_gia` = `dung` / `sai` / `khong_ro`, rồi `--doc-danh-gia` tính tỉ lệ đúng. Hằng trong code: `MAX_GAP_S` 10 s, `MERGE_GAP_S` 1 s. Đọc video tuần tự (không tua, vì tua mp4 lệch vài frame). `khoanh_dap_an` nay gõ ID nhiều chữ số rồi Enter.
- **Giới hạn:** kiểm bằng mắt không tuyệt đối khách quan (mẫu rải đều, không chọn tay; nên ≥ 2 người xem); không đo được lượt bỏ sót. MEVA bản HEAD chỉ có 13 lượt `noi_tiep` mỗi chế độ (dưới mốc 15).

### QĐ-46: Lọc ánh sáng cục bộ (nắng qua cửa, đèn hắt)
- **Trạng thái:** đã gộp (f9f96b2), **BẬT mặc định theo lựa chọn của người dùng 2026-11-30** (`detection.local_light.enabled: true`). Chi tiết: [19](19_bu_phoi_sang.md).
- **Bối cảnh:** hệ số bù cả ảnh (QĐ-41) không xử lý được một vùng sáng lên (MEVA cam_b: nắng qua cửa mở, tường hắt sáng): p99 foreground theo giây 0,299, 10 giây bão.
- **Quyết định:** pixel foreground sáng lên vừa phải (r = I/B trong [1,02; 2,5]) mà giữ vân (NCC ≥ 0,85; nền phẳng dùng luật r mượt σ_r/μ_r < 0,10) và giữ sắc độ (lệch ≤ 0,05) thì trả về nền. Thêm `exposure.uniform_darkening_spread` 0,02 và `mog2_var_min` 4,0.
- **Số đo:** MEVA cam_b p99 0,299 → 0,146, giây bão 10 → 0, `so_id` 58 → 33, `track_ma` 0,111 → 0,055; hành lang cam_b ID thô 89 → 38; `phu_nguoi` MEVA không giảm.
- **Giới hạn:** EPFL c0_c1 cam_a `so_id` 34 → 37, vượt dung sai +2 của QĐ-34 đúng 1 ID (người dùng chấp nhận; `brighten_min` 0,03 và `smooth_max` 0,05 vẫn 37); các chỉ số EPFL khác trong dung sai. Khung cửa cháy sáng và người bước vào là thay đổi thật nên vẫn là foreground; ~47 ms/frame khi nhiều foreground. Đã thử và loại: NCC thuần (chỉ lọc ~1%), `mog2_var_min` 9–25, `uniform_darkening_spread` 0,05–1,0. Không phải học máy: tương quan chéo chuẩn hóa và tỉ số.

### QĐ-47: ID chung đợt 2
- **Trạng thái:** đã gộp (cd7f151). Chi tiết: [17](17_ngoai_tuyen.md), [18](18_truc_tuyen.md).
- **Nguyên nhân bắt thiếu cặp:** cạnh nối tiếp yếu được Kruskal gộp trước cạnh cùng lúc, tạo nhóm 19–26 tracklet lẫn người.
- **Quyết định:** (a) `identity.covis_cost_scale` 0,01 để cạnh cùng lúc gộp trước; (b) `covis_min_frames` 10 → 5 (đổi giá trị đã hiệu chỉnh); (c) chân lấy lỏng cho cặp cấm; (d) `identity.appearance_max_cost` 0,6 cho biến thể `ngoai_hinh`; (e) `bo_tri_camera.json` khai camera nào chung khung (MEVA: cam_c không chung; người dùng xác nhận); (f) `identity_online.covis_first` và `identity.gray_world_per_frame` (false); (g) `chay.py --tu-ket-qua <thư mục>` chạy lại riêng bước ID chung (~1 phút), kết quả giống hệt chạy đầy đủ.
- **Số đo** (kiểm sàn QĐ-35, biến thể `ngoai_hinh_san`, KHÔNG độc lập vì ID chung cũng dùng chân trên sàn): ngoại tuyến c0_c1 khớp 11/40 lệch 6 → 33/40 lệch 1; c2_c3 6/37 lệch 9 → 31/37 lệch 3; trực tuyến c0_c1 24 → 26/40 lệch 6 → 7; c2_c3 16 → 30/37 lệch 6 → 7. `ngoai_hinh` (độc lập): ngoại tuyến c0_c1 7/40 lệch 34 → 25; c2_c3 8/37 lệch 24 → 16.
- **Giới hạn:** lệch ≤ 2 chưa đạt ở chế độ trực tuyến (7 cả hai cảnh) và ngoại tuyến c2_c3 (3); `ngoai_hinh` vẫn gần như đoán; trực tuyến c0_c1 `track_nhieu_gid` 14 → 19. Không phải học máy: Kruskal, union-find, khoảng cách trên sàn.

### QĐ-48: Bỏ cam_c khỏi cảnh MEVA
- **Quyết định (người dùng, 2026-11-30):** cảnh `meva_truong_hoc` chỉ còn cam_a (G420) và cam_b (G419). Cam_c (G423, hành lang) bỏ vì người chỉ cao 20–30 px, không kiểm bằng mắt được và không chung khung với hai camera kia. Bản sao giống hệt giữ ở `data/goc/meva_truong_hoc/xu_ly/G423_640.mp4`. `bo_tri_camera.json` giữ (code bỏ qua cặp có camera vắng). Bỏ mọi chỉ tiêu riêng của cam_c.
- **Giới hạn:** hết dữ liệu cho trường hợp "camera không chung khung"; chỉ tiêu cam_c trong bảng cổng cũ không còn ý nghĩa.

- **Số đo cuối đợt 3 (2026-11-30, local_light bật):** ID mới mỗi giây MEVA cam_b 34 → 15, ID xác nhận 5 (đích ≤ 6 và ≤ 2: chưa đạt); MEVA cam_b ID sau nối 33; fg p99 0,146.
