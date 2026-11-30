# Hỏi đáp chuẩn bị bảo vệ

> Đây là bản khởi đầu. Nội dung lấy từ XLA mục 5 và mục 2.13, cộng thêm các câu về thiết kế mới trong [de_xuat_phuong_an.md](de_xuat_phuong_an.md). Mỗi module làm xong sẽ bổ sung câu hỏi vào đây.
> Gặp từ khó thì tra [tu_dien_thuat_ngu.md](tu_dien_thuat_ngu.md).
> **Cách ôn:** che phần trả lời, tự nói câu trả lời thành lời, rồi so lại. Câu nào chưa nói trôi chảy thì đánh dấu để ôn tiếp.
> Các câu thuộc phần chưa cài (đánh dấu *chưa cài*) chỉ dùng được sau khi module đó xong.

## Ràng buộc "không ML"

**Đồ án có dùng học máy không?**
Đồ án không dùng mô hình học máy nào được huấn luyện: không YOLO, không mạng nơ-ron, không bộ phân loại. Mỗi bước thuộc một trong bốn loại:
- Xử lý ảnh: trừ nền, morphology, connected components, histogram.
- Ước lượng: Kalman, Lucas-Kanade.
- Tối ưu tổ hợp: Hungarian.
- Đặc trưng thiết kế sẵn: SIFT, ORB.

Không có tập huấn luyện, và không có mô hình nào được "fit" từ dữ liệu. Riêng MOG2 thì cần trả lời cẩn thận hơn (xem câu tiếp theo).

**MOG2 có phải học máy không?**
Không nên trả lời đơn giản là "có" hay "không". Nên trả lời theo các ý sau:
- MOG2 là mô hình nền hỗn hợp Gaussian thích nghi. Với mỗi pixel, nó giữ vài phân bố Gaussian mô tả những giá trị nền hay gặp, và cập nhật dần các phân bố đó qua từng frame.
- MOG2 chỉ phát hiện **foreground** (vùng khác nền), không biết pixel nào là người. Việc xác định người nằm ở các bước sau: lọc hình dạng rồi tracking.
- Việc cập nhật là ước lượng thống kê trực tuyến theo công thức cố định, không có nhãn và không có tập huấn luyện. Có tài liệu xếp nó vào học không giám sát, nên đây là vùng xám.
- Thầy đã cho dùng (2026-11-21). Nhóm vẫn cài thêm trừ nền trung vị để so sánh, và chọn cách mặc định theo kết quả trên dev.

**Chọn trọng số w1, w2, w3 có phải là "train" không?**
Không. Nhóm quét lưới vài giá trị rồi chọn theo chỉ số trên tập hiệu chỉnh (dev), giống như chọn ngưỡng Canny. Không có mô hình nào được fit. Tập test được giữ riêng chỉ để đánh giá.

**`knnMatch` có phải thuật toán KNN không?**
Không. Hàm này chỉ tìm 2 descriptor gần nhất để áp dụng tỉ lệ Lowe. Không có huấn luyện và không phân lớp.

**ORB và FAST có dùng học máy không?**
Không.
- Tiêu chí góc của FAST là một phép thử đoạn (segment test) cố định. Cây quyết định trong bài báo gốc chỉ dùng để sắp thứ tự kiểm tra cho nhanh, và mô phỏng đúng tiêu chí đó.
- Các cặp điểm BRIEF của ORB do tác giả chọn một lần rồi cố định.

Đồ án không học gì từ dữ liệu.

**Kalman có phải học máy không?**
Không. Kalman là bộ ước lượng tuyến tính: nó kết hợp dự đoán theo mô hình chuyển động với phép đo, và trọng số phụ thuộc vào độ nhiễu của từng nguồn. Các ma trận `F`, `Q`, `R` do nhóm đặt trong config, không học từ dữ liệu. Thầy đã cho dùng Kalman; nhóm dùng `cv2.KalmanFilter`.

**Dùng hàm có sẵn của OpenCV thì làm sao chứng minh là hiểu?**
Thầy cho dùng thư viện. Nhóm chứng minh hiểu bằng ba cách:
- Tự đặt mọi tham số và ma trận, ví dụ `F`, `H`, `Q`, `R` của Kalman, hay ngưỡng ratio test.
- Giải thích được công thức bên trong từng hàm.
- Mỗi module có ảnh minh họa từng bước (`--explain`), cho thấy dữ liệu đi qua thuật toán như thế nào.

## Phát hiện (C)

**Trừ nền trung vị hoạt động thế nào?** *(chưa cài)*
- Với mỗi pixel, lấy trung vị theo thời gian trên vài giây cảnh trống. Kết quả là ảnh nền.
- Pixel nào khác nền quá ngưỡng T thì là foreground.
- Trung vị bền với nhiễu hơn trung bình: một người đi qua trong vài frame không làm lệch trung vị.

**Vì sao phải cập nhật nền có chọn lọc?** *(chưa cài)*
Ánh sáng thay đổi dần nên nền phải được cập nhật. Nhưng nếu cập nhật cả ảnh thì người đứng yên sẽ dần bị "nuốt" vào nền và biến mất. Vì vậy chỉ cập nhật ở những pixel **không thuộc** track đã xác nhận.

**Bóng người được xử lý thế nào?** *(chưa cài)*
Bóng làm pixel tối đi nhưng giữ gần nguyên màu. Trong không gian HSV, một pixel là bóng nếu thỏa cả hai điều kiện:
- Tỉ lệ độ sáng `V_frame/V_nền` nằm trong khoảng `[α, β]`.
- Chênh lệch kênh H và kênh S nhỏ.

Pixel bóng bị bỏ khỏi foreground (Cucchiara 2003). Phản chiếu trên kính không phải bóng theo nghĩa này, nên được xử lý bằng mask ROI và lọc theo hình dạng.

**Vì sao kernel closing là 3×9?** *(chưa cài)*
Kernel thiên dọc nối được thân với chân khi chúng bị đứt (do quần áo trùng màu nền), mà ít nối ngang hai người đứng cạnh nhau. Có ablation so với kernel vuông.

**Một người bị đứt thành đầu và chân thì xử lý thế nào?** (QĐ-26)
- Camera nhìn từ trên xuống nên người càng gần (chân càng thấp trong ảnh) thì càng cao. Hệ thống tự ước lượng đường thẳng `h = a·y_chân + b` từ các frame đầu: trong mỗi dải vị trí chân, lấy phân vị 90% chiều cao box (mảnh người thấp, người nguyên vẹn cao), rồi kẻ đường bằng Theil–Sen (trung vị độ dốc các cặp điểm) để không bị điểm lạ ở mép ảnh kéo lệch.
- Hai mảnh xếp trên – dưới chỉ được gộp khi box gộp không cao quá 1,15 lần chiều cao mong đợi. Hai người đứng trước – sau gộp lại thì cao hơn hẳn, nên không bị gộp.
- Đây là thống kê và kẻ đường thẳng, không phải học máy.

**MOG2 có làm mất người đứng yên không? Giải quyết thế nào?** (QĐ-28)
Có. MOG2 cập nhật nền ở mọi pixel, kể cả chỗ có người, nên người đứng yên lâu dần bị coi là nền. Tốc độ "quên" (learning rate) quyết định bao lâu: nền cần khoảng 1/rate frame để theo kịp. Nhóm hạ từ 0,005 (khoảng 8 giây) xuống 0,001 (khoảng 40 giây). Kết quả: số ID trên EPFL phòng thí nghiệm 4 người giảm 85 → 54 và 66 → 48, người đứng yên không còn biến mất. Đổi lại, khi đèn đổi đột ngột, nền theo kịp chậm hơn.

**Video quay mà camera không đứng yên thì sao?** (QĐ-30)
Trừ nền cần camera đứng yên. Nếu camera trôi (quay cầm tay, chân máy không chắc), mép mọi vật đều bị coi là chuyển động. Nhóm thêm bước ổn định hình: bám các điểm góc trên nền bằng Lucas-Kanade, ước lượng phép dời + xoay của cả khung bằng RANSAC (điểm trên người đang đi bị loại), rồi đưa frame về đúng chỗ của frame đầu. Video của nhóm quay bằng camera cố định, nên bước này không làm thay đổi frame. Đây là ước lượng hình học, không phải học máy.

**Mô hình chiều cao sai thì sao?** (QĐ-30)
Hệ thống kiểm tra trước khi dùng: nếu các điểm đo lệch đường thẳng quá 15% (ví dụ quay giếng trời nhiều tầng: người ở tầng trên vừa nằm cao trong ảnh vừa nhỏ) thì bỏ mô hình. Nếu không bỏ, người thật bị coi là mảnh và không được tạo track.

**Vì sao chọn MOG2 làm mặc định?** (QĐ-25)
Trên video thật EPFL không có cảnh trống ở đầu và ánh sáng nhấp nháy. Trừ nền trung vị báo nhầm khoảng 15% ảnh, MOG2 chỉ 5%. MOG2 chỉ tìm vùng chuyển động, không biết đâu là người.

## Bám người (D)

**Vì sao khung thấp không được tạo track mới?** (QĐ-27)
Trên video thật, người mặc áo đen trước tường tối bị tách thành mảnh đầu và mảnh chân. Nếu mỗi mảnh sinh một track thì một người có nhiều tên. Đo trên EPFL: các track trùng đó chỉ sống khoảng 1,4 giây rồi chết. Vì vậy chỉ khung cao ít nhất 60% chiều cao người mong đợi mới được tạo track mới; khung chạm mép ảnh được miễn. Số ID trên EPFL giảm hơn một nửa. Ngưỡng được chọn bằng hiệu chỉnh tham số: ban đầu 0,6 (thử 0 / 0,4 / 0,5 / 0,6 / 0,7), sau khi chỉnh các tham số khác thì nâng lên 0,7 (QĐ-29).


**Vì sao dùng Lucas-Kanade mà không dùng Farneback?** (XLA 2.13, câu trả lời đã sửa)
- LK là sparse: chỉ tính flow tại các điểm góc tốt, nơi bài toán có điều kiện tốt. Vì vậy LK rẻ và đủ để dịch box.
- Farneback tính flow cho mọi pixel nên tốn hơn nhiều. Nếu muốn kiểm tra ngược (forward-backward) trên dense flow thì chi phí còn tăng gấp đôi.
- Phần lớn pixel trong box là vùng trơn, nơi flow kém tin cậy do vấn đề khẩu độ (aperture problem).

**Lưu ý:** không được nói "Farneback không kiểm tra ngược được", vì dense flow vẫn kiểm tra ngược được.

**Forward-backward check là gì?**
Chạy LK từ frame t sang frame t+1, rồi từ vị trí mới chạy ngược về frame t. Điểm tốt phải quay về gần chỗ cũ. Điểm nào lệch quá `fb_thresh` pixel thì bị bỏ.

**Vì sao lấy trung vị độ dịch mà không lấy trung bình?**
Trung vị bền với điểm sai (outlier). Vài điểm bám nhầm sang nền hoặc sang người khác không kéo lệch được kết quả.

**Vì sao chỉ lấy điểm LK trong vùng box ∩ foreground?** *(chưa cài)*
Box hình chữ nhật chứa nhiều nền, và nền thường có nhiều góc hơn quần áo trơn. Điểm nền có độ dịch bằng 0, nên sẽ kéo trung vị về 0 và làm box "dính" vào nền khi người đi tiếp (XLA 2.1).

**Hungarian giải bài toán gì? Vì sao không ghép tham lam?**
Hungarian ghép một-một giữa track và detection sao cho tổng chi phí nhỏ nhất, với độ phức tạp O(n³). Ghép tham lam chọn cặp tốt nhất trước, nên có thể ép các cặp sau phải ghép sai. Hungarian thì tối ưu toàn cục.

**Vì sao cặp bị cấm dùng chi phí 1e6 mà không dùng vô cùng?**
`linear_sum_assignment` báo lỗi "infeasible" nếu có một hàng toàn giá trị vô cùng, và hàm này luôn gán đủ cặp. Vì vậy phải dùng một số hữu hạn lớn, rồi sau khi gán thì lọc bỏ các cặp vượt ngưỡng (XLA 2.9).

**Hai người chồng lên nhau thì xử lý thế nào?** *(chưa cài)*
- Phát hiện blob gộp **trước** khi ghép: đó là một detection chứa từ 2 box dự đoán trở lên.
- Các track liên quan chuyển sang `merged`. Ở trạng thái này, box không cập nhật theo blob, không lấy thêm điểm LK, và vị trí lấy theo Kalman.
- Khi hai người tách ra, ghép lại bằng ba tín hiệu: tính liên tục của chuyển động, so khớp ảnh mẫu (NCC), và màu.

**Người đứng yên thì sao?** *(chưa cài)*
Có hai lớp bảo vệ:
1. Nền chỉ cập nhật có chọn lọc, nên người đứng yên không bị nuốt vào nền.
2. Nếu vẫn mất detection mà điểm LK còn tin cậy và gần như không dịch, track chuyển sang `static` và không bị tính là mất.

## Đặc trưng và định danh (F, G)

**Vì sao không tô đen nền rồi mới trích keypoint?** *(chưa cài)*
Tô đen nền tạo ra cạnh tương phản nhân tạo dọc viền người, và detector sẽ bắt keypoint giả ở đó (đo được 26% keypoint nằm ở viền). Viền của hai người khác nhau lại trông giống nhau, nên sinh ra khớp giả. Cách đúng là dùng tham số `mask` của detector, với mask đã được erode (XLA 2.6).

**Vì sao không dùng màu làm đặc trưng chính?**
Màu lệch giữa hai camera do cân bằng trắng khác nhau, và nhiều người mặc cùng tông màu. Đo trên video thật EPFL: cùng một người giống màu trung bình 0,70, hai người khác nhau 0,50, hai khoảng chồng lên nhau. Vì vậy màu chỉ là đặc trưng bổ trợ, và được chuẩn hóa gray-world riêng cho từng camera.

**ASIFT khác SIFT thế nào? `sift_auto` là gì?** *(chưa cài)*
- **SIFT:** tìm keypoint bất biến với tỉ lệ (to/nhỏ) và với phép xoay, nhưng kém khi góc nhìn nghiêng nhiều.
- **ASIFT** (Morel và Yu, 2009): mô phỏng nhiều phiên bản ảnh như được nhìn từ các góc nghiêng khác nhau, rồi chạy SIFT trên từng bản. Nhờ vậy ASIFT vẫn khớp được khi hai camera lệch góc lớn.
  - Cái giá phải trả: chậm hơn và sinh nhiều keypoint hơn. Đo trên crop 128×256: ASIFT mất 64 ms, ra 8.206 keypoint; SIFT mất 19 ms, ra 501 keypoint.
  - Trong OpenCV, ASIFT là `cv2.AffineFeature_create`. Không phải phiên bản nào cũng có hàm này; nhóm đã chạy thử thành công trên bản 5.1.0.
- **`sift_auto`:** vẫn là SIFT thường, nhưng tự hạ ngưỡng khi crop có quá ít keypoint.

Thầy không nói rõ "auto SIFT" là nghĩa nào, nên nhóm làm cả hai và so sánh với cùng số keypoint.

**Vì sao không dùng RANSAC làm mặc định?** *(chưa cài)*
`estimateAffinePartial2D` giả định hai tập điểm có quan hệ đồng dạng. Giả định này đúng với vật phẳng và cứng, nhưng không đúng với cơ thể người nhìn từ hai góc (tay vung, chân bước). Mặc định nhóm dùng ràng buộc dọc đơn giản hơn: đầu phải khớp với đầu. RANSAC có trong ablation, và kết quả so sánh được báo cáo (XLA 2.8).

**Homography mặt sàn là gì? Nó có luôn ghép đúng không?** *(đã cài, xem [02_homography_san.md](02_homography_san.md))*
Homography là ma trận 3×3 ánh xạ một điểm trên mặt sàn từ ảnh camera A sang ảnh camera B. Ma trận này tính từ ít nhất 4 điểm mốc click tay. Nhóm chiếu điểm chân người từ A sang B rồi so vị trí.

Đây chỉ là **thông tin hình học bổ trợ**, không phải lúc nào cũng đúng. Nó dựa trên giả định mặt sàn gần phẳng, và có thể sai khi:
- sàn không phẳng (có bậc, có dốc),
- chân bị che, hoặc box lệch khỏi chân thật,
- hai video đồng bộ lệch,
- hai người đứng sát nhau.

Vì vậy nó chỉ là một thành phần có trọng số trong điểm tương đồng, và nhóm báo cáo riêng kết quả "chỉ dùng ngoại hình".

**Vì sao số cặp đúng có thể bị "nhảy bậc"?**
Hiện tượng này chỉ xảy ra trong một điều kiện: **cả hai camera đều phát hiện đủ 4 người, và ghép một-một trọn vẹn**.
- Khi đó kết quả ghép là một hoán vị của 4 người.
- Một hoán vị không thể có đúng 3 điểm cố định: nếu 3 người đã ghép đúng thì người thứ 4 cũng phải đúng.
- Vì vậy số cặp đúng chỉ có thể là 0, 1, 2 hoặc 4.

Nếu thiếu track, hoặc có ngưỡng "không khớp ai", thì điều kiện trên không còn đúng. Nhóm báo cáo thêm toàn bộ ma trận tương đồng và rank-1 của từng truy vấn (XLA 3.2).

## Đánh giá (H)

**MOTA và IDF1 khác nhau thế nào?** *(đã cài, xem [06_cham_diem_mota_idf1.md](06_cham_diem_mota_idf1.md))*
- `MOTA = 1 − (bỏ sót + báo nhầm + đổi ID) / tổng số GT`. Chỉ số này nặng về khả năng phát hiện.
- IDF1 là điểm F1 của các phát hiện mang đúng ID, sau khi ghép một-một mỗi người với một track. Chỉ số này nặng về khả năng giữ danh tính.

**Đo bộ nhớ thế nào? Vì sao không dùng tracemalloc?**
`tracemalloc` chỉ thấy bộ nhớ cấp phát qua Python, không thấy bộ nhớ C++ của OpenCV. Đo thử thì `tracemalloc` báo 11,5 MB trong khi RSS thực tế khoảng 2 GB. Vì vậy nhóm đo RSS của tiến trình, và mỗi cấu hình chạy trong một tiến trình riêng (XLA 2.14).

**Tách dev/test thế nào? Có hạn chế gì?**
Mỗi kịch bản quay 2 lượt: một lượt để hiệu chỉnh tham số (dev), một lượt chỉ dùng để đánh giá (test). Hạn chế là cả hai lượt dùng cùng 4 người, nên kết quả Re-ID có thể lạc quan.

## Các module đã làm (01–06)

**Đồ án dùng dữ liệu gì? Có dùng video máy vẽ không?** (QĐ-31, QĐ-32)
Không dùng video máy vẽ. Nhóm chỉ dùng **video thật do nhóm đưa**: bộ "Multi-camera pedestrians video" của EPFL,
phòng thí nghiệm 4 người, 4 camera quay cùng lúc. Test tự động cũng chạy trên chính các video này.

**Chưa có đáp án thì biết hệ thống đúng tới đâu?** ([15](15_du_lieu_that_va_dap_an.md))
Hiện kiểm tra được những thứ không cần đáp án:
- khung tìm được cao bằng 0,90 lần chiều cao người mong đợi, tính từ hiệu chỉnh camera của EPFL;
- 1000 frame đầu có 7 tên cho tối đa 4 người;
- cùng một người giống màu hơn hai người khác nhau.

Muốn có MOTA, IDF1 thì nhóm phải tự khoanh đáp án ở các frame mốc bằng `tools/khoanh_dap_an.py`. Đó là việc của người,
không để máy làm.

**Chưa có `gt_reid.csv` thì sao biết ghép người giữa hai camera đúng hay sai?** (QĐ-35)
Dùng hình học camera do EPFL đo. Cùng một người ở cùng một lúc thì chân ở hai camera phải rơi vào cùng một chỗ trên
bản đồ sàn. Hai track được ghép mà chân cách nhau hơn khoảng 0,75 m (trung vị trên các frame cả hai cùng có mặt) thì
gần như chắc chắn là ghép nhầm. Cách này chỉ chấm khách quan được biến thể "chỉ ngoại hình". Biến thể có vị trí sàn đã
dùng chính thông tin đó để ghép, nên dùng nó để chấm thì giống tự chấm bài của mình.

**Bản đồ sàn EPFL tính bằng đơn vị gì? Sao biết 40 đơn vị khoảng 0,75 m?** (QĐ-35)
File EPFL không ghi đơn vị, nên nhóm tự suy ra bằng hai cách độc lập:
- Từ hai mặt phẳng (sàn, và đầu cao 1,75 m) của camera 0 và 1, dựng lại ma trận camera. Thang đo đúng là thang đo làm
  tiêu cự ngang bằng tiêu cự dọc. Kết quả: 1,8–1,9 cm một đơn vị.
- Bề rộng người đo trên sàn có trung vị khoảng 30 đơn vị, tức khoảng 0,55 m. Con số này hợp với người thật.

**Vì sao các ngưỡng của bài chấm không nằm trong config?** (QĐ-34, QĐ-35)
Đó là định nghĩa của thước đo, giống ngưỡng IoU 0,5 của MOTA. Để trong config thì ai cũng chỉnh được thước đo cho đẹp số.

**Vì sao homography cần ít nhất 4 điểm?** ([02](02_homography_san.md))
H là ma trận 3×3 nhưng chỉ có 8 ẩn, vì nhân H với cùng một số thì kết quả chiếu không đổi. Mỗi cặp điểm cho 2 phương trình, nên cần 4 cặp. Có nhiều hơn 4 cặp thì dùng RANSAC để loại cặp bị click nhầm.

**Sai số chiếu lại là gì?** ([02](02_homography_san.md))
Là khoảng cách (pixel) giữa điểm ở camera A sau khi chiếu sang camera B và điểm mình đã click ở camera B. Click chuẩn thì sai số khoảng 1–2 px.

**Cho một ví dụ ghép tham lam sai mà Hungarian đúng.** ([03](03_ghep_cap_hungarian.md))
Bảng chi phí [[1, 2], [2, 100]]. Ghép tham lam lấy ô 1 trước, rồi buộc phải lấy ô 100, tổng 101. Hungarian lấy 2 + 2, tổng 4.

**Giá trị `acceleration_std_px = 0,1` của Kalman chọn thế nào?** ([04](04_kalman.md))
0,1 là giá trị cũ, chọn trước QĐ-31. Trên video của nhóm, giấu phép đo 30 frame thì Kalman lệch khoảng 47 px, vì người thật đổi hướng. Giá trị sẽ được hiệu chỉnh lại trên video thật có đáp án bằng `tools/hieu_chinh.py`.

**MOTA có thể âm không?** ([06](06_cham_diem_mota_idf1.md))
Có, khi tổng số bỏ sót, báo nhầm và đổi tên nhầm nhiều hơn tổng số box trong đáp án. Thường do báo nhầm rất nhiều.

**Làm sao biết người ở camera A là ai ở camera B?** ([09](09_nhan_dang_lai.md))
Mỗi cặp (người ở A, người ở B) được tính ba điểm giống nhau: keypoint, màu quần áo, và vị trí sàn (bổ trợ). Gộp ba điểm lại, rồi ghép một-một bằng Hungarian; cặp có điểm dưới ngưỡng thì để "không khớp ai". Kết quả "chỉ ngoại hình" và "ngoại hình + sàn" được báo cáo riêng.

**Hệ thống chạy thế nào từ đầu đến cuối?** ([12](12_he_thong.md))
Mỗi camera: tìm người bằng trừ nền, bám người bằng Kalman + Lucas-Kanade + Hungarian, rồi nối các đoạn track bị đứt của cùng một người. Sau đó, mô tả ngoại hình từng người và ghép người giữa hai camera. Lệnh `chay.py` làm tất cả các bước và tự chấm điểm nếu có đáp án.

**Hai người đi qua nhau, tracker làm sao giữ đúng tên?** ([11](11_tracker_moi.md))
Tracker nhận ra box chứa 2 người trước khi ghép, và không dùng box đó. Trong lúc dính nhau, người đứng trước (gần camera hơn) vẫn bám bằng Lucas-Kanade, người đứng sau đi theo Kalman. Khi tách ra thì ghép lại bằng vị trí đoán, ảnh mẫu và màu áo.

**Vì sao cần nối tracklet?** ([13](13_noi_tracklet.md))
Một người bị mất dấu rồi xuất hiện lại thì nhận ID mới. Bước nối tracklet chạy sau khi bám người xong: đoạn sau phải bắt đầu sau đoạn trước, ở gần chỗ đoán theo vận tốc, và có màu áo giống. Nhờ vậy một người giữ được một ID, và nhận dạng lại giữa hai camera đúng hơn.

**Vì sao tracker hay tráo tên khi nhiều người dính nhau lâu, và nhóm sửa thế nào?** ([11](11_tracker_moi.md))
Người ở mép cụm gộp chập chờn quanh ngưỡng "trong cụm / ngoài cụm", bị tính là mất dấu rồi bị xóa. Khi người đó hiện ra, track của người khác lấy mất box của họ. Nhóm sửa bằng **ngưỡng có độ trễ**: vào cụm cần 60% box nằm trong cụm, nhưng đã ở trong cụm thì chỉ cần 30%. Nhóm cũng cấm ghép lại nếu màu áo khác hẳn. IDF1 trung bình tăng từ 0,783 lên 0,806.

## ID chung: bản đồ sàn và hai chế độ (16, 17, 18)

> Viết theo code ở hai nhánh ngoại tuyến và trực tuyến; chi tiết có thể đổi khi gộp.

**Kruskal và union-find có phải học máy không?** ([17](17_ngoai_tuyen.md), QĐ-39)
Không. Đây là chia đồ thị có ràng buộc, giải tham lam bằng Kruskal (tối ưu tổ hợp). Không có tâm cụm như k-means, không ước lượng tham số từ dữ liệu, không có vòng "học". Mọi ngưỡng (tốc độ tối đa, bán kính, chi phí tối đa...) do nhóm tự đặt và chỉnh bằng dò lưới tay (hiệu chỉnh tham số).

**Vì sao có hai chế độ ID chung?** ([17](17_ngoai_tuyen.md), [18](18_truc_tuyen.md), QĐ-38)
Trực tuyến quyết ngay từng frame, chỉ dùng quá khứ, giống hệ thống chạy thật, nhưng không sửa được quyết định cũ. Ngoại tuyến chạy hết video rồi mới gộp, nhìn cả trước lẫn sau nên so được các đoạn cách xa. Cả hai dùng chung một lượt tìm người và bám người, nên so sánh được.

**Bản đồ sàn đổi pixel sang mét thế nào? Vì sao chỉ chiếu chân?** ([16](16_ban_do_san.md))
Nhân điểm chân `(x + w/2, y + h, 1)` với ma trận G 3×3 của camera (EPFL đo sẵn), chia cho toạ độ cuối, rồi nhân với 0,0185 m mỗi đơn vị. Chỉ chân chắc chắn chạm sàn; đầu và tay ở cao hơn nên bị chiếu sai chỗ.

**Bán kính với tới là gì?** ([17](17_ngoai_tuyen.md))
Người đi bộ không nhanh hơn `v_max` (2 m/giây), nên sau `gap` frame không thấy, người đó chỉ có thể ở trong vòng tròn bán kính `R = min(r₀ + v_max·gap/fps, R_max)` quanh chỗ cuối cùng. Chân ở ngoài vòng tròn thì cấm ghép. Mất dấu càng lâu, R càng lớn, vị trí càng ít phân biệt và màu áo càng có trọng lượng.

**Cặp cấm (cannot-link) là gì? Vì sao duyệt một lượt là đủ?** ([17](17_ngoai_tuyen.md))
Hai tracklet không thể cùng một người: cùng camera mà cùng có mặt quá 3 frame, hoặc hai camera cùng thấy mà chân lệch hơn 1,5 m. Gộp hai nhóm chỉ làm nhóm lớn thêm, nên cặp đã cấm thì mãi cấm, cặp đã cùng nhóm thì mãi cùng nhóm.

**Kruskal tham lam có cho kết quả tối ưu không?** ([17](17_ngoai_tuyen.md))
Không đảm bảo. Nó không sửa lại nhóm đã gộp, nên một cặp gộp sai ở đầu kéo theo cả chuỗi. Nhóm chấp nhận và báo giới hạn này.

**Gắn chặt (sticky) là gì, vì sao không xét lại mỗi frame?** ([18](18_truc_tuyen.md))
Track đã gắn ID thì giữ ID đó. Xét lại mỗi frame sẽ làm ID nhảy qua lại khi hai người đi gần nhau. Chỗ duy nhất sửa gắn nhầm là luật tách.

**Luật tách để làm gì?** ([18](18_truc_tuyen.md))
Nếu hai track cùng gắn một người mà chân cách nhau hơn 1 m liên tục 10 frame thì chắc chắn gắn nhầm; track gắn sau cùng bị nhả và bị cấm gắn lại vào người đó một lúc.

**Kalman trên sàn: vì sao bỏ khi không camera nào thấy người đó?** ([18](18_truc_tuyen.md))
Người đi bộ hay dừng hoặc quay đầu, đoán thẳng theo vận tốc cũ vài giây sẽ sai. Lúc đó chỉ dùng vòng tròn với tới quanh chỗ đo cuối. Kalman ở đây là bộ lọc ước lượng với nhiễu do nhóm đặt, không phải học máy.

**`system.max_people` hoạt động ra sao, rủi ro gì?** ([17](17_ngoai_tuyen.md), [18](18_truc_tuyen.md), QĐ-39, QĐ-40)
Khi đã đủ số người, không tạo người mới mà ép track mới vào người hợp nhất (trực tuyến) hoặc ép gộp bằng chi phí nới lỏng (ngoại tuyến). Ít ID hơn, nhưng một track ma có thể bị ép vào người thật. Mặc định −1 (tắt).

**Vì sao dùng vị trí sàn làm manh mối chính mà không dùng ngoại hình?** (QĐ-37, QĐ-35)
Đo ở EPFL cho thấy ghép chỉ bằng ngoại hình gần như đoán mò (ảnh 360×288 ít keypoint, nhiều người mặc đồ tối). Vị trí sàn dựa vào hình học camera. Nhóm vẫn báo cáo riêng biến thể chỉ ngoại hình, và kiểm tra QĐ-35 chỉ độc lập với biến thể đó.

## Độ phân giải xử lý (20)

**Vì sao thu nhỏ ảnh mà không chỉnh từng ngưỡng?** ([20](20_co_xu_ly.md), QĐ-42)
Khoảng 25 ngưỡng pixel (diện tích, kernel, lề, ô chiều cao...) đã được hiệu chỉnh ở ảnh 360×288. Thu nhỏ khung một lần ở đầu vào thì mọi ngưỡng giữ nguyên nghĩa. Nhân từng ngưỡng với hệ số thì diện tích phải nhân s², kernel nhân s, rất dễ sót hoặc sai. Thu nhỏ cũng nhanh hơn khoảng 4 lần ở 1280×720.

**Thu nhỏ có làm mất người nhỏ (người ở xa) không?** ([20](20_co_xu_ly.md))
Có thể: người vốn nhỏ thì còn ít pixel hơn nữa. Nhóm đo bằng độ phủ `phu_nguoi` so với mốc. Ở `hanh_lang` cam_a độ phủ tăng 0,573 → 0,795 vì người đứng gần không còn vượt `max_area`. Nếu mất người xa thì nâng `processing.max_width`.

**Thu nhỏ ảnh có phải học máy không?** ([20](20_co_xu_ly.md))
Không. Đó là phép nội suy ảnh `INTER_AREA` (trung bình các pixel trong mỗi vùng), một công thức cố định, không có tham số học từ dữ liệu.

## Độ bền: thước đo theo từng giây (22)

**Thước đo độ bền có phải học máy không?** ([22](22_do_ben.md), QĐ-45)
Không. Chỉ đếm, lấy trung vị, phân vị 99 theo từng giây, và ghép Hungarian trên số liệu. Các ngưỡng cố định do nhóm đặt, không học từ dữ liệu.

**Vì sao không chỉ đếm số ID?** ([22](22_do_ben.md))
Gộp nhầm nhiều người thành một cũng làm số ID giảm, nên số ID một mình dễ bị "ăn gian". Và một con số cho cả video không thấy được "bão ID" (vài giây nhiễu toàn khung sinh hàng trăm ID). Thước cắt theo giây để thấy bão, và kiểm cả lúc yên: `dong_y_luc_yen` gần 1 nghĩa là sửa lúc bão không phá kết quả lúc yên.

**Vì sao ngưỡng của thước đo không nằm trong config?** ([22](22_do_ben.md), QĐ-34, QĐ-35, QĐ-45)
Đó là định nghĩa của thước, giống ngưỡng IoU 0,5 của MOTA. Để trong config thì ai cũng chỉnh được thước cho đẹp số.

## Bù phơi sáng (19)

**Bù sáng có phải học máy không?** ([19](19_bu_phoi_sang.md), QĐ-41)
Không. Chỉ là tỉ số độ sáng frame so với nền, lấy trung vị trên một lưới mẫu, rồi chia mỗi kênh màu cho hệ số đó. Hệ số tính lại ở từng frame, không có gì được học từ dữ liệu; các ngưỡng (vùng chết 0,02...) do nhóm đặt.

**Sao không để MOG2 học nhanh hơn cho khỏi bù?** ([19](19_bu_phoi_sang.md), QĐ-28, QĐ-41)
Tăng tốc học thì người đứng yên cũng bị nuốt vào nền nhanh hơn (QĐ-28: 0,005 làm người đứng yên khoảng 8 giây là biến mất). Nguyên nhân bão ID là camera đổi độ sáng cả khung, nên bù sáng sửa đúng nguyên nhân mà không hại người đứng yên.

## Sinh track bền vững (21)

**Khung bão là gì, vì sao không sinh track mới trong khung bão?** ([21](21_sinh_track_ben_vung.md), QĐ-43)
Khung bão là frame mà hơn 30% ảnh bị coi là chuyển động, do nhiễu toàn khung chứ không phải do người. Mọi "vật" tìm được lúc đó gần như đều là giả; sinh track cho chúng thì ra hàng trăm ID ma. Track đang có vẫn được cập nhật bình thường, nên người thật không bị mất.

**Vì sao track đứng yên phải đặt vận tốc Kalman về 0?** ([21](21_sinh_track_ben_vung.md), QĐ-43)
Người đứng yên không còn box để sửa dự đoán. Nếu vận tốc cũ còn lại thì Kalman cứ dời box đi theo vận tốc đó, box trôi ra khỏi chỗ người đứng (đo trên MEVA cam_b: 434 box lệch > 30 px, sau sửa còn 0). Đặt vận tốc về 0 sau 5 frame thì box đứng yên cùng người.

**Bảng chiều cao dự phòng có phải học máy không?** ([21](21_sinh_track_ben_vung.md), QĐ-43)
Không. Chỉ là phân vị chiều cao trong từng dải vị trí chân và nội suy tuyến tính giữa các dải. Không có nhãn, không phân loại.

## Hai chế độ ID chung (17, 18)

**Kruskal / union-find có phải học máy không?** ([17](17_ngoai_tuyen.md), QĐ-39)
Không. Đó là chia đồ thị có ràng buộc: gộp cặp giống nhất trước, bỏ cặp bị cấm. Không có tâm cụm (khác k-means), không ước lượng tham số từ dữ liệu; ngưỡng do nhóm đặt và chỉnh bằng dò lưới tay.

**Vì sao hai chế độ cho số người khác nhau?** ([17](17_ngoai_tuyen.md), [18](18_truc_tuyen.md), QĐ-44)
Trực tuyến quyết định ngay từng frame, chỉ dùng quá khứ, và không sửa quyết định cũ. Ngoại tuyến nhìn cả đoạn track và được gộp nhiều đoạn bằng cả tương lai, nên thường gọn hơn. Khác biệt là bình thường; nhóm báo cáo cả hai.

**Vì sao biến thể chỉ ngoại hình lệch nhiều hơn biến thể có sàn?** ([17](17_ngoai_tuyen.md), QĐ-35, QĐ-44)
Ở ảnh 360×288 màu áo và keypoint phân biệt người kém, nhiều người mặc đồ tối giống nhau, nên ghép chỉ bằng ngoại hình gần như đoán mò: số cặp lệch gấp 3–6 lần số cặp khớp. Biến thể có sàn dùng vị trí chân (hình học camera) làm manh mối chính nên đỡ lệch. Lưu ý kiểm tra sàn chỉ độc lập với biến thể chỉ ngoại hình.

**Vì sao chế độ trực tuyến có track mang nhiều ID chung?** ([18](18_truc_tuyen.md), QĐ-44)
Trực tuyến gán theo từng frame, chỉ dùng quá khứ. Khi luật tách phát hiện một track bị gắn nhầm (hai camera cùng thấy mà chân lệch xa), track được nhả và gắn lại, nên cùng một track có hai ID chung ở hai thời điểm. Bất biến cho phép điều này ở trực tuyến (chỉ đếm, `track_nhieu_gid`), nhưng bắt lỗi ở ngoại tuyến. Số này nên giảm ở đợt sau.

## Đợt 2 (QĐ-43 bổ sung, 45, 46, 47, 48)

**Vì sao ước lượng chiều cao thử box thô trước, làm sạch sau?** ([21](21_sinh_track_ben_vung.md), QĐ-43)
Với EPFL, làm sạch làm đường thẳng tệ đi (độ lệch 0,018 → 0,091), nên chỉ làm sạch khi đường thô bị loại vì lệch quá 0,15.

**Bảng chiều cao dự phòng có phải học máy không?** Không: phân vị và nội suy tuyến tính theo dải y_chân.

**Vì sao không hạ ngưỡng khung bão xuống 0,2?** Đo: `phu_nguoi` giảm 0,025 (0,2) và 0,047 (0,15) vì người thật bị chặn khi khung đông.

**Kiểm lượt chuyển camera bằng mắt có khách quan không?** ([QĐ-45](quyet_dinh_thiet_ke.md)) Không tuyệt đối: mẫu rải đều, không chọn tay, nên ≥ 2 người xem; không đo được lượt bị bỏ sót. Đọc video tuần tự vì tua mp4 lệch vài frame.

**NCC có phải học máy không? Vì sao tường phẳng dùng luật khác?** ([19](19_bu_phoi_sang.md), QĐ-46) NCC là công thức thống kê của hai cửa sổ ảnh, không có trọng số học. Tường nhẵn không có vân nên NCC vô nghĩa; dùng điều kiện tỉ số sáng thay đổi mượt.

**Vì sao không bù được khung cửa mở?** Đó là cảnh thật thay đổi (lộ ngoài trời, người bước vào) và pixel cháy sáng mất vân.

**Vì sao cạnh cùng lúc gộp trước cạnh nối tiếp?** ([17](17_ngoai_tuyen.md), QĐ-47) Hai camera cùng thấy một người cùng lúc là bằng chứng mạnh hơn "rời rồi hiện lại". Gộp cạnh yếu trước sinh nhóm 19–26 tracklet lẫn người.

**Bố trí camera có phải đáp án không?** Không: chỉ khai camera nào chung khung (người dùng xác nhận), không nói ai là ai. Không học máy: Kruskal, union-find, khoảng cách trên sàn.

**Vì sao bỏ cam_c MEVA?** (QĐ-48) Người chỉ cao 20–30 px, không kiểm bằng mắt được và không chung khung với cam_a, cam_b.
