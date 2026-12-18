**CUỘC THI KHOA HỌC KỸ THUẬT CẤP THÀNH PHỐ DÀNH CHO HỌC SINH TRUNG HỌC**

**NĂM HỌC 2026 – 2027**

**Lĩnh vực 07: Máy tính**

# PHÁT TRIỂN HỆ THỐNG HỖ TRỢ GIÁO DỤC NỀN TẢNG NGÔN NGỮ KÝ HIỆU VIỆT NAM ỨNG DỤNG MÔ HÌNH HỌC MÁY

**BÁO CÁO TÓM TẮT**

---

**Tóm tắt.** Đề tài xây dựng một hệ thống hỗ trợ người khiếm thính mới tiếp cận ngôn ngữ học ký hiệu nền tảng theo Thông tư số 17/2020/TT-BGDĐT ngày 29/6/2020 của Bộ Giáo dục và Đào tạo ban hành Quy định chuẩn quốc gia về ngôn ngữ ký hiệu cho người khuyết tật [1] (chữ cái ngón tay, thanh dấu, dấu phụ và một số từ giao tiếp cơ bản), làm cầu nối tới năng lực đọc, viết tiếng Việt. Hệ thống gồm hai chiều. Chiều thuận nhận diện ký hiệu trước webcam: video được chuẩn hóa, MediaPipe ước lượng khung xương cơ thể và bàn tay, từ đó trích xuất 383 đặc trưng mỗi khung hình, mô tả bốn thành tố có thể đo từ khung xương (vị trí, hình dạng bàn tay, chuyển động, chiều hướng). Mỗi đoạn ký hiệu được chuẩn hóa thành chuỗi 30 khung × 434 đặc trưng và đưa vào một tổ hợp (ensemble) sáu mạng nơ-ron tích chập thời gian đa tỉ lệ kết hợp GRU hai chiều, có cơ chế từ chối khi không đủ tin cậy. Chiều ngược chuyển câu tiếng Việt (gõ hoặc nói) thành chuỗi hình ký hiệu chữ cái và thanh dấu để hỗ trợ đánh vần. Bộ dữ liệu do nhóm tự quay gồm 451 video gốc thuộc 33 lớp. Trên kiểm định chéo 5 phần chia theo mẫu gốc, mô hình đạt độ chính xác 99,6% (macro-F1 99,6%). Vì toàn bộ dữ liệu do một người ký thực hiện, chủ yếu trong một buổi quay, con số này là cận trên trong điều kiện quay ổn định, chưa phản ánh độ chính xác khi dùng thực tế với người ký và bối cảnh mới.

**Từ khóa:** ngôn ngữ ký hiệu Việt Nam, nhận diện cử chỉ, MediaPipe, học sâu, giáo dục hòa nhập.

---

# Danh mục thuật ngữ và chữ viết tắt

| Thuật ngữ / viết tắt | Tiếng Anh | Giải thích |
|---|---|---|
| NNKH | – | Ngôn ngữ ký hiệu |
| TT 17 | – | Thông tư số 17/2020/TT-BGDĐT của Bộ Giáo dục và Đào tạo |
| Trung tâm | – | Trung tâm Hỗ trợ phát triển giáo dục hòa nhập Hậu Giang (HTPTGDHN) |
| Học máy | Machine learning | Phương pháp để máy tính tự học quy luật từ dữ liệu thay vì lập trình từng quy tắc |
| Học sâu | Deep learning | Nhánh của học máy dùng mạng nơ-ron nhiều lớp |
| Mạng nơ-ron | Neural network | Mô hình tính toán gồm nhiều lớp biến đổi có trọng số học được từ dữ liệu |
| Tham số | Parameter | Các trọng số của mô hình được điều chỉnh trong quá trình huấn luyện |
| MediaPipe | MediaPipe | Thư viện mã nguồn mở của Google ước lượng vị trí các điểm mốc cơ thể và bàn tay từ ảnh |
| Khung xương / điểm mốc | Skeleton / landmark | Tập tọa độ các khớp cơ thể và bàn tay do MediaPipe ước lượng |
| Đặc trưng | Feature | Đại lượng số mô tả một khía cạnh của động tác (vị trí, hình dạng tay, chuyển động…) |
| Vector nhúng | Embedding | Vector số biểu diễn một đoạn ký hiệu, dùng để so sánh độ giống nhau giữa các ký hiệu |
| Độ tương đồng cosin | Cosine similarity | Thước đo mức giống nhau giữa hai vector, từ −1 đến 1 |
| Tích chập thời gian | Temporal convolution | Phép lọc trượt dọc theo trục thời gian để phát hiện mẫu chuyển động |
| GRU hai chiều | Bidirectional GRU | Mạng hồi quy đọc chuỗi theo cả hai chiều thời gian |
| Tổ hợp mô hình | Ensemble | Kết hợp dự đoán của nhiều mô hình để tăng độ ổn định |
| Lớp | Class | Một nhãn cần nhận diện (một chữ cái, thanh dấu hoặc từ) |
| Epoch | Epoch | Một lượt mô hình học qua toàn bộ dữ liệu huấn luyện |
| Tăng cường dữ liệu | Data augmentation | Tạo thêm mẫu huấn luyện bằng cách biến đổi có kiểm soát mẫu gốc |
| Rò rỉ dữ liệu | Data leakage | Thông tin của tập kiểm định lọt vào tập huấn luyện, làm kết quả đánh giá cao hơn thực tế |
| Kiểm định chéo k phần | k-fold cross-validation | Chia dữ liệu thành k phần, lần lượt dùng mỗi phần để kiểm định và các phần còn lại để huấn luyện |
| StratifiedGroupKFold | – | Cách chia kiểm định chéo giữ tỉ lệ các lớp và giữ mỗi nhóm (mẫu gốc cùng các bản tăng cường) trong cùng một phần |
| Ngoài phần huấn luyện | Out-of-fold (OOF) | Dự đoán của mô hình trên phần dữ liệu nó không được huấn luyện |
| Độ chính xác | Accuracy | Tỉ lệ mẫu được dự đoán đúng |
| Macro-F1 | Macro-F1 | Trung bình điểm F1 (kết hợp độ chính xác và độ bao phủ) của tất cả các lớp, coi mỗi lớp như nhau |
| Top-3 | Top-3 accuracy | Tỉ lệ mẫu có nhãn đúng nằm trong 3 dự đoán cao nhất |
| Khoảng tin cậy bootstrap | Bootstrap confidence interval | Khoảng giá trị ước lượng bằng cách lấy mẫu lặp lại có hoàn lại |
| Ma trận nhầm lẫn | Confusion matrix | Bảng thống kê số mẫu của mỗi lớp thật được dự đoán thành từng lớp |
| Làm mềm nhãn | Label smoothing | Kỹ thuật giảm độ tự tin tuyệt đối của nhãn huấn luyện để hạn chế quá khớp |
| Quá khớp | Overfitting | Mô hình học thuộc dữ liệu huấn luyện nhưng kém trên dữ liệu mới |
| EMA | Exponential moving average | Trung bình động theo hàm mũ của trọng số mô hình, giúp kết quả ổn định hơn |
| AdamW | AdamW | Thuật toán tối ưu dùng để cập nhật tham số trong huấn luyện |
| Hiệu chỉnh nhiệt độ | Temperature scaling | Điều chỉnh xác suất đầu ra để phản ánh đúng mức tin cậy |
| Ngưỡng từ chối | Rejection threshold | Mức xác suất tối thiểu để hệ thống chấp nhận kết quả |
| ONNX | Open Neural Network Exchange | Định dạng chuẩn để chạy mô hình trên nhiều nền tảng |
| API | Application Programming Interface | Giao diện lập trình để ứng dụng web gửi dữ liệu và nhận kết quả từ máy chủ |
| CPU / GPU | Central / Graphics Processing Unit | Bộ xử lý trung tâm / bộ xử lý đồ họa |


# 1. Đặt vấn đề

## 1.1. Tính cấp thiết

Giao tiếp là điều kiện nền tảng để người khiếm thính học tập, sinh hoạt và hòa nhập xã hội. Với người mới tiếp cận ngôn ngữ hoặc chưa được học tập có hệ thống, rào cản đầu tiên không chỉ là thiếu công cụ phiên dịch tức thời mà còn là chưa nắm vững hệ thống ký hiệu chuẩn tương ứng với bảng chữ cái, thanh dấu, quy tắc ghép vần và vốn từ cơ bản của tiếng Việt. Thiếu nền tảng này, người học khó chuyển sang đọc, viết và sử dụng các kênh giao tiếp bằng văn bản.

Các tư liệu rà soát đến ngày 01/10/2026 cho thấy nhu cầu hỗ trợ là rõ rệt:

- Trường Giáo dục chuyên biệt thành phố Cần Thơ có 69 trẻ khiếm thính trong năm học 2026–2027 [6].
- Trung tâm Hỗ trợ phát triển giáo dục hòa nhập Hậu Giang (sau đây gọi là Trung tâm) có 31 học viên, trong đó 8 học viên khiếm thị và 23 học viên có nhu cầu hỗ trợ liên quan đến khiếm thính và giao tiếp hòa nhập (số liệu do Trung tâm cung cấp).
- Điều tra người khuyết tật năm 2023 (công bố năm 2025) ghi nhận tỷ lệ khuyết tật nghe ở người từ 16 tuổi trở lên là 2,21% trên cả nước và 2,20% tại Đồng bằng sông Cửu Long [3]; Ngân hàng Thế giới (2022) ước tính Việt Nam có khoảng 116.000 trẻ điếc và nghe kém [3].
- Thông tư số 17/2020/TT-BGDĐT ngày 29/6/2020 của Bộ Giáo dục và Đào tạo ban hành Quy định chuẩn quốc gia về ngôn ngữ ký hiệu cho người khuyết tật, xác định năm thành tố của ký hiệu: vị trí, hình dạng bàn tay, chuyển động, chiều hướng và diễn tả không bằng tay [1].

## 1.2. Tổng quan và khoảng trống nghiên cứu

Các giải pháp được truyền thông giới thiệu năm 2026 như Your Voice [4] và ChatSign [5] hướng tới phiên dịch hai chiều hội thoại tức thời trong đời sống (khám bệnh, thủ tục hành chính, du lịch). Hướng tiếp cận này đòi hỏi kho ngữ liệu câu lớn, xử lý ngữ cảnh phức tạp và mặc định người dùng đã có vốn ngôn ngữ hoàn chỉnh.

Đề tài không đặt mục tiêu dịch hội thoại tự do mà giải quyết bài toán giáo dục nền tảng, đóng vai trò "cây cầu biết chữ" bám sát Thông tư số 17/2020/TT-BGDĐT của Bộ Giáo dục và Đào tạo. Hệ thống giúp người mới học nhận biết và luyện ký hiệu chuẩn của chữ cái ngón tay, thanh dấu, dấu phụ và từ cơ bản, hướng tới đọc và viết tiếng Việt. Khi đã biết chữ, người học có thể dùng tin nhắn, bàn phím và văn bản phổ thông để giao tiếp; đó là điểm kết thúc của nhiệm vụ mà đề tài đặt ra. Dịch hội thoại liên tục và thay thế giáo viên hay người phiên dịch nằm ngoài phạm vi nghiên cứu.

## 1.3. Câu hỏi nghiên cứu

1. Một hệ thống tự học dựa trên trí tuệ nhân tạo có thể hỗ trợ người học nhận biết, quan sát và luyện đúng các ký hiệu nền tảng theo Thông tư số 17/2020/TT-BGDĐT của Bộ Giáo dục và Đào tạo như thế nào?
2. Bộ dữ liệu do nhóm tự quay cần được thiết kế, trích xuất đặc trưng và chia tập ra sao để phản ánh các thành tố của ký hiệu và tránh rò rỉ dữ liệu?
3. Nguyên mẫu vận hành ra sao trên máy tính phổ thông và được lãnh đạo, giáo viên, học sinh tại Trung tâm đánh giá như thế nào?

## 1.4. Phạm vi nghiên cứu

- **Nội dung:** chữ cái ngón tay, thanh dấu, dấu phụ và một số từ giao tiếp nền tảng theo Thông tư số 17/2020/TT-BGDĐT của Bộ Giáo dục và Đào tạo.
- **Chức năng:** chiều thuận nhận diện ký hiệu trước camera trong một bộ nhãn đóng (có cơ chế từ chối khi không chắc chắn) để đưa phản hồi tham khảo; chiều ngược chuyển câu tiếng Việt thành chuỗi hình chữ cái ngón tay và thanh dấu.
- **Giới hạn:** không thay thế giáo viên chuyên biệt, người phiên dịch hay đánh giá chuyên môn về học sinh. Thành tố thứ năm (diễn tả không bằng tay: nét mặt, khẩu hình) chưa được mô hình hóa.
- **Đạo đức và bảo mật:** dữ liệu huấn luyện do nhóm tự quay, tách riêng hoàn toàn với hoạt động thực nghiệm tại Trung tâm; hình ảnh học sinh được che mặt, dùng mã ẩn danh và không đăng tải lên truyền thông.

## 1.5. Tiêu chí sản phẩm

Căn cứ Thông tư số 17/2020/TT-BGDĐT của Bộ Giáo dục và Đào tạo và yêu cầu triển khai tại cơ sở giáo dục, nhóm xác lập 10 tiêu chí (Bảng 1).

| STT | Tiêu chí | Yêu cầu | Cách kiểm chứng |
|---|---|---|---|
| 1 | Tính sư phạm, bám chuẩn | Bám sát danh mục chữ cái ngón tay, thanh dấu và từ cơ bản theo Thông tư số 17/2020/TT-BGDĐT | Giáo viên chuyên biệt rà soát bộ ký hiệu |
| 2 | Minh bạch dữ liệu | Dữ liệu do nhóm tự quay và tự gán nhãn | Lưu video gốc, đặc trưng và thời điểm ghi của từng mẫu |
| 3 | Hỗ trợ đọc – viết (chiều ngược) | Chuyển câu tiếng Việt thành chữ cái và thanh dấu, hiển thị hình ký hiệu tương ứng | Kiểm thử chức năng trên giao diện |
| 4 | Nhận diện bộ nhãn đóng (chiều thuận) | Phân loại đúng ký hiệu đã học, từ chối khi không chắc chắn | Kiểm định chéo theo mẫu gốc; thử nghiệm trực tiếp |
| 5 | Chống rò rỉ dữ liệu | Mẫu gốc và mọi bản tăng cường của nó luôn nằm cùng một phần; chỉ đánh giá trên mẫu gốc | Kiểm tra quy trình chia tập trong mã nguồn |
| 6 | Phản hồi thời gian thực | Chạy trên CPU máy tính phổ thông, không cần GPU | Đo thời gian xử lý trên máy tính cá nhân |
| 7 | Dễ sử dụng | Giao diện hiển thị khung xương, xác suất và hình minh họa rõ ràng | Phiếu đánh giá của giáo viên, phản hồi của học sinh |
| 8 | An toàn dữ liệu và đạo đức | Che mặt, mã ẩn danh, xử lý cục bộ, không đăng tải | Cam kết bảo mật, phiếu đồng ý, biên bản |
| 9 | Chi phí thấp | Thư viện mã nguồn mở, tận dụng webcam sẵn có | Vận hành trên laptop cá nhân |
| 10 | Khả năng hoàn thiện | Tiếp nhận góp ý về biến thể vùng miền, tay thuận | Biên bản rút kinh nghiệm |

*Bảng 1. Mười tiêu chí đánh giá sản phẩm.*

# 2. Phương pháp nghiên cứu

## 2.1. Tiếp cận

- **Nghiên cứu tài liệu:** đối chiếu Thông tư số 17/2020/TT-BGDĐT của Bộ Giáo dục và Đào tạo, số liệu về người khiếm thính và các giải pháp hiện có để xác định khoảng trống.
- **Nghiên cứu và phát triển phần mềm:** nhóm tự thiết kế quy trình trích xuất đặc trưng, tự quay dữ liệu bằng webcam, huấn luyện mô hình trên máy tính cá nhân và cải tiến lặp lại dựa trên các phép đo.
- **Tham vấn chuyên gia:** lãnh đạo và giáo viên Trung tâm rà soát tính đúng và sự phù hợp vùng miền của bộ ký hiệu.
- **Thực nghiệm thăm dò có giám sát:** ba đợt làm việc tại Trung tâm từ 06/11 đến 10/11/2026.
- **Phân tích định lượng và định tính:** đánh giá mô hình bằng kiểm định chéo và ma trận nhầm lẫn; tách riêng với ý kiến thăm dò tại hiện trường.

## 2.2. Chu trình học tập

Người học thực hiện năm bước: (1) chọn nội dung (chữ cái, thanh dấu hoặc từ); (2) quan sát hình mẫu; (3) thực hiện ký hiệu trước camera; (4) hệ thống nhận diện; (5) hệ thống hiển thị kết quả tham khảo và liên hệ với chữ viết tiếng Việt.

## 2.3. Dữ liệu

Toàn bộ dữ liệu do nhóm tự quay bằng webcam. Động tác được đối chiếu với các bài giảng ngôn ngữ ký hiệu từ nguồn uy tín trên Internet. Bộ dữ liệu hiện tại gồm **451 video gốc thuộc 33 lớp** (5–30 video mỗi lớp):

- **Chữ cái ngón tay (18 lớp):** a, b, c, đ, e, g, h, i, k, l, m, n, o, r, t, u, v, y.
- **Thanh dấu và dấu phụ (7 lớp):** dấu sắc, dấu huyền, dấu hỏi, dấu nặng, dấu ă, dấu â/ô/ê, dấu ơ/ư.
- **Từ giao tiếp (8 lớp):** cảm ơn, xin chào, tôi, bạn, gặp, tên là, địa chỉ, tuổi (age).

Mỗi video được lưu kèm đặc trưng đã trích xuất và tọa độ khung xương gốc, cho phép trích xuất lại khi thay đổi bộ đặc trưng mà không cần quay lại.

**Giới hạn của dữ liệu:** các video do một người ký thực hiện, và hầu hết các lớp được quay trong cùng một buổi. Thực nghiệm cho thấy cùng một ký hiệu quay ở hai bối cảnh khác nhau có thể cách xa nhau trong không gian đặc trưng hơn cả hai ký hiệu khác nhau quay cùng bối cảnh. Do đó kết quả kiểm định chéo (Mục 4.1) chỉ phản ánh độ chính xác trong điều kiện quay ổn định.

# 3. Thiết kế hệ thống

## 3.1. Kiến trúc tổng quát

Hệ thống gồm máy chủ suy luận viết bằng Python (Flask) và ứng dụng web (Next.js) chạy cục bộ:

- **Chiều thuận:** webcam → máy chủ nhận luồng khung hình → nhận diện → hiển thị chữ và phát âm tiếng Việt.
- **Chiều ngược:** người dùng gõ hoặc nói câu tiếng Việt (nhận dạng giọng nói của trình duyệt) → câu được tách thành chữ cái, dấu phụ và thanh dấu → hiển thị chuỗi hình ký hiệu tương ứng.

## 3.2. Quy trình nhận diện (chiều thuận)

1. **Chuẩn hóa khung hình:** mỗi khung hình được co giãn và đệm về khung vuông 1280×1280 điểm ảnh.
2. **Ước lượng khung xương:** MediaPipe Pose Landmarker (33 điểm cơ thể) và Hand Landmarker (21 điểm mỗi bàn tay, kèm tọa độ 3D thực).
3. **Trích xuất đặc trưng:** 383 đặc trưng mỗi khung hình, chuẩn hóa theo hệ trục thân người (gốc giữa hai vai, đơn vị là độ rộng vai) để bất biến với vị trí và khoảng cách đến camera (Bảng 2).
4. **Chuẩn hóa chuỗi:** đoạn ký hiệu được lấy mẫu lại thành 30 khung; tay buông dưới thắt lưng được coi là không ký hiệu; bổ sung 39 đặc trưng vận tốc và 12 đặc trưng "nét vung" (độ dịch chuyển lớn nhất của đầu ngón trỏ và lòng bàn tay trong 5 khung liên tiếp) để nhận ra các cử động ngắn như dấu sắc, huyền, nặng. Kết quả là chuỗi **30 × 434**.
5. **Phân loại:** tổ hợp sáu mô hình cho ra xác suất của 33 lớp.
6. **Từ chối:** kết quả chỉ được chấp nhận khi xác suất cao nhất ≥ 0,65 và cách lớp đứng thứ hai ít nhất 0,08; nếu không, hệ thống báo "chưa chắc chắn" thay vì đoán.

| Nhóm đặc trưng | Số chiều | Thành tố (TT 17) | Mô tả |
|---|---:|---|---|
| Vị trí bàn tay | 18 | Vị trí | Cổ tay, lòng bàn tay, đầu ngón trỏ của mỗi tay theo hệ trục thân người |
| Vector giữa hai tay | 3 | Vị trí | Vị trí tương đối giữa hai bàn tay |
| Tiếp xúc với cơ thể | 22 | Vị trí | Khoảng cách tay tới các vùng cơ thể (mặt, ngực, vai…) |
| Tiếp xúc giữa hai tay | 4 | Vị trí | Khoảng cách giữa các điểm của hai bàn tay |
| Vector tới mũi | 12 | Vị trí | Lòng bàn tay và đầu ngón trỏ so với mũi |
| Tỉ lệ bàn tay | 2 | Vị trí (độ sâu) | Kích thước bàn tay so với độ rộng vai |
| Hình dạng bàn tay | 76 | Hình dạng tay | Khoảng cách và góc giữa các ngón |
| Tọa độ cục bộ bàn tay | 120 | Hình dạng tay | 20 điểm mỗi tay trong hệ trục gắn với lòng bàn tay |
| Độ gập ngón | 90 | Hình dạng tay | Góc khớp từng ngón, mức gập và độ thẳng |
| Độ khép ngón cái – trỏ | 16 | Hình dạng tay | Phân biệt vòng khép kín (o) với vòng hở (c) |
| Chiều hướng | 18 | Chiều hướng | Pháp tuyến lòng bàn tay và hướng ngón |
| Sự hiện diện | 2 | – | Mỗi tay có xuất hiện hay không |
| **Tổng mỗi khung** | **383** | | |
| Vận tốc | 39 | Chuyển động | Biến thiên vị trí và chiều hướng giữa các khung |
| Nét vung | 12 | Chuyển động | Dịch chuyển lớn nhất trong 5 khung |
| **Tổng mỗi chuỗi** | **30 × 434** | | |

*Bảng 2. Cấu trúc vector đặc trưng và tương ứng với các thành tố ký hiệu.*

## 3.3. Kiến trúc mô hình

Mỗi mô hình thành phần (VSLNet, khoảng 472 nghìn tham số) gồm:

- **Stem theo nhóm đặc trưng:** mỗi nhóm trong Bảng 2 được chiếu riêng rồi ghép lại thành vector 128 chiều, giúp các nhóm có số chiều chênh lệch lớn đóng góp cân bằng.
- **Hai khối tích chập thời gian đa tỉ lệ:** các nhánh tích chập với kích thước nhân từ 1 đến 9 khung, bắt được cả cử động nhanh lẫn tư thế giữ lâu.
- **GRU hai chiều** (96 đơn vị mỗi chiều) và tổng hợp theo thời gian.
- **Lớp phân loại tuyến tính** cho 33 lớp.

Đặc trưng được chuẩn hóa riêng cho từng bàn tay, chỉ tính trên các khung có tay xuất hiện. Tổ hợp cuối cùng gồm năm mô hình của kiểm định chéo và một mô hình huấn luyện trên toàn bộ dữ liệu.

## 3.4. Huấn luyện

- **Tăng cường dữ liệu trên khung xương:** từ tọa độ khung xương gốc, nhóm mô phỏng thay đổi góc camera (xoay ngang, cao thấp, nghiêng), khoảng cách và trường nhìn, kích thước bàn tay, vị trí người ký và sai lệch ước lượng khớp ngón, rồi tính lại đặc trưng. Tổng cộng 1.034 bản tăng cường được tạo, nâng tập huấn luyện lên 1.485 mẫu. Bản tăng cường không chứa bàn tay hợp lệ nào bị loại.
- **Tăng cường khi huấn luyện:** chèn bàn tay gây nhiễu từ mẫu khác vào mẫu một tay, để mô hình không bị lệch khi có tay thứ hai lọt vào khung hình.
- **Mẫu âm "giữ tư thế":** với 12 lớp có chuyển động rõ (các thanh dấu, dấu ă, cảm ơn, xin chào, gặp…), hệ thống tạo các bản chỉ giữ tư thế, không có cử động, và huấn luyện mô hình trả về phân bố đều cho chúng. Nhờ đó mô hình không nhận một ký hiệu động chỉ từ một khung tĩnh.
- **Hàm mất mát:** cross-entropy có trọng số lớp và làm mềm nhãn 0,1, cộng hàm phạt biên với lớp nhầm lẫn gần nhất (hard-negative margin).
- **Tối ưu:** AdamW (tốc độ học 0,002, giảm dần tới 10⁻⁵, khởi động 5 epoch), trung bình động trọng số (EMA 0,99), dừng sớm sau 10 epoch không cải thiện (tối đa 60 epoch).
- **Chống rò rỉ dữ liệu:** chia 5 phần bằng StratifiedGroupKFold theo mẫu gốc. Mỗi video gốc cùng mọi bản tăng cường của nó luôn nằm trong cùng một phần, và độ chính xác kiểm định chỉ tính trên video gốc.
- **Hiệu chỉnh:** nhiệt độ softmax và ngưỡng từ chối được ước lượng trên dự đoán ngoài phần huấn luyện (out-of-fold).

## 3.5. Thêm ký hiệu mới không cần huấn luyện lại

Người dùng có thể quay vài mẫu của một ký hiệu chưa có trong bộ nhãn. Hệ thống biểu diễn mỗi mẫu bằng vector nhúng (embedding) từ các mô hình, kết hợp với thống kê đặc trưng của chuỗi, rồi so độ tương đồng cosin với nguyên mẫu của từng lớp. Ký hiệu mới chỉ được chọn khi độ tương đồng vượt ngưỡng hiệu chỉnh từ dữ liệu và cao hơn mọi lớp sẵn có. Trong đánh giá nội bộ (3 lần chia, cùng buổi quay), khi đăng ký 3 mẫu mỗi ký hiệu, hệ thống nhận đúng 90% mẫu của ký hiệu mới, trong khi độ chính xác trên các lớp sẵn có chỉ giảm từ 99,4% xuống 98,7%.

# 4. Kết quả

## 4.1. Kết quả kỹ thuật

| Chỉ số | Giá trị |
|---|---|
| Số lớp / video gốc / tổng mẫu huấn luyện | 33 / 451 / 1.485 |
| Độ chính xác kiểm định chéo 5 phần (trên video gốc) | **99,6%** ± 0,9% (các phần: 100; 100; 100; 97,8; 100%) |
| Macro-F1 | 99,6% |
| Khoảng tin cậy 95% của độ chính xác (bootstrap) | 98,9% – 100% |
| Độ chính xác top-3 | 99,8% |
| Số mẫu nhầm | 2/451 (c → a; cảm ơn → xin chào) |
| Epoch tốt nhất của các phần | 10 – 17 |

*Bảng 3. Kết quả kiểm định chéo của mô hình hiện tại.*

Các cặp lớp gần nhau nhất là cảm ơn – xin chào (độ chính xác phân biệt cặp 96,7%) và a – c (97,5%): đây là những cặp có hình dạng tay hoặc quỹ đạo tương đồng.

**Diễn giải trung thực:** mọi số liệu trên được đo trên dữ liệu do cùng một người ký, phần lớn trong một buổi quay. Kiểm định chéo vì vậy không đo được khả năng tổng quát hóa sang người ký, camera, ánh sáng và góc quay mới. Đây là giới hạn chính của đề tài.

*[Hình 1. Giao diện chiều thuận: hình ảnh camera (đã che mặt), chuỗi ký hiệu nhận diện được, câu ghép thành và xác suất các lớp cao nhất.]*

*[Hình 2. Giao diện chiều ngược: câu "xin chào" được tách thành chuỗi hình ký hiệu chữ cái ngón tay và thanh dấu.]*

## 4.2. Thực nghiệm tại Trung tâm

Sau khi báo cáo Hội đồng khoa học nhà trường (29/10/2026), được phê duyệt kế hoạch thực nghiệm (30/10) và nhận Thông báo phối hợp số 161/TB-TTHTPTGDHN (04/11), nhóm thực hiện ba đợt làm việc tại Trung tâm (Bảng 4).

| Đợt, thời gian | Thành phần | Nội dung | Kết quả ghi nhận |
|---|---|---|---|
| Chuẩn bị (29/10–04/11) | Ban Giám hiệu Trường FPT Hậu Giang; Ban Giám đốc Trung tâm | Báo cáo Hội đồng, phê duyệt kế hoạch, thống nhất phối hợp | Kế hoạch thực nghiệm; Thông báo phối hợp |
| Trao đổi (06/11) | Ông Nguyễn Kiến Trúc – Giám đốc; Bà Bùi Thị Hải Yến – Phó Giám đốc; giáo viên hướng dẫn | Trao đổi qua điện thoại về nội dung, quy trình, yêu cầu bảo mật | Biên bản 06/11: thống nhất chủ trương phối hợp |
| Làm việc trực tiếp (09/11) | Cô Nguyễn Thị Hồng Diễm – Giáo viên; nhóm nghiên cứu | Rà soát ký hiệu, thử nguyên mẫu, hiệu chỉnh kịch bản | Biên bản 09/11: giao diện và tra cứu ổn định; cần chỉnh động tác, góc quay, ánh sáng |
| Thực nghiệm (10/11) | Ban Giám đốc; Cô Trần Ngọc Mai – Trưởng phòng; Cô Lê Thị Ngọc Hân, Cô Nguyễn Thị Hồng Diễm – Giáo viên; 03 học sinh; nhóm nghiên cứu | Thực nghiệm có giám sát, họp rút kinh nghiệm | Biên bản 10/11: chiều ngược hỗ trợ tốt việc đánh vần; nhận diện đạt khoảng 70%, tốc độ đạt khoảng 50% theo đánh giá thăm dò |

*Bảng 4. Quá trình phối hợp và thực nghiệm tại Trung tâm.*

Tại hiện trường, chiều ngược hoạt động ổn định và được giáo viên đánh giá cao. Mức nhận diện khoảng 70% và tốc độ khoảng 50% là đánh giá thăm dò trên phiếu nhận xét đối với nguyên mẫu tại thời điểm đó, chịu ảnh hưởng của ánh sáng, góc camera, người ký mới và khác biệt tay thuận, vùng miền. Khoảng cách giữa kết quả phòng thí nghiệm và hiện trường chính là hiện tượng lệch bối cảnh quay nêu ở Mục 2.3. Sau thực nghiệm, nhóm đã bổ sung tăng cường mô phỏng góc máy và bối cảnh, mẫu âm giữ tư thế, cơ chế từ chối và chức năng thêm ký hiệu mới. Mô hình hiện tại **chưa được thực nghiệm lại tại Trung tâm**.

## 4.3. Đối chiếu tiêu chí

| STT | Tiêu chí | Kết quả và minh chứng | Mức độ |
|---|---|---|---|
| 1 | Tính sư phạm | Bộ chữ cái, thanh dấu, từ cơ bản theo Thông tư số 17/2020/TT-BGDĐT; giáo viên góp ý ngày 09/11 | Đạt |
| 2 | Minh bạch dữ liệu | 451 video gốc do nhóm tự quay, lưu kèm đặc trưng và khung xương | Đạt |
| 3 | Chiều ngược | Tách câu tiếng Việt thành chữ cái và thanh dấu; giáo viên và học sinh đánh giá dễ hiểu | Đạt |
| 4 | Chiều thuận | 99,6% trên kiểm định chéo; khoảng 70% tại hiện trường với nguyên mẫu trước | Đạt một phần, cần dữ liệu nhiều người ký |
| 5 | Chống rò rỉ | Chia theo mẫu gốc, đánh giá chỉ trên mẫu gốc | Đạt |
| 6 | Thời gian thực | Chạy trên CPU, không cần GPU; chưa đo lại độ trễ của mô hình hiện tại trên máy phổ thông | Đạt bước đầu |
| 7 | Dễ sử dụng | Biên bản 10/11: giáo viên và học sinh thao tác thuận lợi | Đạt |
| 8 | An toàn dữ liệu | Ảnh minh chứng đã che mặt; biên bản nêu yêu cầu bảo mật | Đạt |
| 9 | Chi phí thấp | Phần mềm mã nguồn mở (Python, PyTorch, MediaPipe, OpenCV, Next.js); dùng webcam và laptop sẵn có | Đạt |
| 10 | Khả năng hoàn thiện | Đã tiếp nhận góp ý; bổ sung chức năng thêm ký hiệu mới | Đạt |

*Bảng 5. Đối chiếu kết quả với 10 tiêu chí.*

## 4.4. An toàn dữ liệu và đạo đức

- Người tham gia tự nguyện, có giáo viên Trung tâm giám sát và có quyền dừng bất cứ lúc nào.
- Tuân thủ Bản cam kết bảo mật hình ảnh và an toàn thông tin: che mặt toàn bộ học sinh, không đăng tải lên mạng xã hội hay truyền thông, dùng mã ẩn danh cho giáo viên và học sinh, không đưa dữ liệu nhận dạng lên dịch vụ đám mây hoặc AI bên ngoài (khai báo tại Phụ lục VI), tiêu hủy dữ liệu gốc chậm nhất ngày 31/03/2027.
- Dữ liệu huấn luyện chỉ gồm video do nhóm tự quay; không dùng hình ảnh học sinh Trung tâm để huấn luyện.

# 5. Kết luận và hướng phát triển

Đề tài cho thấy tính khả thi của một hệ thống trí tuệ nhân tạo gọn nhẹ, chạy cục bộ, hỗ trợ người khiếm thính học ký hiệu nền tảng theo Thông tư số 17/2020/TT-BGDĐT của Bộ Giáo dục và Đào tạo và hướng tới đọc, viết tiếng Việt. Mô hình hiện tại nhận diện 33 lớp với độ chính xác 99,6% trong điều kiện quay ổn định, có cơ chế từ chối và cho phép thêm ký hiệu mới không cần huấn luyện lại. Chiều ngược được giáo viên Trung tâm đánh giá là hữu ích cho việc đánh vần.

Hướng phát triển:

1. **Dữ liệu nhiều người ký, nhiều bối cảnh**, đánh giá bằng cách giữ riêng người ký và buổi quay, để đo đúng độ chính xác khi sử dụng thực tế.
2. **Thực nghiệm lại tại Trung tâm** với mô hình hiện tại, kèm kiểm tra trước – sau (pre-test/post-test) về ghép vần và đọc viết.
3. **Mở rộng bộ ký hiệu** theo danh mục từ vựng chuẩn cho can thiệp sớm và tiểu học chuyên biệt; bổ sung người thuận tay trái và biến thể Tây Nam Bộ.
4. **Mô hình hóa thành tố thứ năm** (nét mặt, khẩu hình) để phân biệt các ký hiệu có cùng hình dạng tay.
5. **Chạy ngoại tuyến trên điện thoại và máy tính bảng** (mô hình đã xuất được sang định dạng ONNX).

# Tài liệu tham khảo

1. Bộ Giáo dục và Đào tạo (2020). *Thông tư số 17/2020/TT-BGDĐT ngày 29/6/2020 ban hành Quy định chuẩn quốc gia về ngôn ngữ ký hiệu cho người khuyết tật.*
2. Bộ Giáo dục và Đào tạo (2026). *Công văn số 7292/BGDĐT-GDPT ngày 15/10/2026 về việc triển khai Cuộc thi nghiên cứu khoa học, kỹ thuật cấp quốc gia dành cho học sinh THCS và THPT năm học 2026–2027.*
3. Cục Thống kê (2025). *Báo cáo kết quả Điều tra người khuyết tật năm 2023*; Ngân hàng Thế giới (2022). *Báo cáo giáo dục cho trẻ khuyết tật tại Việt Nam.*
4. Thu Thủy, Văn Bảo, Thanh Vân (2026). *Ứng dụng AI dành cho người khiếm thính (Dự án Your Voice).* Báo điện tử VTV News, 19/05/2026.
5. Cổng thông tin điện tử xã Tam Tiến, tỉnh Bắc Ninh (2026). *ChatSign – công nghệ AI giúp người khiếm thính "trò chuyện" dễ dàng hơn.* 22/05/2026.
6. Trường Đại học Cảnh sát nhân dân (2026). *Sẻ chia niềm vui ngày tựu trường cùng Trường Giáo dục chuyên biệt thành phố Cần Thơ.* 06/09/2026.
7. Lugaresi, C. et al. (2019). *MediaPipe: A Framework for Building Perception Pipelines.* arXiv:1906.08172.
8. Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal of Software Tools.
9. Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 32.
