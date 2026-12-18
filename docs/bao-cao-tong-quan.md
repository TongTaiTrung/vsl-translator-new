**STEMPETITION KHOA HỌC CÔNG NGHỆ**

**NĂM HỌC 2026 – 2027**

# BÁO CÁO TỔNG QUAN

## PHÁT TRIỂN HỆ THỐNG HỖ TRỢ GIAO TIẾP GIỮA NGÔN NGỮ KÝ HIỆU VIỆT NAM VÀ TIẾNG VIỆT ỨNG DỤNG TRÍ TUỆ NHÂN TẠO

**THÁNG 12 NĂM 2026**

---

# MỤC LỤC

**A\. Vấn đề nghiên cứu**

&nbsp;&nbsp;&nbsp;&nbsp;1\. Sự cấp thiết của đề tài

&nbsp;&nbsp;&nbsp;&nbsp;2\. Vấn đề nghiên cứu

&nbsp;&nbsp;&nbsp;&nbsp;3\. Phạm vi nghiên cứu

&nbsp;&nbsp;&nbsp;&nbsp;4\. Tiêu chí sản phẩm

**B\. Thiết kế và phương pháp**

&nbsp;&nbsp;&nbsp;&nbsp;1\. Phương pháp nghiên cứu

&nbsp;&nbsp;&nbsp;&nbsp;2\. Nguyên lý hoạt động và dữ liệu tự xây dựng

**C\. Thực hiện: chế tạo và kiểm tra**

&nbsp;&nbsp;&nbsp;&nbsp;1\. Khảo sát nhu cầu và đối chiếu Thông tư 17

&nbsp;&nbsp;&nbsp;&nbsp;2\. Quá trình phát triển qua ba phiên bản

&nbsp;&nbsp;&nbsp;&nbsp;3\. Kiến trúc kỹ thuật của phiên bản hiện tại

&nbsp;&nbsp;&nbsp;&nbsp;4\. Triển khai thực nghiệm tại Trung tâm

**D\. Kết quả, kết luận và đề xuất**

&nbsp;&nbsp;&nbsp;&nbsp;1\. Đối chiếu 10 tiêu chí sản phẩm

&nbsp;&nbsp;&nbsp;&nbsp;2\. Kết quả kỹ thuật

&nbsp;&nbsp;&nbsp;&nbsp;3\. Giới hạn nghiên cứu

&nbsp;&nbsp;&nbsp;&nbsp;4\. An toàn dữ liệu và đạo đức

&nbsp;&nbsp;&nbsp;&nbsp;5\. Kết luận và kiến nghị

**E\. Tài liệu tham khảo**

---

# A. VẤN ĐỀ NGHIÊN CỨU

## 1. Sự cấp thiết của đề tài

Giao tiếp là điều kiện nền tảng để người khiếm thính học tập, sinh hoạt và hòa nhập xã hội. Tuy nhiên, với người khiếm thính mới bắt đầu tiếp cận ngôn ngữ hoặc chưa có điều kiện học tập có hệ thống, rào cản đầu tiên không chỉ là thiếu công cụ phiên dịch tức thời ngoài đời sống, mà nằm ở việc người học chưa nắm vững hệ thống ký hiệu chuẩn tương ứng với bảng chữ cái, thanh dấu, quy tắc ghép vần và vốn từ giao tiếp cơ bản của tiếng Việt. Nếu thiếu nền tảng này, người học khó chuyển tiếp sang năng lực đọc, viết và sử dụng các kênh giao tiếp văn bản phổ thông.

Các tư liệu rà soát đến ngày 01/10/2026 cho thấy nhu cầu hỗ trợ giao tiếp hòa nhập rất cấp thiết:

- Tại địa phương, Trường Giáo dục chuyên biệt thành phố Cần Thơ ghi nhận 69 trẻ khiếm thính trong năm học 2026–2027 (Trường Đại học Cảnh sát nhân dân, “Sẻ chia niềm vui ngày tựu trường cùng Trường Giáo dục chuyên biệt thành phố Cần Thơ”, đăng ngày 06/09/2026).
- Trung tâm Hỗ trợ phát triển giáo dục hòa nhập Hậu Giang có 31 học viên, gồm 8 học viên khiếm thị và 23 học viên có nhu cầu hỗ trợ liên quan đến khiếm thính và giao tiếp hòa nhập (thông tin do Trung tâm cung cấp).
- Trên phạm vi rộng, Điều tra người khuyết tật năm 2023 (công bố năm 2025) ghi nhận tỷ lệ khuyết tật nghe từ 16 tuổi trở lên là 2,21% cả nước và 2,20% tại Đồng bằng sông Cửu Long; Ngân hàng Thế giới (2022) nêu ước tính khoảng 116.000 trẻ điếc và nghe kém tại Việt Nam.
- Về chuẩn giáo dục, Thông tư số 17/2020/TT-BGDĐT ngày 29/6/2020 của Bộ Giáo dục và Đào tạo ban hành Quy định chuẩn quốc gia về ngôn ngữ ký hiệu cho người khuyết tật, xác định năm thành tố của ký hiệu: vị trí, hình dạng bàn tay, chuyển động, chiều hướng và diễn tả không bằng tay.

## 2. Vấn đề nghiên cứu

Nghiên cứu tổng quan các giải pháp được truyền thông giới thiệu trong năm 2026 như dự án Your Voice (Báo điện tử VTV News phản ánh ngày 19/05/2026) và ChatSign (Cổng thông tin điện tử xã Tam Tiến, tỉnh Bắc Ninh phản ánh ngày 22/05/2026) cho thấy các công trình trên hướng đến bài toán phiên dịch hai chiều hội thoại tức thời trong giao tiếp đời sống (khám bệnh, thủ tục hành chính, du lịch). Hướng tiếp cận này đòi hỏi kho ngữ liệu dịch câu lớn, xử lý ngữ cảnh phức tạp và mặc định người dùng đã có vốn ngôn ngữ hoàn chỉnh.

**Khoảng trống và sự khác biệt của đề tài.** Thay vì đặt mục tiêu dịch mọi câu hội thoại tự do, đề tài giải quyết bài toán giáo dục nền tảng như một “cây cầu biết chữ” bám sát Thông tư 17/2020/TT-BGDĐT. Hệ thống hỗ trợ người mới học từng bước nhận biết ký hiệu chuẩn, làm chủ chữ cái ngón tay, các thanh dấu, cách ghép vần và vốn từ cơ bản để tiến tới biết đọc, biết viết tiếng Việt. Khi người học đã đạt năng lực biết chữ, họ có thể sử dụng tin nhắn, bàn phím và văn bản phổ thông để tiếp tục giao tiếp với cộng đồng; nhiệm vụ hỗ trợ nền tảng của dự án đến đây được xem là hoàn thành. Dịch hội thoại mở và thay thế giáo viên hoặc người phiên dịch không thuộc phạm vi nghiên cứu.

**Câu hỏi nghiên cứu trọng tâm:**

- Hệ thống tự học dựa trên trí tuệ nhân tạo có thể hỗ trợ người học nhận biết, quan sát và luyện đúng các ký hiệu nền tảng theo Thông tư 17 như thế nào?
- Bộ dữ liệu do nhóm học sinh tự quay và tự huấn luyện cần được thiết kế, trích xuất đặc trưng và kiểm soát chia tập ra sao để phản ánh các thành tố ký hiệu và tránh rò rỉ dữ liệu?
- Nguyên mẫu vận hành ra sao trên máy tính phổ thông và điện thoại, và được lãnh đạo, giáo viên, học sinh tại Trung tâm chuyên biệt đánh giá như thế nào?

## 3. Phạm vi nghiên cứu

- **Chuẩn nội dung:** Bám theo bảng chữ cái ngón tay, các thanh dấu, dấu phụ và bộ từ giao tiếp nền tảng theo Thông tư 17/2020/TT-BGDĐT. Phiên bản hiện tại nhận diện 39 ký hiệu: 22 chữ cái ngón tay (chưa có chữ q), 8 ký hiệu thanh dấu và dấu phụ, 9 từ giao tiếp.
- **Chức năng nguyên mẫu:** Chiều thuận nhận diện cử chỉ trước camera trong bộ nhãn đóng để đưa phản hồi tham khảo, kèm cơ chế từ chối khi không chắc chắn; chiều ngược tách câu tiếng Việt (gõ hoặc nói) thành chuỗi ảnh chữ cái ngón tay và thanh dấu, hỗ trợ ghép vần, đánh vần.
- **Nền tảng chạy:** Ứng dụng web chạy trên trình duyệt của máy tính hoặc điện thoại; phần nhận diện bằng mô hình học máy chạy trên máy chủ (laptop của nhóm), thiết bị kết nối qua mạng nội bộ hoặc internet.
- **Điểm kết thúc:** Hướng đến năng lực ký hiệu nền tảng, đọc và viết tiếng Việt; không thay thế giáo viên chuyên biệt, người phiên dịch hoặc đánh giá chuyên môn về học sinh.
- **Đạo đức và bảo mật:** Dữ liệu tự quay để huấn luyện được tách riêng khỏi dữ liệu thử nghiệm tại Trung tâm; tuyệt đối che mặt học sinh, dùng mã ẩn danh và không đưa hình ảnh lên truyền thông.

## 4. Tiêu chí sản phẩm

Căn cứ Thông tư 17/2020/TT-BGDĐT và yêu cầu triển khai tại cơ sở giáo dục, nhóm xác lập 10 tiêu chí đánh giá sản phẩm:

| STT | Tiêu chí chính | Yêu cầu cụ thể | Cách kiểm chứng |
|---|---|---|---|
| 1 | Tính sư phạm và bám chuẩn | Bám sát danh mục chữ cái ngón tay, thanh dấu và từ cơ bản theo Thông tư 17/2020/TT-BGDĐT. | Thẩm định bộ ký hiệu bởi giáo viên chuyên biệt trước thực nghiệm. |
| 2 | Minh bạch dữ liệu tự thu | Dữ liệu huấn luyện do nhóm học sinh tự quay webcam và tự gán nhãn, không dùng tập dữ liệu trôi nổi. | Lưu trữ video gốc và file đặc trưng kèm thông tin phiên quay. |
| 3 | Hỗ trợ học đọc – viết (chiều ngược) | Tách câu tiếng Việt thành chữ cái và thanh dấu, hiển thị ảnh ký hiệu tương ứng hỗ trợ ghép vần. | Kiểm thử chức năng tra cứu – tách chữ – hiển thị ảnh trên giao diện. |
| 4 | Nhận diện bộ nhãn đóng (chiều thuận) | Trích xuất khung xương MediaPipe, chuẩn hóa bất biến vị trí/tỉ lệ, phân loại đúng ký hiệu trong bộ nhãn đã học và từ chối khi không chắc. | Đo tỷ lệ đúng, sai, không nhận diện trên dữ liệu mô hình chưa được học. |
| 5 | Kiểm soát chống rò rỉ dữ liệu | Chia tập theo video gốc trước khi tăng cường; mẫu tổng hợp không bao giờ nằm trong tập kiểm tra. | Kiểm tra quy trình chia tập trong mã nguồn và log huấn luyện. |
| 6 | Phản hồi thời gian thực không cần GPU | Mô hình gọn, máy chủ chạy trên CPU laptop phổ thông; trích xuất khung xương chạy ngay trên trình duyệt. | Đo độ trễ từ lúc chụp khung hình đến lúc có kết quả. |
| 7 | Tính dễ sử dụng và tiếp cận | Giao diện hiển thị khung xương, độ tin cậy, phụ đề và hình minh họa rõ ràng; dùng được trên điện thoại. | Phiếu đánh giá của giáo viên và phản hồi ngắn của học sinh. |
| 8 | An toàn dữ liệu và đạo đức AI | Che mặt học sinh, mã ẩn danh (GV.., HS..), không gửi ảnh/video ra khỏi thiết bị, không đăng tải truyền thông. | Cam kết bảo mật hình ảnh; phiếu đồng ý tham gia; biên bản rút kinh nghiệm. |
| 9 | Chi phí triển khai thấp | Xây dựng trên thư viện mã nguồn mở, tận dụng webcam/điện thoại và laptop có sẵn. | Vận hành thử nghiệm trên laptop cá nhân. |
| 10 | Khả năng hoàn thiện theo phản hồi | Ghi nhận góp ý (biến thể vùng miền, tay thuận, góc quay, ánh sáng) để nâng cấp. | Biên bản rút kinh nghiệm và báo cáo phân tích kỹ thuật. |

# B. THIẾT KẾ VÀ PHƯƠNG PHÁP

## 1. Phương pháp nghiên cứu

Nghiên cứu kết hợp phương pháp nghiên cứu ứng dụng, nghiên cứu và phát triển phần mềm và thực nghiệm sư phạm thăm dò:

- **Nghiên cứu tài liệu:** Đối chiếu Thông tư 17/2020/TT-BGDĐT, số liệu người khiếm thính và các giải pháp trí tuệ nhân tạo hỗ trợ giao tiếp (Your Voice, ChatSign) để xác định khoảng trống nghiên cứu.
- **Nghiên cứu phát triển:** Nhóm học sinh tự xây dựng mã nguồn, tự quay dữ liệu qua webcam, tự huấn luyện toàn bộ mô hình trên máy tính cá nhân và kiểm thử lặp qua ba phiên bản phát triển.
- **Phương pháp chuyên gia:** Tham vấn lãnh đạo và giáo viên giảng dạy tại Trung tâm Hỗ trợ phát triển giáo dục hòa nhập Hậu Giang để rà soát tính đúng và phù hợp vùng miền của bộ ký hiệu.
- **Thực nghiệm thăm dò có kiểm soát:** Triển khai 03 lần tiếp xúc và thực nghiệm tại Trung tâm trong khoảng 06/11–10/11/2026 dưới sự giám sát trực tiếp của giáo viên (trên nguyên mẫu phiên bản 1).
- **Phân tích định lượng và định tính:** Đánh giá mô hình bằng kiểm định chéo theo nhóm video gốc, ma trận nhầm lẫn, mô phỏng sử dụng thực tế (phát lại video qua đúng luồng xử lý của ứng dụng); tách riêng với phản hồi thăm dò và góp ý chuyên môn tại hiện trường.

## 2. Nguyên lý hoạt động và dữ liệu tự xây dựng

Nguyên mẫu vận hành theo chu trình học tập 5 bước: (1) Chọn nội dung chữ cái, thanh dấu hoặc từ giao tiếp theo Thông tư 17 → (2) Quan sát tư liệu mẫu → (3) Thực hành cử chỉ trước camera → (4) Trích xuất khung xương bằng MediaPipe, tính đặc trưng bất biến và phân loại bằng mạng học sâu → (5) Hiển thị phản hồi tham khảo và liên hệ với chữ viết tiếng Việt.

Toàn bộ dữ liệu nhận diện do 2–3 thành viên trong nhóm tự ký, tự quay bằng webcam và tự gán nhãn. Bộ dữ liệu phiên bản hiện tại gồm **521 video gốc của 39 lớp** ký hiệu, số video mỗi lớp từ 5 đến 30 (10 lớp mới có 5 video: b, e, l, o, v, tôi, dấu sắc, dấu huyền, dấu â/ô/ê, dấu ơ/ư). Video được thu ở khoảng 15 khung hình/giây, mỗi ký hiệu dài khoảng 2 giây.

# C. THỰC HIỆN: CHẾ TẠO VÀ KIỂM TRA

Quá trình thực hiện đề tài diễn ra từ 01/10/2026 đến 18/12/2026 qua 06 giai đoạn: (1) khảo sát nhu cầu và đối chiếu Thông tư 17; (2) xây dựng phiên bản 1 và báo cáo Hội đồng trường (29/10); (3) chuẩn bị phối hợp với Trung tâm (30/10–04/11); (4) 03 đợt tiếp xúc, thực nghiệm tại Trung tâm (06/11–10/11); (5) thử nghiệm phiên bản 2 và tự kiểm toán dữ liệu (10/11–12/11); (6) tái cấu trúc thành phiên bản 3 hiện tại dựa trên góp ý thực địa (18/11–18/12).

*[Chèn biểu đồ Gantt tiến độ 06 giai đoạn]*

## 1. Khảo sát nhu cầu và đối chiếu Thông tư 17

Nhóm thu thập số liệu thực trạng tại địa phương và đối chiếu chuẩn quốc gia Thông tư 17/2020/TT-BGDĐT (Bảng 1), đồng thời hoàn tất hồ sơ phê duyệt rủi ro và cam kết liêm chính nghiên cứu ngày 01/10/2026.

| Phạm vi | Số liệu ghi nhận | Nguồn đối chiếu | Ý nghĩa |
|---|---|---|---|
| Trường GDCB TP. Cần Thơ | 69 trẻ khiếm thính (năm học 2026–2027) | Tư liệu rà soát đến 01/10/2026 | Xác nhận nhu cầu học ký hiệu chuẩn ở bậc phổ thông. |
| Trung tâm HTPTGDHN Hậu Giang | 23/31 học viên cần hỗ trợ giao tiếp hòa nhập (8 khiếm thị) | Khảo sát ban đầu tại đơn vị phối hợp | Chọn địa bàn thực nghiệm phù hợp và thiết kế phiếu an toàn. |
| ĐBSCL & toàn quốc | 2,20% ĐBSCL; 2,21% cả nước (≥16 tuổi); ~116.000 trẻ điếc/nghe kém | Tổng cục Thống kê (2025); Ngân hàng Thế giới (2022) | Định vị bài toán giáo dục nền tảng: biết chữ để hòa nhập văn bản. |
| Chuẩn chuyên môn | 05 thành tố ký hiệu (vị trí, hình tay, chuyển động, hướng, diễn tả không bằng tay) | Thông tư 17/2020/TT-BGDĐT (29/6/2020) | Làm căn cứ thiết kế bộ nhãn và ghi nhận giới hạn về biểu cảm. |

*Bảng 1. Tổng hợp số liệu khảo sát nhu cầu thực tế và căn cứ chuyên môn.*

## 2. Quá trình phát triển qua ba phiên bản

- **Phiên bản 1 (báo cáo Hội đồng trường 29/10, dùng khi thực nghiệm tại Trung tâm):** 8 lớp ký hiệu động (cảm ơn, xin chào, tôi, khỏe, khó chịu, tạm biệt, tỉnh thành, địa chỉ), 480 video, chuỗi 12 khung hình × 356 đặc trưng, mô hình BiGRU + Attention (157.069 tham số). Tập dữ liệu chia 70/15/15 và chỉ tăng cường trên tập huấn luyện. Giao diện có mô-đun tra cứu ảnh chữ cái ngón tay và thanh dấu.
- **Phiên bản 2 (thử nghiệm nội bộ 10–12/11):** mở rộng lên 38 lớp, 24 khung hình × 296 đặc trưng. Khi thử sinh 1.200 mẫu tổng hợp bằng SMOTE, nhóm tự phát hiện 87,5% mẫu kiểm định trùng nguồn với mẫu huấn luyện, nên **loại bỏ chỉ số 99,61% kiểm định chéo** vì bị rò rỉ dữ liệu. Bài học này trở thành nguyên tắc của phiên bản 3: mọi mẫu tăng cường đi cùng nhóm với video gốc của nó.
- **Phiên bản 3 (hiện tại, 18/11–18/12):** viết lại toàn bộ trên PyTorch theo góp ý thực địa (ánh sáng, góc quay, tốc độ, tay thuận). Các thay đổi chính được trình bày ở mục 3.

| Hạng mục | Phiên bản 1 | Phiên bản 3 (hiện tại) |
|---|---|---|
| Số lớp | 8 từ động | 39 (22 chữ cái, 8 thanh dấu/dấu phụ, 9 từ) |
| Dữ liệu gốc | 480 video | 521 video (5–30 video/lớp) |
| Khung hình chuẩn hóa | 720×720 | 1280×1280 |
| Đầu vào mô hình | 12 khung × 356 đặc trưng | 30 khung × 480 đặc trưng |
| Mô hình | 1 mạng BiGRU + Attention (157.069 tham số) | Tổ hợp 6 mạng, mỗi mạng 480.435 tham số |
| Chia tập | Phân tầng 70/15/15 | Kiểm định chéo 5 phần theo nhóm video gốc |
| Từ chối khi không chắc | Không | Có (ngưỡng tin cậy và khoảng cách xác suất) |
| Giao diện | Web cục bộ trên laptop | Web app chạy được trên máy tính và điện thoại |

*Bảng 2. So sánh phiên bản 1 và phiên bản hiện tại.*

## 3. Kiến trúc kỹ thuật của phiên bản hiện tại

### 3.1. Luồng xử lý tổng quát

Khung hình camera → đưa về khung vuông 1280×1280 (giữ tỉ lệ, đệm nền đen) → MediaPipe Pose (33 điểm cơ thể) và Hand Landmarker (21 điểm mỗi bàn tay) → **383 đặc trưng mỗi khung hình** → chuẩn hóa chuỗi về **30 khung × 480 đặc trưng** → tổ hợp mô hình phân loại → hiệu chỉnh xác suất và quyết định chấp nhận/từ chối → bỏ phiếu theo thời gian để chốt từ.

*[Chèn sơ đồ luồng xử lý]*

### 3.2. Đặc trưng khung xương bám theo các thành tố ký hiệu

Thay vì đưa tọa độ thô vào mô hình, nhóm thiết kế các nhóm đặc trưng gắn với thành tố ký hiệu trong Thông tư 17. Tọa độ được tính trong hệ quy chiếu thân người (gốc giữa hai vai, chia cho độ rộng vai) nên ít phụ thuộc vào vị trí đứng và khoảng cách tới camera.

| Thành tố (Thông tư 17) | Nhóm đặc trưng | Số cột |
|---|---|---|
| Vị trí | Vị trí bàn tay so với thân; vector bàn tay – mũi; tiếp xúc tay – cơ thể; tiếp xúc giữa hai tay; vector giữa hai tay | 18 + 12 + 22 + 4 + 3 |
| Hình dạng bàn tay | Hình dạng tay; 20 điểm ngón tay trong hệ tọa độ lòng bàn tay; góc gập từng khớp ngón; độ khép vòng ngón cái – ngón trỏ | 76 + 120 + 90 + 16 |
| Chiều hướng | Hướng lòng bàn tay và ngón tay | 18 |
| Chuyển động | Vận tốc; biên độ cú vẩy ngắn; hình dạng quỹ đạo đầu ngón trỏ | 39 + 12 + 46 |
| Khác | Cỡ bàn tay (ước lượng độ sâu); cờ có/không có tay | 2 + 2 |

*Bảng 3. Các nhóm đặc trưng của phiên bản hiện tại.*

Một số đặc trưng được thêm sau khi phân tích các cặp ký hiệu hay bị nhầm:

- **Góc gập khớp ngón** tách u với dấu â/ô/ê, i với dấu ơ/ư (khác nhau ở độ móc ngón).
- **Độ khép vòng ngón cái – ngón trỏ** tách o (vòng kín) với c (vòng hở).
- **Biên độ cú vẩy ngắn** giúp nhận ra dấu sắc, huyền, nặng (chuyển động chỉ kéo dài khoảng 4/30 khung hình).
- **Hình dạng quỹ đạo đầu ngón trỏ** tách dấu ă (⌣), dấu hỏi và dấu ngã (∿), vốn có cùng hình tay.
- **Tiếp xúc tay – ngực** (giảm trọng số trục sâu vốn nhiễu) tách “tôi” với chữ m.
- Bàn tay buông thấp dưới ngưỡng được coi là tay nghỉ và bị loại, giống nhau lúc huấn luyện và lúc chạy thật.

### 3.3. Mô hình và huấn luyện

- **Kiến trúc:** mỗi nhóm đặc trưng có một nhánh đầu vào riêng, sau đó qua 2 khối tích chập đa tỉ lệ thời gian kết hợp GRU hai chiều và lớp gộp chú ý (attention pooling). Tổ hợp gồm 5 mô hình của 5 phần kiểm định chéo và 1 mô hình huấn luyện trên toàn bộ dữ liệu.
- **Chống rò rỉ dữ liệu:** kiểm định chéo theo nhóm (StratifiedGroupKFold) với nhóm là video gốc; mẫu tăng cường luôn cùng nhóm với video gốc của nó; chỉ số kiểm định chỉ tính trên video gốc; không tăng cường từ một mẫu đã tăng cường.
- **Tăng cường mô phỏng góc quay khác:** từ tọa độ khung xương gốc, hệ thống mô phỏng camera xoay, cao/thấp hơn, xa/gần, cỡ tay và vị trí ký khác nhau, rồi tính lại đặc trưng (đáp ứng góp ý về góc quay ở thực địa). Tổng cộng 3.900 mẫu huấn luyện từ 521 video gốc.
- **Mẫu âm “giữ yên”:** với 15 ký hiệu có chuyển động, hệ thống tạo các bản chỉ giữ tư thế (không có chuyển động) và dạy mô hình không tự tin với chúng, để mô hình không nhận một ký hiệu động chỉ từ một khung hình tĩnh.
- **Tay lạ xuất hiện trong khung:** khi huấn luyện, hệ thống chèn ngẫu nhiên bàn tay của mẫu khác để mô hình không bị nhiễu khi có tay thứ hai.
- **Hiệu chỉnh và từ chối:** xác suất được hiệu chỉnh nhiệt độ (temperature scaling) trên dự đoán ngoài tập; kết quả bị từ chối nếu độ tin cậy thấp (`low_confidence`) hoặc hai lớp đứng đầu quá sát nhau (`ambiguous`, khoảng cách < 0,08).
- Toàn bộ quá trình huấn luyện chạy trên máy tính cá nhân của nhóm.

### 3.4. Ứng dụng web và chạy trên điện thoại

- **Chiều thuận:** ứng dụng web chạy trên trình duyệt. MediaPipe chạy ngay trên thiết bị (máy tính hoặc điện thoại); chỉ tọa độ khung xương (~2,7 KB mỗi khung hình) được gửi tới máy chủ của nhóm, **không gửi ảnh hay video**. Máy chủ tính đặc trưng, chạy mô hình trên CPU và trả về kết quả. Giao diện hiển thị khung xương, trạng thái, độ tin cậy, phụ đề các từ vừa ký và đọc kết quả bằng giọng nói tiếng Việt.
- **Chọn đúng người ký:** hệ thống dò khuôn mặt để khóa vào người ở gần giữa khung hình nhất, bỏ qua tay của người khác đi ngang.
- **Trên điện thoại:** giao diện riêng cho màn hình cảm ứng (camera toàn màn hình, đổi camera trước/sau); thiết bị kết nối với máy chủ qua mạng nội bộ (Wi-Fi) hoặc qua internet bằng đường hầm bảo mật. Vì điện thoại thường xử lý chậm hơn, cửa sổ dự đoán được tính theo thời gian (2 giây) thay vì số khung hình.
- **Chiều ngược:** người dùng gõ hoặc nói một câu tiếng Việt; hệ thống tách thành chuỗi ảnh chữ cái ngón tay và thanh dấu, dấu phụ (32 ảnh ký hiệu) để học sinh tập đánh vần, ghép vần.
- **Ghép câu (tùy chọn):** các từ đã nhận diện có thể được ghép thành câu tự nhiên bằng mô hình ngôn ngữ lớn, chỉ khi người dùng tự nhập khóa API; nếu không, các từ được ghép nối tiếp nhau.
- **Thêm ký hiệu mới (thử nghiệm):** giáo viên có thể ghi vài mẫu cho một ký hiệu chưa có trong bộ nhãn; hệ thống so khớp theo độ tương đồng với các mẫu đã ghi mà không cần huấn luyện lại. Mẫu được lưu trên trình duyệt của người dùng.
- **Nhận diện liên tục (thử nghiệm):** cho phép ký liền nhiều ký hiệu (ví dụ đánh vần một từ) thay vì hạ tay sau mỗi ký hiệu.

*[Chèn ảnh giao diện chiều thuận, chiều ngược và giao diện điện thoại của phiên bản hiện tại]*

## 4. Triển khai thực nghiệm tại Trung tâm

Sau khi báo cáo Hội đồng trường (29/10), được phê duyệt Kế hoạch thực nghiệm (30/10) và nhận Thông báo phối hợp số 161/TB-TTHTPTGDHN (04/11), nhóm tiến hành 03 đợt làm việc tại Trung tâm HTPTGDHN Hậu Giang (Bảng 4). Các đợt này sử dụng **nguyên mẫu phiên bản 1**.

| Đợt & thời gian | Thành phần tham gia | Nội dung thực hiện chính | Minh chứng & ghi nhận thực tế |
|---|---|---|---|
| Chuẩn bị (29/10–04/11) | Ban Giám hiệu Trường FPT Hậu Giang; Ban Giám đốc Trung tâm | Báo cáo Hội đồng, phê duyệt kế hoạch và thống nhất phối hợp. | Kế hoạch thực nghiệm; Thông báo phối hợp của Trung tâm. |
| Trao đổi (06/11, 09h00) | Ông Nguyễn Kiến Trúc – Giám đốc; Bà Bùi Thị Hải Yến – Phó Giám đốc; giáo viên hướng dẫn | Trao đổi qua điện thoại; thống nhất nội dung, quy trình và yêu cầu bảo mật. | Biên bản ngày 06/11: Trung tâm thống nhất chủ trương phối hợp. |
| Làm việc trực tiếp (09/11, 07h30) | Cô Nguyễn Thị Hồng Diễm – Giáo viên; đoàn nghiên cứu | Rà soát ký hiệu, thử nguyên mẫu bước đầu và hiệu chỉnh kịch bản. | Biên bản ngày 09/11: giao diện, tra cứu ổn định; cần chỉnh động tác, góc quay và ánh sáng. |
| Thực nghiệm (10/11/2026) | Ông Nguyễn Kiến Trúc – Giám đốc; Bà Bùi Thị Hải Yến – Phó Giám đốc; Cô Trần Ngọc Mai – Trưởng phòng; Cô Lê Thị Ngọc Hân và Cô Nguyễn Thị Hồng Diễm – Giáo viên; 03 học sinh; đoàn nghiên cứu | Thực nghiệm có giám sát; ghi nhận kết quả và họp rút kinh nghiệm. | Biên bản ngày 10/11: tra cứu hỗ trợ đánh vần; nhận diện thăm dò khoảng 70%, tốc độ khoảng 50%. |

*Bảng 4. Quá trình phối hợp và 03 đợt thực nghiệm tại Trung tâm HTPTGDHN Hậu Giang (nguyên mẫu phiên bản 1).*

**Ghi nhận hiện trường.** Chiều tra cứu ảnh chữ cái/thanh dấu hoạt động ổn định, giáo viên đánh giá cao hướng đi giúp học sinh biết chữ. Trên phiếu nhận xét thăm dò, độ chính xác nhận diện cử chỉ của phiên bản 1 đạt khoảng 70% và tốc độ phản hồi khoảng 50% do ánh sáng, góc camera và khác biệt cử chỉ vùng miền/tay thuận. Các góp ý này là cơ sở trực tiếp cho phiên bản 3: tăng cường mô phỏng góc quay, chuẩn hóa khung hình lớn hơn, cơ chế từ chối, giảm thời gian chốt từ và chạy được trên điện thoại. **Phiên bản 3 chưa được thực nghiệm lại tại Trung tâm**; đây là việc ưu tiên của giai đoạn tiếp theo.

# D. KẾT QUẢ, KẾT LUẬN VÀ ĐỀ XUẤT

## 1. Đối chiếu 10 tiêu chí sản phẩm

| TT | Tiêu chí | Kết quả thực tế & minh chứng | Mức độ đạt |
|---|---|---|---|
| 1 | Tính sư phạm & bám chuẩn | 22 chữ cái ngón tay, 8 thanh dấu/dấu phụ và 9 từ cơ bản theo Thông tư 17; bộ ký hiệu được giáo viên Trung tâm góp ý ngày 09/11. Còn thiếu chữ q. | [ĐẠT MỘT PHẦN] |
| 2 | Minh bạch dữ liệu tự thu | 100% dữ liệu do nhóm tự quay: 521 video gốc, lưu video gốc, đặc trưng và tọa độ khung xương kèm thông tin phiên quay. | [ĐẠT] |
| 3 | Hỗ trợ học đọc – viết (chiều ngược) | Tách câu tiếng Việt (gõ hoặc nói) thành chuỗi ảnh chữ cái/thanh dấu; giáo viên và học sinh đánh giá dễ hiểu ở đợt thực nghiệm phiên bản 1. | [ĐẠT] |
| 4 | Nhận diện bộ nhãn đóng (chiều thuận) | Phiên bản 3: 99,2% trên dữ liệu nội bộ (kiểm định chéo, người ký và phiên quay giống dữ liệu huấn luyện). Phiên bản 1 tại thực địa: ~70%. | [THĂM DÒ] (chưa kiểm chứng thực địa với bản hiện tại) |
| 5 | Kiểm soát chống rò rỉ dữ liệu | Chia tập theo nhóm video gốc, mẫu tăng cường cùng nhóm với gốc, chỉ số chỉ tính trên video gốc; đã loại bỏ chỉ số 99,61% bị rò rỉ ở phiên bản 2. | [ĐẠT] (theo video gốc; chưa tách được theo người ký) |
| 6 | Phản hồi thời gian thực không cần GPU | Đo trên máy phát triển: ~50 ms từ lúc chụp khung hình tới lúc có kết quả, máy chủ ~18 ms mỗi lần dự đoán trên 1 luồng CPU. Điện thoại có thể chậm hơn (dưới 15 khung hình/giây). | [ĐẠT KỸ THUẬT] (chưa đo tại hiện trường) |
| 7 | Tính dễ sử dụng và tiếp cận | Phiên bản 1 được giáo viên và học sinh thao tác thuận lợi (biên bản 10/11). Phiên bản 3 bổ sung giao diện điện thoại, phụ đề, giọng nói. | [ĐẠT VỚI BẢN 1] (bản 3 chưa được đánh giá) |
| 8 | An toàn dữ liệu và đạo đức AI | Ảnh minh chứng đã che mặt; không gửi ảnh/video ra khỏi thiết bị; mã ẩn danh; không đăng truyền thông. | [ĐẠT] |
| 9 | Chi phí triển khai thấp | Phần mềm 0 đồng (Python, PyTorch, MediaPipe, OpenCV, Next.js), tận dụng laptop, webcam và điện thoại sẵn có. | [ĐẠT] |
| 10 | Khả năng hoàn thiện theo phản hồi | Góp ý về góc quay, ánh sáng, tốc độ đã được đưa vào phiên bản 3; góp ý về tay thuận và biến thể vùng miền chưa được xử lý. | [ĐẠT MỘT PHẦN] |

*Bảng 5. Đối chiếu 10 tiêu chí sản phẩm theo kết quả thực tế.*

## 2. Kết quả kỹ thuật

Tất cả số liệu dưới đây được đo trên dữ liệu do chính nhóm quay. Mô hình chưa được học các video dùng để kiểm tra, nhưng người ký, phông nền và phiên quay giống dữ liệu huấn luyện, nên đây là **mức trần trong điều kiện quen thuộc**, không phải độ chính xác khi dùng thật.

| Phép đo | Điều kiện | Kết quả |
|---|---|---|
| Nhận diện từng ký hiệu (39 lớp) | Kiểm định chéo 5 phần theo nhóm video gốc, tính trên 521 video gốc | Độ chính xác 99,2% (độ lệch giữa các phần ±1,1%); F1 trung bình 0,991; 4 lỗi nhầm (bạn→d, c→a, cảm ơn→xin chào, d→l) |
| Mô phỏng dùng thật | Phát lại 421 video qua đúng luồng xử lý của ứng dụng, có giả lập giơ/hạ tay, mô hình chưa học các video đó | Chế độ chuẩn: 417/421 đúng (99,0%). Chế độ nhanh: 96,9%, chủ yếu nhầm dấu ă ↔ dấu hỏi |
| Nhận diện liên tục (thử nghiệm) | Mô phỏng: 92 chuỗi ghép từ các video rời của nhóm, ở 6 tốc độ ký; không thay thế video ký tự nhiên | Tỷ lệ lỗi từ (WER) 3,8%; 83,3% chuỗi đúng hoàn toàn. Ký chậm (2 giây/ký hiệu) lỗi nhiều hơn (WER 7,1%) |
| Thêm ký hiệu mới (thử nghiệm) | Đo trên bộ 33 lớp trước đó: giữ lại một số lớp làm “ký hiệu mới”, mẫu đăng ký và mẫu kiểm tra cùng phiên quay | Nhận đúng 80% với 1 mẫu, 90% với 3 mẫu mỗi ký hiệu |
| Độ trễ | Máy phát triển của nhóm | ~50 ms mỗi khung hình (gồm MediaPipe trên trình duyệt); máy chủ ~18 ms mỗi lần dự đoán. Thời gian chốt một từ khoảng 0,8–1,5 giây tùy mức tốc độ |

*Bảng 6. Kết quả kỹ thuật của phiên bản hiện tại.*

Nhóm phân biệt rõ hai tầng số liệu: các mức 96–99% phản ánh khả năng của mô hình trên dữ liệu nội bộ trong điều kiện ổn định; còn kết quả thực địa duy nhất hiện có là khoảng 70% chính xác của phiên bản 1 với người ký mới, góc máy và ánh sáng khác. Khoảng cách giữa hai tầng này là lý do nhóm coi thực nghiệm lại phiên bản 3 tại Trung tâm là việc ưu tiên.

*[Chèn ma trận nhầm lẫn và ảnh giao diện của phiên bản hiện tại]*

## 3. Giới hạn nghiên cứu

- **Ít người ký, ít phiên quay:** dữ liệu do 2–3 thành viên trong nhóm ký, phần lớn mỗi lớp được quay trong một buổi, và dữ liệu chưa ghi lại ai là người ký. Vì vậy chưa thể kiểm tra mô hình trên người ký chưa từng thấy. Thử nghiệm nội bộ cho thấy cùng một ký hiệu quay ở hai buổi khác nhau có thể khác nhau hơn hai ký hiệu khác nhau quay cùng buổi.
- **Số mẫu không đều:** 10 lớp mới có 5 video gốc.
- **Chưa có thành tố diễn tả không bằng tay:** hệ thống chỉ dùng vị trí tay so với mặt, chưa dùng nét mặt hay khẩu hình.
- **Chưa hỗ trợ người thuận tay trái** và chưa có biến thể ký hiệu vùng Tây Nam Bộ.
- **Phụ thuộc máy chủ:** điện thoại cần kết nối mạng tới máy chủ của nhóm; hiện chưa có máy chủ công khai chạy ổn định lâu dài.
- **Bộ nhãn đóng:** hệ thống chỉ nhận diện các ký hiệu đã học (và ký hiệu do người dùng tự thêm); ký hiệu ngoài bộ nhãn có thể bị từ chối hoặc nhận nhầm.

## 4. An toàn dữ liệu và đạo đức

- Tôn trọng tuyệt đối quyền tự nguyện của người tham gia: có sự giám sát của giáo viên Trung tâm và quyền dừng bất cứ lúc nào.
- Tuân thủ Bản cam kết bảo mật hình ảnh và an toàn thông tin: che mặt toàn bộ hình ảnh học sinh Trung tâm, không đăng tải lên mạng xã hội hay truyền thông, sử dụng mã ẩn danh cho giáo viên và học sinh tham gia, tiêu hủy dữ liệu gốc chậm nhất ngày 31/03/2027.
- **Luồng dữ liệu được khai báo minh bạch:**
  - Ảnh và video từ camera không rời khỏi thiết bị; chỉ tọa độ khung xương được gửi tới máy chủ do nhóm quản lý.
  - Ghép câu bằng mô hình ngôn ngữ lớn bên ngoài là tùy chọn, chỉ gửi chuỗi từ đã nhận diện (không có hình ảnh), và chỉ chạy khi người dùng tự nhập khóa API.
  - Tính năng nói câu ở chiều ngược dùng dịch vụ nhận dạng giọng nói của trình duyệt, có thể gửi âm thanh tới nhà cung cấp trình duyệt.
  - Trong các đợt thực nghiệm tiếp theo với học sinh, nhóm sẽ tắt ghép câu bằng mô hình ngôn ngữ và nhập giọng nói.

## 5. Kết luận và kiến nghị

Đề tài cho thấy có thể xây dựng một hệ thống trí tuệ nhân tạo gọn nhẹ, chi phí thấp, giúp người khiếm thính luyện ký hiệu chuẩn theo Thông tư 17/2020/TT-BGDĐT để đạt nền tảng biết chữ, đọc viết tiếng Việt và hòa nhập qua giao tiếp văn bản. Chiều tra cứu (tách câu thành ký hiệu) đã được giáo viên đánh giá hữu ích. Chiều nhận diện đạt kết quả cao trên dữ liệu nội bộ nhưng cần được kiểm chứng với người ký mới tại thực địa.

Định hướng phát triển, sắp xếp theo mức ưu tiên:

1. **Thực nghiệm lại phiên bản 3 tại Trung tâm** với cùng quy trình bảo mật, đo tỷ lệ đúng, sai, từ chối và thời gian chốt từ, so sánh với mức ~70% của phiên bản 1.
2. **Mở rộng dữ liệu theo người ký:** mời thêm người ký (có sự đồng ý và giám sát của giáo viên), ghi rõ người ký và buổi quay của từng video, bổ sung các lớp mới có 5 video, để đánh giá được trên người ký chưa từng thấy.
3. **Hoàn thiện bảng chữ cái và bộ từ:** bổ sung chữ q, sau đó mở rộng từ vựng theo chủ đề tiểu học chuyên biệt với số mẫu đủ cho mỗi lớp; tính năng thêm ký hiệu mới cho phép giáo viên tự bổ sung từ trong lúc chờ huấn luyện lại.
4. **Hỗ trợ người thuận tay trái và biến thể Tây Nam Bộ** theo góp ý trong biên bản rút kinh nghiệm, kiểm tra với người thuận tay trái thật.
5. **Triển khai máy chủ ổn định** để học sinh dùng ứng dụng trên điện thoại qua internet mà không cần laptop của nhóm.
6. **Đo hiệu quả học tập** bằng bài kiểm tra trước/sau (pre-test/post-test) quy mô nhỏ về ghép vần, đọc viết, có sự đồng ý của Trung tâm.
7. **Nghiên cứu thành tố diễn tả không bằng tay** (nét mặt, khẩu hình) cho các ký hiệu có cùng hình tay, ở mức khảo sát.

# E. TÀI LIỆU THAM KHẢO

1. Bộ Giáo dục và Đào tạo (2020). Thông tư số 17/2020/TT-BGDĐT ngày 29/6/2020 ban hành Quy định chuẩn quốc gia về ngôn ngữ ký hiệu cho người khuyết tật.
2. Tổng cục Thống kê (2025). Điều tra người khuyết tật Việt Nam năm 2023; Ngân hàng Thế giới (2022). Báo cáo giáo dục cho trẻ khuyết tật tại Việt Nam.
3. Thu Thủy, Văn Bảo, Thanh Vân (2026). Ứng dụng AI dành cho người khiếm thính (Dự án Your Voice). Báo điện tử VTV News, phát hành ngày 19/05/2026.
4. Cổng thông tin điện tử xã Tam Tiến, tỉnh Bắc Ninh (2026). ChatSign – công nghệ AI giúp người khiếm thính “trò chuyện” dễ dàng hơn. Bản tin chuyển đổi số và công nghệ hỗ trợ, ngày 22/05/2026.
5. Lugaresi, C. và cộng sự (2019). MediaPipe: Nền tảng thị giác máy tính trích xuất mốc cơ thể và bàn tay thời gian thực (Google Research); Bradski, G. (2000). Thư viện thị giác máy tính OpenCV.
6. Trường Đại học Cảnh sát nhân dân (2026). “Sẻ chia niềm vui ngày tựu trường cùng Trường Giáo dục chuyên biệt thành phố Cần Thơ”, đăng ngày 06/09/2026.
