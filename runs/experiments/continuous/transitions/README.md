# Lọc tư thế trung gian khi ký liên tục

## Kết quả

Mỗi cặp số ghi theo thứ tự bản cũ → bộ lọc tổng quát. P90 tính bằng ms trên toàn bộ từ khớp trong nhóm.

| Kịch bản | Lượt | Đúng trọn | WER | Chèn | Sót | Thay | P90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lướt qua 2–4 frame | 495 | 292 → 380 | 20,51% → 11,62% | 189 → 102 | 1 → 1 | 13 → 12 | 500 → 433 |
| Lớp giữa tĩnh | 285 | 169 → 256 | 20,35% → 5,09% | 111 → 25 | 1 → 1 | 4 → 3 | 633 → 467 |
| Lớp giữa động | 210 | 123 → 124 | 20,71% → 20,48% | 78 → 77 | 0 → 0 | 9 → 9 | 400 → 367 |
| Lướt 2 frame | 165 | 132 → 147 | 10,00% → 5,45% | 30 → 15 | 1 → 1 | 2 → 2 | 400 → 400 |
| Lướt 3 frame | 165 | 98 → 129 | 20,30% → 10,91% | 63 → 32 | 0 → 0 | 4 → 4 | 500 → 433 |
| Lướt 4 frame | 165 | 62 → 104 | 31,21% → 18,48% | 96 → 55 | 0 → 0 | 7 → 6 | 747 → 467 |
| Chủ ý ký 6–12 frame | 495 | 456 → 448 | 2,76% → 3,30% | 8 → 7 | 27 → 36 | 6 → 6 | 433 → 433 |
| Chủ ý ký 6 frame | 165 | 146 → 139 | 4,04% → 5,45% | 1 → 0 | 16 → 24 | 3 → 3 | 367 → 367 |
| Chủ ý ký 8 frame | 165 | 155 → 155 | 2,22% → 2,22% | 3 → 3 | 7 → 7 | 1 → 1 | 400 → 400 |
| Chủ ý ký 12 frame | 165 | 155 → 154 | 2,02% → 2,22% | 4 → 4 | 4 → 5 | 2 → 2 | 567 → 633 |
| Sáu tốc độ cố định | 552 | 482 → 483 | 2,92% → 2,88% | 43 → 41 | 23 → 25 | 13 → 12 | 700 → 700 |
| 60 frame/từ | 92 | 73 → 73 | 4,88% → 5,32% | 15 → 17 | 3 → 3 | 4 → 4 | 1167 → 1167 |
| 45 frame/từ | 92 | 77 → 79 | 4,21% → 3,55% | 13 → 11 | 3 → 3 | 3 → 2 | 933 → 933 |
| 30 frame/từ | 92 | 76 → 78 | 3,77% → 3,10% | 10 → 8 | 5 → 4 | 2 → 2 | 657 → 653 |
| 20 frame/từ | 92 | 84 → 84 | 1,77% → 1,77% | 4 → 4 | 3 → 3 | 1 → 1 | 500 → 480 |
| 12 frame/từ | 92 | 86 → 86 | 1,33% → 1,33% | 1 → 1 | 4 → 4 | 1 → 1 | 367 → 367 |
| 8 frame/từ | 92 | 86 → 83 | 1,55% → 2,22% | 0 → 0 | 5 → 8 | 2 → 2 | 267 → 267 |
| Đổi nhịp | 92 | 78 → 76 | 3,55% → 4,21% | 9 → 10 | 5 → 7 | 2 → 2 | 633 → 663 |
| Tăng tốc giữa câu | 92 | 75 → 74 | 4,21% → 4,43% | 8 → 8 | 6 → 7 | 5 → 5 | 833 → 833 |

- Lỗi chèn giảm 46,0% trên bài lướt qua. Phần lớn cải thiện đến từ tư thế tĩnh (111 → 25). Với lớp giữa động, số lỗi chèn chỉ giảm từ 78 xuống 77. Riêng fold 2–4, cả hai loại gộp lại có 111 → 59 lỗi chèn trên 297 lượt.
- Ký hiệu giữa có chủ ý khớp 150 → 142/165 khi dài 6 frame, 160 → 160/165 khi dài 8 frame và 163 → 163/165 khi dài 12 frame. Cần cân nhắc đánh đổi nếu thường ký khoảng 0,2 giây/từ.
- P90 riêng từ nhanh ngay sau từ chậm giữ ở 333 ms trong bài đổi nhịp và 300 ms trong bài tăng tốc giữa câu. WER tăng ở cả hai bài. Với nhóm 8 frame/từ, thêm 3 từ bị bỏ sót.
- [Kiểm tra đánh vần](spelling.json) chạy riêng với ensemble đầy đủ, mẫu gốc 0–2 của mỗi chữ, mỗi chữ ngoài dài 8, 12 hoặc 24 frame. Chèn dáng a trong 2–4 frame giữa i và n khi ký Minh tạo 2 → 0 lượt sai trên 27 lượt. Cả 9 lượt không chèn đều đúng. Với a cố ý trong Mianh dài 6 frame, 5 → 9/9 lượt đúng. Khi giữ 8 hoặc 12 frame, cả hai đều đúng 18/18. Đây là tình huống đã dùng để thử thuật toán và ensemble có thành viên đã học clip.

## Cách đo

- [Bản đối chứng](previous.json) lưu các nhãn và thời điểm trả của decoder trước khi bỏ quy tắc riêng cho cặp chữ. [Bản so sánh](guard.json) lưu cả hai đầu ra. Các cặp dùng chung checkpoint gốc 33 lớp, 30 FPS, seed 42 và thứ tự clip. Mỗi fold dùng model chưa học các clip đang xét. Các lần thử có dùng lại dự đoán trên cửa sổ đặc trưng trùng khớp. Thời gian CPU không tính vào số liệu độ trễ.
- **Tư thế trung gian** gồm 165 bộ ba nhãn khác nhau, mỗi lớp đứng giữa một lần mỗi fold. Hai ký hiệu ngoài dài 8, 12 hoặc 24 frame. Phát lại mỗi bộ ba với tư thế giữa dài 2, 3 và 4 frame. Đáp án chỉ gồm hai ký hiệu ngoài. Có 495 lượt, 990 từ tham chiếu.
- **Ký hiệu có chủ ý** dùng đúng các bộ ba trên, kéo dài ký hiệu giữa lên 6, 8 và 12 frame. Đáp án gồm đủ ba từ. Có 495 lượt, 1.485 từ tham chiếu. Cột khớp giữa chỉ tính ký hiệu thứ hai.
- **Đối chứng thông thường** gồm 92 lượt cho mỗi tốc độ cố định và mỗi lịch đổi nhịp, 451 từ tham chiếu mỗi nhóm. Xem [cách tạo chuỗi đổi nhịp](../decoder/SWITCH.md).
- WER bằng tổng số lỗi chèn, bỏ sót và thay thế chia cho số từ tham chiếu. Tính P90 từ lúc bắt đầu ký đến lúc trả nhãn đúng sau căn chỉnh, gồm thời gian chờ hạ tay. Không tính thời gian MediaPipe, suy luận, truyền mạng và hàng đợi.
- Các chuỗi dùng clip đơn của một người, thay đổi số frame và nội suy đặc trưng giữa clip. Tư thế lướt qua được mô phỏng bằng cách nén cả một clip, kể cả với lớp động. Đây là phép thử có chủ đích. Ý định thực tế không thể suy ra chỉ từ thời lượng. Những lượt dùng cùng bộ ba không độc lập. Đã xem kết quả của nhiều phiên bản trong quá trình tối ưu. Mục `held_out` tách fold 2–4 để tiện đối chiếu, vẫn cần dữ liệu ký tự nhiên mới để kiểm chứng.

## Chạy lại

Từ thư mục gốc, chạy lệnh sau để đối chiếu với kết quả đã lưu. Chương trình kiểm tra mã SHA-256 của checkpoint, seed, FPS, clip và thời lượng trước khi so sánh. Bỏ `--baseline` và chọn đường dẫn `--out` khác để đối chiếu bật và tắt bộ lọc trên cùng phiên bản.

```bash
.venv/bin/python -m src.app.transition_benchmark --workers 5 --baseline runs/experiments/continuous/transitions/previous.json
```
