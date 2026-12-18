# So sánh decoder cố định và thích nghi (18/12/2026)

Xem [kết quả tối ưu chuyển từ ký chậm sang nhanh](SWITCH.md) để so sánh bản thích nghi dưới đây với bản đang dùng trên web.

Cùng model gốc 33 lớp, không huấn luyện lại. Checkpoint `runs/best/ensemble.pt`, SHA-256 `18e88b2459f9af91fc86e9a7903bff26643cff31df3723f5625d78f7462072c6`.

```bash
.venv/bin/python -m src.app.decoder_benchmark --workers 5
.venv/bin/python -m src.app.decoder_benchmark --full --limit 1
```

## Phương pháp

- Hai bản dùng chung ngưỡng từ chối của checkpoint, các cửa sổ 6–38 frame, bước quét 2 frame và quy hoạch động. Bản thích nghi dùng số frame có tay tính từ cuối đoạn chốt nhãn khác gần nhất. Không truyền thời lượng từ hay mốc ranh giới vào decoder.
- Sau 24 frame chưa đổi nhãn, bản thích nghi cho các đoạn mới dưới 84% thêm tối đa 16 frame để có bằng chứng rõ hơn trước khi chạy quy hoạch động. Đoạn yếu chồng lên nhãn cũ hoặc dự đoán đủ mạnh sẽ bị loại. Hạ tay hoặc kết thúc câu sẽ giải mã phần còn lại mà không chờ thêm.
- `oof.json` dùng từng model của fold không học các clip đang kiểm tra. Chọn thông số trên fold 0–1. Mục `held_out` chỉ gồm fold 2–4 dành riêng để kiểm tra decoder. Chạy song song nên không dùng thời gian tính của lượt này để ước lượng chi phí trên máy.
- Mỗi tốc độ có 451 ký hiệu trong 92 lượt phát gồm 89 chuỗi 5 từ, một chuỗi 4 từ và hai clip đơn còn lại khi chia fold. Dùng seed 42 như benchmark trước. Mỗi lượt dùng cùng thứ tự clip và cùng frame cho cả hai bản. Bài đổi nhịp xoay vòng dãy độ dài 60, 8, 12, 45, 8 frame tùy từng chuỗi.
- WER bằng tổng lỗi chèn, thay thế và bỏ sót chia cho số ký hiệu tham chiếu. Độ trễ từ lúc bắt đầu ký đến lúc chốt chỉ tính trên từ khớp sau khi căn chỉnh. Mốc thời gian tính theo tốc độ phát 30 FPS và bao gồm thời gian chờ hạ tay nếu phải chốt ở cuối luồng. Không cộng thời gian chạy model, MediaPipe hay mạng.
- Chuỗi ghép từ clip đơn của một người, chuyển tay bằng nội suy đặc trưng. Ký chậm được mô phỏng bằng lặp frame, ký nhanh bằng lấy bớt frame. Cần kiểm tra thêm với video liên tục tự nhiên.

## Cùng tốc độ trong cả chuỗi

Kết quả theo thứ tự **cố định → thích nghi**. Cột đúng trọn ghi số lượt khớp toàn bộ nhãn trên 92 lượt. P50 và P90 tính bằng ms. 552 lượt đối chứng đều trùng nhãn và thời điểm chốt với mode `base` trong `../oof.json`.

| Giây/từ | Frame/từ | Đúng trọn | WER | Chèn | Thay thế | Bỏ sót | P50 | P90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,00 | 60 | 66 → 73 | 7,10% → 4,88% | 23 → 15 | 6 → 4 | 3 → 3 | 233 → 233 | 1100 → 1167 |
| 1,50 | 45 | 68 → 77 | 5,99% → 4,21% | 21 → 13 | 3 → 3 | 3 → 3 | 233 → 233 | 867 → 933 |
| 1,00 | 30 | 72 → 76 | 4,66% → 3,77% | 14 → 10 | 2 → 2 | 5 → 5 | 233 → 233 | 633 → 667 |
| 0,67 | 20 | 82 → 84 | 2,22% → 1,77% | 6 → 4 | 1 → 1 | 3 → 3 | 233 → 233 | 500 → 513 |
| 0,40 | 12 | 86 → 86 | 1,33% → 1,33% | 1 → 1 | 1 → 1 | 4 → 4 | 233 → 233 | 367 → 367 |
| 0,27 | 8 | 86 → 86 | 1,55% → 1,55% | 0 → 0 | 2 → 2 | 5 → 5 | 200 → 200 | 267 → 267 |

- Tất cả 2.706 lượt ký hiệu ở sáu tốc độ cố định có WER 3,81% → 2,92%. Đúng trọn 460 → 482/552. Số lỗi giảm trong 25 lượt, tăng trong 1 lượt và bằng nhau trong 526 lượt.
- Ký chậm (30, 45, 60 frame) có 58 → 38 lỗi chèn, giảm 34,5%. Lỗi thay thế 11 → 9 và bỏ sót 11 → 11. Ví dụ ở 60 frame, bản cũ chèn `dấu hỏi` giữa `bạn` và `dấu ă`, bản mới nhận đúng `bạn → dấu ă → a → y → cảm ơn`. Lượt kém đi ở 45 frame bị chèn `k → h` sau chữ `h` trong `đ → i → h → dấu huyền → h`.
- Ký nhanh (8, 12 frame) có cùng chuỗi đầu ra ở 184/184 lượt. Trong 890 từ khớp, 886 từ có thời điểm chốt giống hệt nhau, 3 từ sớm hơn và 1 từ muộn hơn 10 frame. Cả 444 từ khớp ở mức 8 frame giữ nguyên thời điểm chốt.

## Đổi nhịp trong câu

Đúng trọn 76 → 78/92, WER 3,99% → 3,55%, chèn 10 → 9, thay thế 1 → 2, bỏ sót 7 → 5. Riêng 271 từ nhanh trong các câu này, số từ khớp tăng từ 265 lên 267. P50 giữ ở 233 ms nhưng P90 tăng từ 333 lên 400 ms. Dù chỉ tính 265 từ nhanh khớp ở cả hai bản, P90 vẫn tăng 2 frame. Cơ chế chờ xác nhận có thể làm chậm lúc tăng tốc đột ngột.

## Kiểm tra riêng trên fold 2–4

| Nhóm | Số lượt | WER | Chèn | Bỏ sót | Đúng trọn |
|---|---:|---:|---:|---:|---:|
| Chậm | 168 | 6,03% → 4,80% | 32 → 24 | 10 → 10 | 128 → 136 |
| Nhanh | 112 | 2,40% → 2,40% | 1 → 1 | 9 → 9 | 100 → 100 |
| Sáu tốc độ cố định | 336 | 4,24% → 3,57% | 36 → 27 | 22 → 22 | 277 → 286 |
| Đổi nhịp | 56 | 5,54% → 4,80% | 8 → 7 | 7 → 5 | 43 → 45 |

Mức giảm lỗi chèn khi ký chậm trên các fold chưa dùng chọn thông số là 25%. Các fold vẫn có chung người ký và phần lớn các lớp quay trong một buổi, nên chưa đo được khả năng tổng quát sang người khác.

## Chi phí chạy ensemble đầy đủ

`full.json` dùng 5 chuỗi (một chuỗi mỗi fold), phát lại ở sáu tốc độ và một lần đổi nhịp. Đo xử lý trên CPU, 1 luồng PyTorch, luân phiên thứ tự hai decoder. Đơn vị ms/frame cho phần từ đặc trưng đến nhãn, gồm tiền xử lý cửa sổ và classifier.

| Nhóm | Trung bình cố định → thích nghi | P95 cố định → thích nghi |
|---|---:|---:|
| Chậm | 12,89 → 13,01 | 44,55 → 45,20 |
| Nhanh | 9,04 → 8,89 | 38,82 → 37,96 |
| Sáu tốc độ cố định | 12,22 → 12,31 | 43,12 → 43,73 |
| Đổi nhịp | 12,43 → 12,20 | 42,74 → 43,18 |

Khác biệt thời gian tính trung bình khá nhỏ trong lượt đo này. P95 vẫn vượt ngân sách 33,3 ms/frame tại 30 FPS, nên vẫn cần bộ đệm. Ensemble có thành viên đã học các clip này. Trên mẫu nhỏ này cả hai bản có cùng 2 lỗi chèn và trung vị chốt từ chậm tăng từ 233 lên 300 ms. Dùng lượt OOF phía trên để so độ chính xác.
