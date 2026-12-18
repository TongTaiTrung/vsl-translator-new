# Benchmark nhận diện liên tục (18/12/2026)

So sánh mới giữa decoder cố định và thích nghi nằm trong [báo cáo decoder](decoder/README.md). Các số bên dưới dùng decoder cố định để so sánh các model.

Lệnh: `.venv/bin/python -m src.app.continuous_benchmark` (`oof.json`) và `--full --limit 2` (`full.json`).

- 92 lượt phát gồm 89 chuỗi 5 từ, 1 chuỗi 4 từ và 2 clip đơn còn dư khi chia theo fold, tổng 451 ký hiệu cho mỗi tốc độ. Mỗi chuỗi chạy qua cả 5 mode nên kết quả so sánh theo cặp.
- Accuracy lấy từ `oof.json`: model của fold không học các clip trong chuỗi. Nhánh tĩnh được train lại trên các fold còn lại.
- `split`/`blend`: 19 lớp tĩnh viết tay (`runs/experiments/static/`). `split_auto`/`blend_auto`: 20 lớp tĩnh do `partition_classes` chọn (`auto/class_partition.json`). So với bản viết tay, `c` chuyển sang nhánh động vì chỉ 25% clip là một tay, còn `toi` và `đ` chuyển sang nhánh tĩnh. Nhánh động `auto/dynamic` (13 lớp) train cùng fold với `runs/best`, CV 0,990.
- Tốc độ là số frame mỗi ký hiệu ở 30 FPS. Clip gốc dài trung vị 31 frame ở 15 FPS, nên 60 frame gần nhịp lúc thu thập, còn 8 frame nhanh hơn khoảng 7,5 lần.

## Tỷ lệ đúng toàn chuỗi và thời gian chốt từ theo tốc độ

Mỗi ô ghi **% chuỗi đúng hoàn toàn · p50 / p90 (ms)**. Độ trễ đo từ đầu ký hiệu đến khi chốt, chỉ tính các từ khớp sau căn chỉnh. Đây là thời gian theo mốc frame ở 30 FPS, chưa cộng chi phí xử lý, MediaPipe và mạng. Nguồn là `oof.json`, 92 chuỗi cho mỗi tốc độ.

| Giây/ký hiệu | Gốc | Blend | Split |
|---:|---:|---:|---:|
| 2,00 | 71,7% · 233 / 1100 | 69,6% · 233 / 1063 | 46,7% · 233 / 1033 |
| 1,50 | 73,9% · 233 / 867 | 73,9% · 233 / 867 | 47,8% · 233 / 800 |
| 1,00 | 78,3% · 233 / 633 | 78,3% · 233 / 633 | 67,4% · 233 / 600 |
| 0,67 | 89,1% · 233 / 500 | 89,1% · 233 / 433 | 68,5% · 233 / 433 |
| 0,40 | 93,5% · 233 / 367 | 93,5% · 233 / 367 | 76,1% · 233 / 350 |
| 0,27 | 93,5% · 200 / 267 | 93,5% · 200 / 267 | 64,1% · 200 / 267 |
| Tất cả | 83,3% · 233 / 633 | 83,0% · 233 / 633 | 61,8% · 233 / 633 |

## WER theo tốc độ (OOF, càng thấp càng tốt)

| Frame/ký hiệu | Giây | base | blend | split | blend_auto | split_auto |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 2,00 | **7,1%** | 8,0% | 17,7% | 8,0% | 13,1% |
| 45 | 1,50 | **6,0%** | 6,2% | 14,6% | 6,2% | 11,1% |
| 30 | 1,00 | **4,7%** | 4,7% | 8,6% | 4,7% | 7,8% |
| 20 | 0,67 | **2,2%** | 2,2% | 7,1% | 2,2% | 4,0% |
| 12 | 0,40 | **1,3%** | 1,3% | 5,8% | 1,3% | 2,7% |
| 8 | 0,27 | **1,6%** | 1,6% | 8,9% | 1,6% | 6,4% |
| Tất cả | | **3,8%** | 4,0% | 10,5% | 4,0% | 7,5% |

Chuỗi đúng hoàn toàn trên tổng 552: base 460, blend 458, blend_auto 458, split_auto 386, split 341.

So từng chuỗi với base: `blend` tốt hơn 2, kém hơn 5. `split_auto` tốt hơn 29, kém hơn 111. `split` tốt hơn 22, kém hơn 157.

## Độ trễ và thời gian tính

- Trung vị thời gian từ đầu ký hiệu đến khi chốt là 233 ms (200 ms ở mức 8 frame) cho cả 5 mode. Con số này đến từ cấu hình decoder: cửa sổ nhỏ nhất 6 frame, quét mỗi 2 frame, cần 2 lần quét cùng nhãn. Mode fusion không làm chậm hơn.
- Tính từ cuối ký hiệu, p90 là -33 ms cho base và blend, -67 ms cho split, tức đa số từ được chốt trước khi ký hiệu kết thúc. Clip gốc bắt đầu ngay ở tư thế ký hiệu, nên con số này lạc quan hơn camera thật.
- Ensemble đầy đủ (`full.json`): decoder và classifier mất trung bình 14 ms mỗi frame, p95 51 ms, như nhau giữa các mode. Chưa tính MediaPipe.

## Nhận xét

- Model gốc tốt nhất ở mọi tốc độ. `blend` gần như không đổi kết quả: chỉ 2% cửa sổ đổi nhãn và hiếm khi đổi chuỗi cuối.
- `split` thua chủ yếu vì `c` (55 lần bỏ sót): 75% clip `c` thấy hai tay, nhánh tĩnh một tay trả về xác suất 0. Chia tự động sửa được lỗi này (WER 10,5% → 7,5%), nhưng `split_auto` vẫn kém base, chủ yếu do chèn thừa (133 so với 65) và bỏ sót `u`, `bạn`.
- Lỗi chính của base là chèn thừa khi ký hiệu chậm, chủ yếu `dấu hỏi`, `dấu ă` và `xin chào`. Decoder chốt từ sau khoảng 7 frame rồi dời ranh giới. Phần còn lại của một ký hiệu dài tiếp tục được quét bằng cửa sổ ngắn. Đoạn trùng nhãn bị gộp, nhưng đoạn bị nhận thành lớp khác trở thành từ chèn thừa.
- Thêm cửa sổ 52 và 76 frame không đổi kết quả, vì decoder đã chốt trước khi đủ frame cho các cửa sổ đó. Nhân đôi mọi cửa sổ (12–76) giảm WER ở 60 frame từ 7,1% xuống 5,8% và ở 30 frame từ 4,7% xuống 2,7%. Đổi lại, WER ở 12 frame tăng từ 1,3% lên 12,4% và thời gian chốt trung vị tăng từ 233 ms lên 433–500 ms. Cấu hình hiện tại ưu tiên ký hiệu nhanh và độ trễ thấp.
- Chuỗi chậm được tạo bằng cách lặp frame của clip 15 FPS, nên chuyển động có nhiều bước đứng yên mà camera thật không có. Vì vậy chưa thể kết luận hệ thống xử lý ký hiệu nhanh tốt hơn trên camera thật.

## Giới hạn

- Chuỗi được ghép từ clip đơn, đoạn chuyển tay là nội suy tuyến tính đặc trưng nên ngắn và trơn hơn thực tế.
- Mọi clip (trừ `m`) đến từ một buổi quay và một người ký hiệu.
- WER trong `full.json` đo trên dữ liệu model đã học, không dùng để so độ chính xác.
