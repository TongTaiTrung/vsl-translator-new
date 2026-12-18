# Giảm bỏ sót ký hiệu 6–8 frame

So sánh bộ lọc tư thế trung gian trước và sau khi xét riêng 5 frame liên tiếp trong cửa sổ 6 frame. Chỉ áp dụng khi dự đoán thuộc nhóm tĩnh, được chấp nhận và đạt ít nhất 90%. Trong 5 frame đầu hoặc cuối phải có tay hoạt động liên tục. Mức thay đổi tư thế cách 2 frame và mức dịch chuyển từ đầu tới cuối đoạn đó đều phải ≤ 0,23. Ứng viên qua bước này vẫn cần được quy hoạch động chọn. Không đổi bước quét, thời gian chờ hay số cửa sổ mỗi lần quét.

## Kết quả

Mỗi cặp số theo thứ tự cũ → mới. Cột bỏ sót và chèn tính trên cả chuỗi, còn số khớp và P90 ở bảng này chỉ tính ký hiệu giữa. Mỗi hàng có 165 chuỗi ba ký hiệu.

| Bộ chuỗi | Độ dài ở giữa | Khớp giữa | Bỏ sót | Chèn | WER | P90 giữa (ms) |
|---|---:|---:|---:|---:|---:|---:|
| [Seed 42](recovery.json) | 6 | 142 → 146 | 24 → 20 | 0 → 0 | 5,45% → 4,65% | 333 → 333 |
| Seed 42 | 8 | 160 → 161 | 7 → 6 | 3 → 3 | 2,22% → 2,02% | 400 → 400 |
| [Seed 2027](recovery_2027.json) | 6 | 156 → 156 | 16 → 16 | 1 → 1 | 3,43% → 3,43% | 333 → 283 |
| Seed 2027 | 8 | 162 → 162 | 7 → 7 | 2 → 2 | 1,82% → 1,82% | 267 → 267 |

- [Bộ chính](recovery.json) có 1.726 lượt. Trong 330 lượt có từ giữa dài 6 hoặc 8 frame, số chuỗi đúng trọn tăng từ 294 lên 299. Cả 5 khác biệt về chuỗi nhãn đều là nhận lại từ bị bỏ sót. Ở bài lướt qua tư thế trung gian 2–4 frame, số lỗi chèn giữ ở 102 trên 495 lượt, P90 giữ ở 433 ms.
- Sáu tốc độ cố định có WER 2,88% và P90 700 ms ở cả hai bản. Khi tất cả ký hiệu đều dài 8 frame, vẫn có 8 lỗi bỏ sót, WER 2,22% và P90 267 ms. P90 riêng từ nhanh sau từ chậm giữ ở 333 ms và 300 ms trong hai lịch đổi nhịp. WER tương ứng giữ ở 4,21% và 4,43%.
- [Bộ kiểm tra bổ sung](recovery_2027.json) đổi cách ghép clip và giữ nguyên trọng số. Cả 990 lượt có cùng chuỗi nhãn giữa hai bản, gồm 86 lỗi chèn trên 495 lượt lướt qua. Chưa thấy mức tăng độ chính xác lặp lại trên bộ này.
- Phát lại [72 trường hợp đánh vần](spelling.json) với ensemble đầy đủ cho cùng chuỗi nhãn như bộ lọc cũ. Không xuất hiện chữ a thừa trong 27 lượt Minh với tư thế thoáng qua 2–4 frame. Cả 9 lượt giữ a thật 6 frame và 9 lượt giữ 8 frame đều nhận đủ Mianh.

## Giới hạn và cách chạy lại

Dùng [phương pháp ghép clip và căn chỉnh của benchmark trước](README.md), checkpoint 33 lớp, model của fold chưa học các clip được kiểm tra. Có dùng lại dự đoán cho cửa sổ trùng khớp. P90 đo từ lúc bắt đầu ký đến khi trả nhãn khớp trên dòng thời gian 30 FPS, chưa tính chi phí xử lý CPU, camera hoặc mạng. Ngưỡng được chọn sau khi xem lỗi trên seed 42. Cả hai bộ đều là mô phỏng từ một người ký. Các chuỗi không độc lập và không thay thế được video tự nhiên.

```bash
.venv/bin/python -m src.app.transition_benchmark --recovery --workers 5 --baseline runs/experiments/continuous/transitions/guard.json
.venv/bin/python -m src.app.transition_benchmark --recovery --workers 5 --seed 2027 --transitions-only --out runs/experiments/continuous/transitions/recovery_2027.json
```
