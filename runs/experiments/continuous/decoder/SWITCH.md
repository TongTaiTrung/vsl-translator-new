# Trả nhãn sớm khi chuyển từ ký chậm sang nhanh

So sánh hai bản của decoder thích nghi trên cùng [checkpoint 33 lớp](../../../best/ensemble.pt). Bản cũ dùng `ContinuousConfig(fast_switch=False)`. Bản mới bật `fast_switch` mặc định trong chế độ liên tục. Không huấn luyện lại hoặc thay đổi ngưỡng từ chối của classifier.

## Kết quả trên từng fold

[Báo cáo chính](oof_switch.json) gộp năm fold. Mọi cặp số theo thứ tự cũ → mới, độ trễ tính bằng ms. 644 lượt đối chứng có cùng nhãn và thời điểm trả như [benchmark trước](oof.json).

| Kịch bản | Từ được đo | Khớp | P50 | P90 |
|---|---|---:|---:|---:|
| mixed | Nhanh ngay sau chậm | 143/144 | 233 → 200 | 500 → 333 |
| mixed | Nhanh ngay sau chậm, bỏ cuối câu | 107/108 | 233 → 233 | 400 → 300 |
| mixed | Mọi từ nhanh | 267/271 | 233 → 233 | 400 → 300 |
| interior | Nhanh ngay sau chậm | 177/180 | 233 → 233 | 380 → 300 |
| interior | Nhanh ngay sau chậm, bỏ cuối câu | 176/179 | 233 → 233 | 383 → 300 |
| interior | Mọi từ nhanh | 262/269 | 233 → 233 | 630 → 500 |

Trong 320 từ khớp ngay sau khi tăng tốc, 66 từ được trả sớm hơn, 254 giữ nguyên và không có từ nào muộn hơn. Riêng 56 từ trả sớm nằm giữa câu. Hai bản cho cùng chuỗi nhãn ở cả 736 lượt. P90 toàn câu dưới đây tính trên tất cả từ khớp, kể cả từ chậm.

| Nhóm | Đúng trọn | WER | Chèn | Thay | Bỏ | P90 toàn câu |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 78/92 | 3,55% | 9 | 2 | 5 | 700 → 633 |
| interior | 75/92 | 4,21% | 8 | 5 | 6 | 833 → 833 |
| Sáu tốc độ cố định | 482/552 | 2,92% | 43 | 13 | 23 | 700 → 700 |
| Trong đó ký chậm | 226/276 | 4,29% | 38 | 9 | 11 | 900 → 900 |
| Trong đó ký nhanh | 172/184 | 1,44% | 1 | 3 | 9 | 300 → 300 |

## Kiểm tra thứ tự clip và chi phí xử lý

Đổi thứ tự clip, mỗi seed thêm 30 lượt mỗi kịch bản. Cả 120 lượt cho cùng chuỗi nhãn giữa hai bản. Đã dùng các ví dụ lỗi của seed 42 và 2026 để sửa decoder. Seed 2027 là lượt kiểm tra bổ sung, vẫn dùng lại nguồn clip.

| Seed | P90 ngay sau tăng tốc mixed | P90 ngay sau tăng tốc interior | WER mixed / interior |
|---|---:|---:|---:|
| [2026](seed2026/oof_switch_transitions.json) | 833 → 313 | 333 → 300 | 2% / 4% |
| [2027](seed2027/oof_switch_transitions.json) | 373 → 300 | 300 → 300 | 4% / 4% |

[Ensemble đầy đủ](full_switch_transitions.json) chạy tuần tự 10 lượt mỗi kịch bản trên CPU, một luồng PyTorch. Chi phí trung bình và P95 tính bằng ms/frame từ đặc trưng đến nhãn. Với mixed, trung bình 12,54 → 12,87 và P95 43,44 → 45,01. Với interior, trung bình 11,59 → 11,64 và P95 41,90 → 41,78. Vẫn cần bộ đệm ở 30 FPS. Ensemble có thành viên đã học các clip này nên chỉ dùng lượt này để tham khảo chi phí. P90 sau tăng tốc của mẫu nhỏ này là 483 → 300 ms ở mixed và 270 → 270 ms ở interior. Khi bỏ từ cuối câu, P90 giữ nguyên ở cả hai kịch bản.

## Cơ chế

- Sau ít nhất 24 frame có tay kể từ lần đổi nhãn trước, hai lượt quét liên tiếp có thể xác nhận một nhãn mới qua cửa sổ ngắn. Đoạn do quy hoạch động chọn cũng phải khớp nhãn, dài tối đa 12 frame và đạt độ tin cậy từ 84%.
- Decoder trả nhãn sớm nhưng để quy hoạch động tiếp tục xác định điểm cuối. Các đoạn chồng lên nhãn đã trả chỉ được phép kéo dài chính nhãn đó. Khi chốt đoạn, decoder xóa xác nhận ngắn để tránh lặp ngay trong cùng lượt quét.
- Sau 100 ms không thấy tay, decoder kiểm tra một lần xem còn đúng một đoạn ngắn đủ tin cậy ở cuối luồng hay không. Thời gian để mở khóa lặp từ vẫn là 600 ms. Cách này cần có frame báo mất tay hoặc tín hiệu kết thúc luồng.

## Cách đo

Mỗi cặp chạy cùng clip, cùng tốc độ và cùng model của fold không học các clip đó. Mỗi kịch bản chính gồm 451 ký hiệu trong 92 lượt phát với seed 42. Các clip đơn của một người được lấy mẫu lại ở 30 FPS và nối bằng nội suy đặc trưng. Các nhóm tốc độ chỉ dùng để tạo chuỗi và tính điểm. Decoder không biết ranh giới hoặc tốc độ thật.

- `mixed` xoay vòng 60, 8, 12, 45, 8 frame. Kịch bản này có cả chuyển nhịp cuối câu.
- `interior` xen kẽ hai lịch 45, 8, 60, 12, 8 và 45, 12, 60, 8, 12 frame. Hai lần tăng tốc nằm giữa câu với chuỗi đủ 5 từ. Khi tính riêng giữa câu, bỏ luôn vị trí cuối của chuỗi ngắn.
- Từ nhanh ngay sau từ chậm có độ dài tối đa 12 frame và đứng ngay sau từ dài ít nhất 30 frame. Tính P50 và P90 từ lúc bắt đầu từ tới lúc decoder trả nhãn khớp sau căn chỉnh, có tính thời gian chờ hạ tay. Phần này chưa gồm thời gian tính model, MediaPipe, mạng hay hàng đợi.
- WER bằng tổng số từ chèn, thay thế và bỏ sót chia cho số từ tham chiếu. Số chuỗi đúng trọn và lỗi chèn tính trên toàn câu. Dữ liệu dùng lại giữa các kịch bản, chưa có phép đo trên video ký liên tục tự nhiên hoặc người ký mới.

## Chạy lại

```bash
.venv/bin/python -m src.app.decoder_benchmark --switch --workers 5
for seed in 2026 2027
do
  .venv/bin/python -m src.app.decoder_benchmark --switch --transitions-only --limit 6 --workers 2 --seed "$seed" --out "runs/experiments/continuous/decoder/seed$seed"
done
.venv/bin/python -m src.app.decoder_benchmark --switch --transitions-only --full --limit 2
```
