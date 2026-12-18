# Thử nghiệm tách chữ cái tĩnh

## Kết luận

Giữ model gốc. Nhánh hỗ trợ không cải thiện số clip đúng. Bản tách riêng có 14/20 clip chữ c bị bỏ sót hoặc nhận sai ở replay thường. Trong đó 4 clip bị nhận thành xin chào. Khi thêm trọng số theo biên độ nét, số clip đúng toàn bộ giảm từ 393 xuống 240 trên 421 clip. Chuyển động nâng và hạ tay có thể làm giảm điểm chữ tĩnh. Cần đo trên video chuyển chữ thật trước khi thay đổi thời điểm chốt.

| Phương án | Chuỗi gốc | Thường | Nhanh | Góc khó | Chốt sai khi giữ yên ↓ | Cặp chữ đúng |
|---|---:|---:|---:|---:|---:|---:|
| base | 444/451 | 416/421 | 410/421 | 340/371 | 22/160 | 93/95 |
| fusion | 444/451 | 416/421 | 410/421 | 340/371 | 22/160 | 93/95 |
| learned | 417/451 | 393/421 | 380/421 | 317/371 | 41/160 | 76/95 |
| split | 413/451 | 240/421 | 364/421 | 228/371 | 40/160 | 75/95 |

Trên replay thường, thời gian trung bình đến lần chốt đúng đầu tiên là 28,00 frame với model gốc và 27,99 frame với bản hỗ trợ. Chi tiết từng nhóm có trong [comparison.json](comparison.json).

## Kế hoạch và cách chạy

1. Dùng checkpoint 20261212_160745 làm mốc. Giữ nguyên cách chia 5 fold theo mẫu gốc của checkpoint. Mỗi bản tăng cường đi cùng mẫu gốc. Chỉ tính điểm trên mẫu gốc.
2. Train hồi quy logistic đa lớp trên trung vị đặc trưng của một tay, quy tay trái về tay phải. Chọn 17 chữ a, b, c, e, g, h, i, k, l, m, n, o, r, t, u, v, y và hai nhóm dấu â/ô/ê, ơ/ư. Các mẫu một tay còn lại làm lớp “khác”. Yêu cầu ít nhất nửa cửa sổ chỉ có tay chính.
3. So sánh model gốc, bản hỗ trợ chữ cái và bản tách riêng. Nhánh thời gian của bản tách riêng là VSLNet train lại cho 12 nhãn động cùng đ và toi. Hai nhãn này được báo cáo riêng vì chưa xác định chắc chắn chuyển động có bắt buộc hay không.
4. Kiểm tra độ chính xác, bỏ sót, nhận nhầm khi đứng yên, thời điểm chốt chữ và chuyển giữa hai chữ. Giữ mặc định hiện tại cho đến khi có bằng chứng cải thiện.

Chạy từ thư mục gốc với dữ liệu và checkpoint cùng phiên bản.

```bash
.venv/bin/python -m src.model.static_expert
.venv/bin/python -m src.model.train_dynamic
bash runs/experiments/static/replay.sh
```

Lệnh cuối train lại nhánh tĩnh theo từng fold cho replay. File static.npz train trên toàn bộ dữ liệu chỉ dùng khi chạy thử ứng dụng. Khi đã có đủ JSON replay, chạy lại phần tổng hợp bằng `.venv/bin/python -m runs.experiments.static.compare`.

```bash
.venv/bin/python -m src.app --no-llm --static-expert runs/experiments/static/static.npz
.venv/bin/python -m src.app.server --static-expert runs/experiments/static/static.npz
```

Bỏ cờ để trở về model gốc. Tạo lại static.npz sau khi thay dữ liệu. Bộ nạp kiểm tra thứ tự nhãn và phiên bản feature, không kiểm tra ngày train. Có thể thử bản tách riêng trên camera với `.venv/bin/python -m src.app --continuous --fusion split --no-llm`. Xem [hướng dẫn chạy liên tục](../../../docs/model/usage.md) để so sánh với `--fusion blend`.

## Cách phối hợp

- Bản hỗ trợ chỉ phân bổ lại điểm giữa các nhãn tĩnh khi nhãn dẫn đầu thuộc nhóm này. Tổng điểm nhóm tĩnh được giữ nguyên. Trọng số tối đa 0,5, giảm theo xác suất lớp khác và biên độ nét ký. Ở biên độ 0,25 trọng số còn một nửa. Cơ chế từ chối và từ mới chạy sau khi phối hợp.
- Bản tách riêng (learned) dùng xác suất lớp “khác” để phân bổ điểm cho VSLNet. Biến thể split bật thêm `--stroke-gate`, lấy điểm nhánh tĩnh chia cho `1 + (stroke / 0.4)^4`. Điểm còn lại chia theo xác suất VSLNet 14 nhãn. Không đủ dữ liệu một tay thì giao toàn bộ điểm cho VSLNet. Các công thức là giả thuyết thử nghiệm, chưa hiệu chỉnh trên phiên quay độc lập.
- Cả hai bản dùng chung cửa sổ với model gốc và giữ quy tắc chốt sau hai lần dự đoán liên tiếp. Không rút ngắn thời gian chờ đầu vào.

## Phạm vi đo

- 451 chuỗi gốc trong cache gồm cả bạn và đ. Replay cần landmarks nên thiếu 20 clip bạn và 10 clip đ. Mô phỏng góc khó loại thêm các clip không còn landmark hợp lệ. Kết quả theo fold không chứng minh khả năng tổng quát sang người ký mới.
- Replay tính đúng theo từ đầu tiên. `first_ok_frames` là tổng số frame đến lần chốt đúng đầu tiên trên các clip đúng, tính từ lúc bắt đầu nâng tay, bỏ 8 frame nền. Chia cho `first_ok` để lấy trung bình. Không đo thời gian xử lý trên webcam.
- Với `--still`, chỉ đếm clip thuộc nhóm động. Bất kỳ từ nào được chốt đều là một lần nhận nhầm. Không dùng tỷ lệ đúng chung do live_sim in ra cho phép thử này.
- Mỗi fold lấy chuỗi gốc đầu tiên cho từng chữ hoặc dấu tĩnh, ghép lần lượt theo thứ tự tên và nối cuối về đầu bằng 4 frame nội suy tuyến tính trên feature. Đo bằng preset fast. Đây là phép thử nhân tạo, chưa đại diện cho chuyển động đánh vần thật.
