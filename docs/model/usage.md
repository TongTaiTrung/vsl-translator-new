# Sử dụng module `src/model`

## 1. Huấn luyện từ file `.npz`

```bash
python -m src.model.training \
  --data dataset.npz \
  --out runs/vsl \
  --folds 5 \
  --epochs 200 \
  --head cosine
```

Kết quả trong `runs/vsl/`:

```text
ensemble.pt          # checkpoint đầy đủ
classes.json         # tên lớp theo thứ tự nhãn
metrics.json         # CV accuracy, threshold, temperature, config...
vsl_classifier.onnx  # nếu xuất ONNX thành công
```

Chạy thử pipeline bằng dữ liệu giả:

```bash
python -m src.model.training --demo --out runs/demo --folds 3 --epochs 60 --no-onnx
```

Chỉ chạy một vài fold để kiểm tra nhanh:

```bash
python -m src.model.training --data dataset.npz --out runs/smoke --folds-to-run 1 --no-onnx
```

Không huấn luyện model full-data:

```bash
python -m src.model.training --data dataset.npz --out runs/cv_only --no-full
```

## 2. Huấn luyện bằng Python API

```python
import numpy as np
from src.model.training import Config, run_training

X = ...          # (N, 30, 434) float32
y = ...          # (N,) int
classes = [...]  # list[str]
groups = [...]   # (N,) video/người/lần ghi

cfg = Config(
    max_epochs=200,
    min_epochs=30,
    patience=30,
    d_model=128,
    gru_hidden=96,
    head="cosine",
    batch_size=0,       # tự chọn
    seed=42,
)

result = run_training(
    X, y, classes,
    groups=groups,
    out_dir="runs/vsl",
    cfg=cfg,
    folds=5,
    add_full=True,
    export_onnx_model=True,
)

print(result["cv_acc_mean"], result["cv_acc_std"])
print(result["temperature"], result["reject_threshold"])
```

Loại mẫu augment khỏi validation (vẫn dùng để train):

```python
result = run_training(
    X, y, classes,
    groups=groups,
    validation_mask=~augmented,   # bool (N,)
    out_dir="runs/vsl_aug",
)
```

Khi `validation_mask` không phải toàn `True`, `groups` là bắt buộc và mỗi group phải còn ít nhất một mẫu gốc trong validation.

## 3. Chuẩn bị dataset đúng định dạng

```python
from src.data.data_reader import DataHandler
from src.features.extract import process_sequence

handler = DataHandler(processor=process_sequence)
handler.save_npz("dataset.npz", group_by="sample")
```

Nếu tự tạo `.npz`:

```python
np.savez_compressed(
    "dataset.npz",
    X=X.astype("float32"),           # (N, 30, 434)
    y=y.astype("int64"),             # (N,)
    classes=np.asarray(classes),     # (C,)
    groups=np.asarray(groups),       # (N,)
)
```

## 4. Dự đoán offline

### Từ clip BGR

```python
from src.model.predict import VSLPredictor

predictor = VSLPredictor()  # runs/best/ensemble.pt (run mới nhất)

result = predictor.predict_frames(
    frames_bgr,
    mirror_data=False,   # phải khớp lúc thu thập dữ liệu
    top_k=3,
)
print(result)
```

### Từ raw features `(T, 383)`

```python
result = predictor.predict_raw(raw_features, top_k=3)
```

### Từ processed features `(30, 434)`

```python
result = predictor.predict_processed(sequence, top_k=3)
```

### Chọn checkpoint cụ thể

```python
predictor = VSLPredictor("runs/vsl/ensemble.pt", min_confidence=0.7)
print(predictor.classes)
print(predictor.target_len, predictor.feature_dim)
print(predictor.threshold)
```

### Đọc kết quả

```python
{
    "label": "xin chào" or None,
    "confidence": 0.93,
    "accepted": True,
    "top": [
        {"label": "xin chào", "confidence": 0.93},
        {"label": "cảm ơn", "confidence": 0.04},
    ],
}
```

Nếu `accepted = False`, `label = None`; `top` không chứa mục `"unknown"`, nhưng `confidence` là xác suất cao nhất.

## 5. Dự đoán realtime

```python
from src.model.predict import VSLPredictor, StreamConfig

predictor = VSLPredictor("runs/vsl/ensemble.pt", min_confidence=0.7)

config = StreamConfig(
    window_seconds=2.0,
    min_window_seconds=1.5,
    min_frames=8,
    predict_every=3,
    stability_frames=3,
    no_hand_timeout=0.6,
    mirror_data=False,
    top_k=3,
)

with predictor.open_stream(config) as session:
    for frame in camera_frames:
        state = session.update_frame(frame)
        print(state["status"], state["stable_label"])
        if state["stable_label"]:
            print("Chốt:", state["stable_label"])
```

Hoặc tự tạo session:

```python
session = predictor.open_stream(config)
try:
    state = session.update_frame(frame_bgr)
finally:
    session.close()
```

Reset cửa sổ khi bắt đầu câu mới:

```python
session.reset()
```

### Trạng thái stream

| `status` | Ý nghĩa |
|---|---|
| `idle` | Không có tay / hết `no_hand_timeout` |
| `collecting` | Đang thu frame, chưa đủ `min_frames` hoặc `min_window_seconds` |
| `ready` | Đủ dữ liệu nhưng chưa có nhãn ổn định |
| `predicting` | Đã dự đoán, có thể có `stable_label` |

Các trường khác: `prediction` (dict hoặc `None`), `stable_label`, `hand_present`, `frames`, `duration`.

## 6. Dùng checkpoint trong web server

```python
from flask import Flask, jsonify
from src.model.predict import VSLPredictor

app = Flask(__name__)
predictor = VSLPredictor("runs/vsl/ensemble.pt")  # tạo 1 lần
sessions = {}                                     # 1 session / client

@app.post("/stream/<client_id>")
def update(client_id):
    session = sessions.setdefault(client_id, predictor.open_stream())
    state = session.update_frame(get_frame_from_request())
    return jsonify(state)

@app.delete("/stream/<client_id>")
def disconnect(client_id):
    session = sessions.pop(client_id, None)
    if session:
        session.close()
    return jsonify(ok=True)
```

Quy tắc:

- `VSLPredictor` dùng chung được giữa các request.
- `VSLStreamSession` **không** dùng chung; mỗi client/camera một session.
- Luôn `close()` session khi client ngắt kết nối.
- `mirror_data` phải giống lúc thu thập dữ liệu (webcam thường lật gương, video upload thì không). Người ký thuận tay trái thì đảo lại: dữ liệu hiện có do người thuận tay phải ký, lật ảnh làm tay trái được nhận như tay phải. Web suy ra giá trị này từ lựa chọn "Tay thuận".

## 7. Tham chiếu nhanh

| API | Input / tham số | Output |
|---|---|---|
| `Config(...)` | Cấu hình kiến trúc/tối ưu | dataclass |
| `run_training(...)` | `X, y, classes, groups, out_dir, folds...` | dict metrics + đường dẫn |
| `train_one(...)` | tensor train/val | `(model, info)` |
| `load_dataset(path)` | `.npz` | `X, y, classes, groups` |
| `load_ensemble(path, device)` | checkpoint | `(VSLEnsemble, checkpoint)` |
| `predict_topk(ens, X, classes, k, thr)` | `(B,T,D)` | list top-k |
| `VSLPredictor(path, device, min_confidence)` | checkpoint | predictor |
| `predict_processed(seq, top_k)` | `(30, 434)` | dict JSON |
| `predict_raw(raw, top_k)` | `(T, 383)` | dict JSON |
| `predict_frames(frames, mirror_data, top_k)` | iterable BGR | dict JSON |
| `open_stream(config)` | `StreamConfig` | `VSLStreamSession` |
| `StreamConfig(...)` | cấu hình cửa sổ | dataclass đã validate |
| `VSLStreamSession.update_frame(frame, now=None)` | BGR frame | dict trạng thái |

## 8. Lỗi thường gặp

| Lỗi | Nguyên nhân / cách sửa |
|---|---|
| `FileNotFoundError: No ensemble.pt found under runs/` | Chưa train hoặc sai thư mục; truyền đường dẫn checkpoint |
| `ValueError: Checkpoint expects D features...` | Extractor hiện tại khác checkpoint; train lại |
| `ValueError: Expected processed features (30, 434)` | Truyền nhầm raw `(T,383)`; dùng `predict_raw` |
| `ValueError: Expected nonempty raw features (frames, 383)` | Clip rỗng hoặc sai chiều |
| `ValueError: Features cannot contain infinity` | Dữ liệu hỏng |
| `IndexError` khi dự đoán bị từ chối với `top_k=1` | `predict_processed` bỏ mục `"unknown"` khỏi danh sách; dùng `top_k >= 2` |
| `ValueError: Group ... has no original validation sample` | `validation_mask` loại hết mẫu gốc của một group |
| `ValueError: Class ... needs at least k independent source groups` | Thiếu mẫu gốc độc lập; giảm `folds` hoặc thêm dữ liệu |
| CV accuracy quá cao bất thường | Thiếu `groups` hoặc trùng lặp giữa train/val |
| `ModuleNotFoundError: sklearn` | `pip install scikit-learn` |
| ONNX export thất bại | `pip install onnx`; checkpoint `.pt` vẫn dùng được |

## 9. Quy trình đầy đủ

```text
DataHandler(processor=process_sequence)
  → save_npz("dataset.npz", group_by="sample")
  → python -m src.model.training --data dataset.npz --out runs/vsl
  → VSLPredictor("runs/vsl/ensemble.pt")
  → predict_frames(...) hoặc open_stream(...)
```

## 10. Thử nhận diện liên tục trên camera Python

Từ thư mục gốc, chạy lệnh sau để xem chuỗi nhãn thô với checkpoint hiện có.

```bash
.venv/bin/python -m src.app --continuous --no-llm
```

Có thể chỉ định `--checkpoint`, `--min-confidence`, `--min-gap` và `--mirror-data` như chế độ thường. Trên macOS chế độ này dùng CPU với một luồng PyTorch để giảm chi phí xử lý batch nhỏ. `--fast` và `--continuous` là hai chế độ riêng.

- Camera mặc định 1280×720 và yêu cầu 30 FPS. Có thể đổi kích thước bằng `--resolution`. Màn hình hiển thị hình mới nhất. MediaPipe xử lý từng frame theo thời điểm thu hình, đồng thời decoder xử lý đặc trưng của các frame trước. Khi kết quả trễ hơn 150 ms, ứng dụng tạm ẩn các điểm trên tay và cơ thể.
- Bộ đệm trong RAM mặc định chứa tối đa 60 frame đang xử lý hoặc chờ xử lý, tương đương khoảng 2 giây ở 30 FPS. App bắt đầu nhận diện ngay khi có dữ liệu. Khi ký hiệu nhanh, bạn có thể hạ tay và để app xử lý nốt. Nhấn Q cũng sẽ xử lý hết phần còn lại trước khi in chuỗi cuối.
- **Chờ** là số frame còn trong hàng đợi, gồm cả frame đang xử lý. **Bỏ** xuất hiện khi hàng đợi đầy và đếm các frame mới bị bỏ qua từ lần xóa gần nhất. Có thể tăng dung lượng bằng `--buffer-frames 90`. Bộ đệm lớn hơn dùng thêm RAM và có thể tăng độ trễ khi máy liên tục xử lý chậm hơn camera.
- Thực hiện các ký hiệu khác nhau liên tiếp. Dòng **Dự đoán** hiển thị kết quả của cửa sổ ngắn nhất nếu được chấp nhận, nếu không thì lấy cửa sổ có độ tin cậy cao nhất. Dòng **Từ** hiển thị kết quả đã chốt bằng quy hoạch động.
- Hạ tay ít nhất 0,6 giây để chốt phần cuối và cho phép lặp cùng một nhãn. Nhấn R để xóa, Backspace để bỏ từ cuối, Q để chốt phần còn lại và thoát.
- Mỗi 2 frame có tay hoạt động, decoder thử các độ dài 6, 8, 12, 16, 22, 30 và 38 frame trong phần chưa chốt. Mỗi đoạn được xử lý riêng bằng `process_sequence` rồi dự đoán chung một batch. Các đoạn bị từ chối không tham gia giải mã.
- Decoder tối đa hóa tổng điểm của các đoạn không chồng lấn, cho phép bỏ trống khoảng chuyển tiếp. Điểm mỗi đoạn bằng độ dài nhân trung bình của confidence và probability gap, trừ 3 điểm để hạn chế chia nhỏ. Decoder chốt sớm khi đoạn đầu của chuỗi tối ưu kết thúc tại frame hiện tại và có cùng nhãn trong 2 lần quét liên tiếp với độ tin cậy lần cuối từ 80%, hoặc 3 lần nếu thấp hơn. Với đoạn đã kết thúc, decoder chờ 4 frame trước khi chốt nếu đoạn đó vẫn thuộc chuỗi tối ưu. Thời gian thực tế phụ thuộc tốc độ camera và việc ranh giới thay đổi.
- Các tham số nằm trong `ContinuousConfig` ở `src/model/continuous.py`. Với dữ liệu đã trích xuất, tạo một `ContinuousDecoder(predictor)` cho mỗi luồng, gọi `push(feature)` cho từng frame có tay hoạt động và `flush()` khi ngắt chuỗi. Cả hai trả về danh sách `Segment`. Khoảng `[start, end)` tính theo số frame đã đưa vào decoder.

### Tự thích nghi theo nhịp ký

Camera Python và phiên web liên tục dùng chung decoder. Decoder đếm số frame **có tay hoạt động** từ cuối đoạn chốt một nhãn mới, hoặc từ đầu luồng nếu chưa chốt từ nào. Các đoạn lặp lại cùng nhãn không đặt lại bộ đếm. Đây là cách ước lượng nhịp ký khi chạy trực tuyến, nên những đoạn model chưa nhận ra từ cũng có thể bị coi là ký chậm.

- Trước `slow_after=24` frame, decoder giữ nguyên cách chốt nhanh. Ở 30 FPS, 24 frame tương đương khoảng 0,8 giây. Nếu thiết bị chỉ thu được 15 FPS thì cần khoảng 1,6 giây.
- Từ mốc này, nếu chỉ có nhãn mới với độ tin cậy dưới `slow_confidence=0.84`, decoder đợi thêm tối đa `slow_lookahead=16` frame tính từ cuối ứng viên đầu tiên trước khi xét đường đi như bình thường. Khi nhận lại nhãn cũ hoặc thấy dự đoán đủ chắc chắn, decoder loại các đoạn yếu chồng lên bằng chứng đó. Các đoạn rời nhau vẫn được xét riêng.
- Chốt nhãn khác sẽ bắt đầu lại chu kỳ nhanh. `flush()` bỏ qua thời gian chờ còn lại và xóa trạng thái nhịp ký. Dùng `ContinuousConfig(adaptive=False)` để đối chiếu với decoder cũ.

### Lọc tư thế trung gian khi chuyển ký hiệu

`ContinuousConfig(transition_guard=True)` bật mặc định. Khi đã có một nhãn, decoder kiểm tra các dự đoán ngắn có nhãn mới trước khi đưa vào quy hoạch động. Bộ lọc dùng chuyển động đầu ngón tay trong hệ tọa độ lòng bàn tay, hướng bàn tay và vị trí lòng bàn tay trong ảnh. Bỏ qua tay nghỉ hoặc mất dấu. Dùng cùng quy tắc cho mọi cặp nhãn.

- Trong 6 frame gần nhất, decoder so sánh các tư thế cách nhau 2 frame để tìm 5 frame liên tiếp tương đối ổn định. Với cửa sổ 6 frame, decoder còn đo độ dịch chuyển từ đầu tới cuối để phát hiện đổi dáng từ từ.
- Lớp tĩnh lấy từ bộ phân loại tĩnh đang bật hoặc danh sách tĩnh của dự án. Lớp động được phép di chuyển nhiều hơn. Cửa sổ từ 8 frame với độ tin cậy từ 90% và mọi cửa sổ từ 12 frame vẫn được xét bình thường.
- Dự đoán bị lọc không xuất hiện ở phần xem trước và không thể tự chốt khi hạ tay. Nếu cửa sổ ngắn nhất bị lọc và chưa có đường đi, decoder vẫn nhớ một lượt xác nhận cho lần quét tiếp theo. Kết quả phải được xác nhận bằng một đoạn qua bộ lọc. Bộ lọc dùng lại các frame và dự đoán có sẵn.
- Với dự đoán tĩnh đạt ít nhất 90% trên cửa sổ 6 frame, decoder kiểm tra riêng 5 frame đầu và 5 frame cuối. Nếu một đoạn có tay liên tục, cả chuyển động cách 2 frame lẫn độ dịch chuyển hai đầu đoạn đều không quá 0,23, decoder giữ ứng viên để quy hoạch động xét. Cách này cho phép một frame nối ở đầu hoặc cuối cửa sổ mà không chờ thêm frame. Dùng `ContinuousConfig(recover_short_hold=False)` để đối chiếu với bộ lọc trước đó.
- Dùng `ContinuousConfig(transition_guard=False)` để bỏ bộ lọc và bước kiểm tra bổ sung.

### Chuyển từ chậm sang nhanh

Sau khi đã chốt một từ và qua 24 frame có tay chưa đổi nhãn, decoder kiểm tra hai lần quét liên tiếp. Mỗi lần lấy dự đoán được chấp nhận có độ tin cậy cao nhất trong các cửa sổ đến 8 frame. Nếu hai lần cùng nhận ra một nhãn mới, lần đầu từ 80% và lần sau từ 84%, decoder có thể chốt sớm. Đoạn được chọn bằng quy hoạch động vẫn phải cùng nhãn, đạt 84%, dài tối đa 12 frame và kết thúc cách hiện tại tối đa một bước quét.

Khi trả nhãn sớm, decoder giữ nguyên ranh giới cũ cho đến lúc quy hoạch động chốt đoạn theo quy tắc thông thường. Đoạn đã báo có thể dài thêm nếu vẫn cùng nhãn. Decoder loại các nhãn khác chồng lên đoạn đó và không phát lại nhãn khi cập nhật ranh giới. Mỗi lần đổi nhãn đều xóa bằng chứng ngắn đã dùng.

Khi không còn thấy tay, camera và server gọi `decoder.pause(elapsed)` với thời gian từ frame có tay gần nhất, tính bằng giây. Sau 100 ms, decoder kiểm tra một lần xem chỉ còn đúng một đoạn ngắn đủ chắc chắn để chốt không. Thao tác này giữ lịch sử và khóa lặp nhãn. Mốc hạ tay để lặp lại từ vẫn là 600 ms. Dùng `ContinuousConfig(fast_switch=False)` để quay về decoder thích nghi trước đó.

Đây là chế độ thử nghiệm cho bộ nhãn của checkpoint. Mô hình có thể nhận nhầm chuyển động nối thành một từ hoặc bỏ qua ký hiệu ngắn hơn cửa sổ nhỏ nhất.

### Kết hợp model tĩnh và động trong chế độ liên tục

Chạy một trong hai lệnh sau từ thư mục gốc. Cả hai dùng cùng bộ đệm camera, cửa sổ đa độ dài và bộ giải mã quy hoạch động.

```bash
.venv/bin/python -m src.app --continuous --fusion split --no-llm
.venv/bin/python -m src.app --continuous --fusion blend --no-llm
```

- `split` dùng `runs/experiments/static/static.npz` cho 19 nhãn tĩnh và `runs/experiments/static/dynamic/ensemble.pt` cho 14 nhãn còn lại. Có thể thay đường dẫn bằng `--static-expert` và `--dynamic-checkpoint`. Thứ tự nhãn động phải trùng với phần bù của các nhãn tĩnh trong file NPZ. Chế độ này không dùng registry và bộ nhớ của checkpoint 33 lớp.
- `blend` dùng `runs/best/ensemble.pt` cùng model tĩnh để điều chỉnh xác suất giữa các chữ cái và nhóm dấu tĩnh. Có thể thay checkpoint bằng `--checkpoint`. Chỉ truyền `--static-expert` cũng chọn cách này.
- Trên mỗi cửa sổ, app kết hợp xác suất trước khi xét `--min-confidence` và `--min-gap`. Riêng với `split`, nếu cửa sổ ngắn nhất nhận được nhãn tĩnh với xác suất từ 95%, decoder bỏ qua các ứng viên động cùng thời điểm kết thúc có xác suất thấp hơn ít nhất 10 điểm phần trăm. Quy tắc thử nghiệm này hạn chế chèn từ ở đoạn chuyển tay và có thể làm mất ký hiệu động kết thúc bằng một tư thế tĩnh.
- `--stroke-gate` là tùy chọn của `split` để giảm điểm tĩnh theo biên độ chuyển động. Mặc định tắt. Bỏ các cờ fusion và đường dẫn của hai nhánh để chạy model gốc.

### Benchmark chế độ liên tục

Đo riêng thay đổi khi ký nhanh với cùng bộ chuỗi đã dùng đo bộ lọc. Xem [kết quả ký nhanh](../../runs/experiments/continuous/transitions/RECOVERY.md).

```bash
.venv/bin/python -m src.app.transition_benchmark --recovery --workers 5 --baseline runs/experiments/continuous/transitions/guard.json
```

Để so sánh với bản trước khi thay bộ lọc, dùng bản ghi kết quả đã lưu. Bỏ `--baseline` để đối chiếu bật và tắt bộ lọc trên cùng phiên bản. Xem [phương pháp và kết quả](../../runs/experiments/continuous/transitions/README.md).

```bash
.venv/bin/python -m src.app.transition_benchmark --workers 5 --baseline runs/experiments/continuous/transitions/previous.json
```

Các lệnh dưới đây tắt bộ lọc tư thế trung gian để giữ mốc so sánh của các thử nghiệm cũ.

Để đối chiếu hai phiên bản thích nghi, chạy từ thư mục gốc. `--switch` lưu riêng báo cáo có hậu tố `_switch`. Bài `mixed` giữ thứ tự đổi nhịp cũ. Bài `interior` đặt các lần tăng tốc trong câu. `after_slow` chỉ đếm từ dài tối đa 12 frame ngay sau từ dài ít nhất 30 frame. `after_slow_interior` loại thêm từ cuối để đo riêng các trường hợp vẫn đang ký. Các ngưỡng phân nhóm chỉ dùng khi tính điểm.

```bash
.venv/bin/python -m src.app.decoder_benchmark --switch --workers 5
.venv/bin/python -m src.app.decoder_benchmark --switch --transitions-only --full --limit 2
```

Để tái hiện so sánh giữa decoder cố định và phiên bản thích nghi trước khi thêm `fast_switch`, dùng hai lệnh sau. Lượt đầu dùng từng model không học các clip đang kiểm tra. Lượt sau đo chi phí xử lý với ensemble đầy đủ, chạy tuần tự một chuỗi mỗi fold. Kết quả lưu riêng trong `runs/experiments/continuous/decoder/`.

```bash
.venv/bin/python -m src.app.decoder_benchmark --workers 5
.venv/bin/python -m src.app.decoder_benchmark --full --limit 1
```

Để so sánh các kiểu fusion, hai lệnh bên dưới giữ decoder cố định như benchmark ban đầu. Thêm `--adaptive` để dùng decoder thích nghi trước khi thêm `fast_switch`, ghi ra `oof_adaptive.json` hoặc `full_adaptive.json`.

```bash
.venv/bin/python -m src.app.continuous_benchmark
.venv/bin/python -m src.app.continuous_benchmark --full --limit 2
```

Lệnh đầu ghép tối đa 5 clip gốc của cùng một fold thành chuỗi, đổi độ dài mỗi ký hiệu thành 60, 45, 30, 20, 12 và 8 frame ở 30 FPS (2,0 giây đến 0,27 giây), nối các clip bằng nội suy tuyến tính, rồi chạy cùng chuỗi qua 5 mode: model gốc, `blend` và `split` với cách chia trong `runs/experiments/static/`, cùng `blend_auto` và `split_auto` với cách chia tự động trong `runs/experiments/continuous/auto/`. Mỗi chuỗi dùng model của fold không học các clip đó. Kết quả gồm WER, số chuỗi đúng hoàn toàn, độ trễ chốt tính từ đầu và từ cuối ký hiệu, thời gian decoder và classifier mỗi frame (chưa gồm MediaPipe), cùng số chuỗi tốt hơn hoặc kém hơn model gốc. `--full` dùng ensemble đầy đủ trên dữ liệu đã học, chỉ dùng để đo thời gian tính. Sau khi train hai nhánh trong notebook, dùng `--auto runs/best/fusion --data data/cache/dataset.npz`. Nhánh trong `--manual` (mặc định `runs/experiments/static`) bị bỏ qua nếu fold không khớp `runs/best`. Kết quả và nhận xét nằm trong `runs/experiments/continuous/README.md`.
