# Cấu trúc dự án VSL Translator

Dịch ngôn ngữ ký hiệu Việt Nam: video BGR → pad 1280×1280 → MediaPipe pose + hand → 383 đặc trưng/frame → chuỗi `(30, 434)` → ensemble phân loại có từ chối → bỏ phiếu → câu tiếng Việt.

Tài liệu thiết kế đầy đủ nằm trong vault Obsidian tại [`vault/Home.md`](vault/Home.md).

---

## 1. Sơ đồ tổng quan

```
vsl-translator-new/
├── src/                    # Mã nguồn Python (package src*)
│   ├── app/                # Ứng dụng realtime, Flask API, LLM ghép câu
│   ├── builtin/            # Wrapper MediaPipe + model .task/.tflite
│   ├── data/               # Lưu trữ dataset, thu thập, re-extract, augment
│   ├── features/           # Pad khung hình, trích đặc trưng, mô phỏng góc nhìn
│   ├── model/              # Huấn luyện, dự đoán, checkpoint, benchmark, chẩn đoán
│   └── visualization/      # Vẽ landmark lên khung hình
├── tests/                  # Unit test (unittest)
├── notebooks/              # Quy trình chính: thu thập → trích đặc trưng → huấn luyện → dự đoán
├── runs/                   # Checkpoint đã huấn luyện (được commit vào git)
├── data/                   # Dataset: raw video, feature đã xử lý, cache .npz
├── docs/                   # Tài liệu theo module + báo cáo
├── vault/                  # Obsidian vault: kiến trúc, thiết kế, workflow
├── external/vsl-web/       # Frontend Next.js (nhận dạng trên trình duyệt + API)
├── graphify-out/           # Knowledge graph sinh bởi graphify
├── pyproject.toml          # Cấu hình package (src*)
├── requirements.txt        # Phụ thuộc Python
├── CLAUDE.md               # Hướng dẫn cho Claude Code
└── README.md               # Giới thiệu và hướng dẫn chạy nhanh
```

---

## 2. Thư mục gốc

| Đường dẫn | Vai trò |
|---|---|
| `README.md` | Giới thiệu, cài đặt, quy trình, cách dùng và chạy test |
| `CLAUDE.md` | Kiến trúc, lệnh thường dùng và quy ước cho Claude Code |
| `pyproject.toml` | Khai báo package `vsl-translator-reworked`, chỉ đóng gói `src*` |
| `requirements.txt` | mediapipe, opencv, numpy, scipy, matplotlib, scikit-learn, flask, torch, requests, Pillow |
| `skills-lock.json` | Khóa phiên bản skill đã cài |
| `overview.html` | Trang tổng quan dự án (xuất sẵn) |
| `.env`, `.env.example` | Biến môi trường (khóa API, không commit) |
| `.gitignore` | Loại trừ file không cần đưa vào git |
| `.vscode/settings.json` | Cấu hình VS Code cho dự án |
| `.venv/` | Virtualenv Python 3.12 (không commit) |
| `.pycaches/`, `__pycache__/` | Bytecode cache (không commit) |
| `vsl_translator_reworked.egg-info/` | Metadata sinh ra khi `pip install -e .` |
| `.claude/` | Cấu hình và memory của Claude Code |
| `.git/` | Lịch sử git |

---

## 3. `src/` — mã nguồn chính

### 3.1 `src/features/` — trích đặc trưng

| File | Vai trò |
|---|---|
| `frame.py` | `frame_padding`: pad khung hình về canvas 1280×1280 (`FRAME_SIZE`) |
| `extract.py` | `extract`: 383 đặc trưng/frame (`FEATURE_DIM`, `FEATURE_VERSION`), `process_sequence` → `(30, 434)`, `still_versions`, `stroke_magnitude` |
| `schema.py` | `EXPECTED_FRAMES=30`, `FRAME_FEATURE_DIM` (re-export từ `extract`) |
| `landmarks.py` | Chuyển landmark giữa dạng JSON/mảng và object kết quả MediaPipe |
| `view.py` | Mô phỏng setup quay khác (yaw/pitch/roll, khoảng cách, FOV, kích thước tay) trên landmark rồi tính lại đặc trưng |
| `camera.py` | Mở webcam ở độ phân giải native lớn nhất |

Các nhóm cột được expose qua `FEATURE_SLICES`, `PRESENCE_SLICE`, `SIDE_COLUMNS`, `LEFT_MIRROR`, `STROKE_SLICE`. Các module khác phải lấy chỉ số từ đây, không hard-code số cột.

### 3.2 `src/data/` — dataset

| File | Vai trò |
|---|---|
| `data_reader.py` | `DataHandler`: quản lý layout `data/raw` và `data/processed`, xuất dataset huấn luyện |
| `data_collect.py` | Ghi clip webcam và chuỗi đặc trưng (`python -m src.data.data_collect -c <class>`) |
| `reextract.py` | Dựng lại đặc trưng và landmark từ video gốc khi đổi extractor |
| `augment.py` | Tạo biến thể từ mẫu gốc, giữ nguyên `origin_sample_id` để không rò rỉ khi validate |

### 3.3 `src/model/` — huấn luyện và suy luận

| File | Vai trò |
|---|---|
| `training.py` | `Config`, `Normalizer`, `Augmenter`, `AdaptiveController`, `VSLNet`, `HandPairNet`, `SignFormer`, EMA, hard-negative margin loss, `run_training`. CLI: `python -m src.model.training` |
| `predict.py` | `VSLPredictor`, `StreamConfig`, `VSLStreamSession`: dự đoán từ feature, clip BGR hoặc stream khung hình |
| `checkpoints.py` | `publish_run`: đưa run mới thành `runs/best`, giữ tối đa `KEEP_RUNS`=5 run |
| `benchmark.py` | Giữ hết một nhóm `class@session` ra khi kiểm tra (`invariance`, `build`, `train`, `eval`) |
| `diagnostics.py` | Kiểm tra: flip do tay thừa, open-set, cặp dễ nhầm, độ bền với nhiễu |
| `evaluation.py` | Metric bổ sung trên OOF logit (chỉ mẫu gốc) |
| `memory.py` | Bộ nhớ mẫu cá nhân: mẫu do người dùng ký hiệu điều chỉnh logit, không cần huấn luyện lại |

### 3.4 `src/app/` — ứng dụng realtime và server

| File | Vai trò |
|---|---|
| `__main__.py` | Entry point `python -m src.app` (webcam) |
| `realtime.py` | Dịch liên tục từ webcam: dự đoán từng frame, bỏ phiếu, chuỗi từ, câu qua LLM |
| `voting.py` | Bỏ phiếu theo frame: một nhãn phải thắng N frame liên tiếp mới thành từ |
| `sentence.py` | `SentenceComposer`, `GroqClient`: ghép câu tiếng Việt từ nhãn bằng LLM trên Groq |
| `fast.py` | Nhánh nhanh: sàng lọc bằng một model, xác nhận bằng ensemble đầy đủ |
| `server.py` | Flask API: dự đoán một clip, phiên stream, bộ nhớ cá nhân (`python -m src.app.server`) |
| `simulate.py` | So sánh nhánh thường và nhánh nhanh trên luồng ký hiệu mô phỏng |
| `live_sim.py` | Phát lại clip gốc qua luồng web, mô phỏng nâng/hạ tay (`--view hard`, `--still`) |
| `static/test_client.html` | Trang thử nghiệm API trên trình duyệt |

### 3.5 `src/builtin/mediapipe_builtin/` — wrapper MediaPipe

| File | Vai trò |
|---|---|
| `defs.py` | Đường dẫn model, kiểu dữ liệu, các cạnh nối landmark |
| `landmarkers_loader.py` | `LandmarkerLoader`: tạo, chạy và đóng pose/hand landmarker (IMAGE và VIDEO) |
| `stream_process.py` | `StreamProcess`: giữ kết quả LIVE_STREAM mới nhất |
| `models/` | `pose_landmarker_full.task`, `hand_landmarker.task`, `blaze_face_short_range.tflite` |

### 3.6 `src/visualization/`

| File | Vai trò |
|---|---|
| `landmarks.py` | `draw`: vẽ landmark pose và tay lên khung hình BGR |

---

## 4. `tests/` — unit test

Chạy bằng `unittest` từ thư mục gốc (không có `__init__.py`, không dùng pytest):

| File | Phạm vi |
|---|---|
| `test_predict.py` | `VSLPredictor`, định dạng JSON, kiểm tra shape |
| `test_reextract.py` | Trích đặc trưng lại |
| `test_feature_augmentation.py` | Augment đặc trưng |
| `test_feature_v3.py` | Schema đặc trưng v3 và các phiên bản sau |
| `test_training_robustness.py` | Tính ổn định của huấn luyện |
| `test_training_p1.py` | Các cải tiến huấn luyện giai đoạn P1 |
| `test_still_negatives.py` | Mẫu “giữ tay” (still negatives) |
| `test_evaluation.py` | Metric đánh giá |
| `test_builtin_collection.py` | Wrapper MediaPipe và thu thập |
| `test_app.py`, `test_fast.py`, `test_server.py` | Ứng dụng realtime, nhánh nhanh, Flask API |
| `test_memory.py` | Bộ nhớ mẫu cá nhân |
| `test_camera.py`, `test_view.py` | Webcam và mô phỏng góc nhìn |
| `test_checkpoints.py` | Quản lý `runs/` |

---

## 5. `notebooks/` — quy trình chính

Chạy theo thứ tự:

| # | Notebook | Vai trò |
|---|---|---|
| 1 | `data_collect.ipynb` | Thu thập video và đặc trưng |
| 2 | `reextract_features.ipynb` | Trích lại đặc trưng sau khi đổi extractor |
| 3 | `augment_features.ipynb` | Augment (tùy chọn) |
| 4 | `train.ipynb` | Huấn luyện ensemble và publish sang `runs/best` |
| 5 | `realtime_predict.ipynb` | Dự đoán realtime bằng webcam |
| — | `alphabet_data_collector.ipynb` | Thu thập dữ liệu bảng chữ cái |
| — | `vsl_model_finetuner.ipynb` | Fine-tune model và publish run |

---

## 6. `data/` — dataset

```
data/
├── raw/<class>/<id>.mp4                     # Video gốc
├── processed/<class>/<id>/<frame>.npz       # Đặc trưng theo frame + meta
├── processed/<class>/<id>/landmarks.npz     # Landmark MediaPipe gốc (chỉ mẫu gốc)
├── processed copy/                          # Bản sao của processed
└── cache/*.npz                              # Dataset đã đóng gói (dataset_v2..v5, raw_v2..v4, bench_*)
```

Tên class được chuẩn hóa NFC và gồm: nguyên âm và thanh (`a`, `e`, `i`, `o`, `u`, `y`, `dấu sắc`, `dấu huyền`, `dấu hỏi`, `dấu nặng`, `dấu ă`, `dấu â,ô,ê`, `dấu ơ,ư`…), phụ âm (`b`, `c`, `g`, `h`, `k`, `l`, `m`, `n`, `r`, `t`, `v`, `đ`…), và từ (`xin chào`, `cảm ơn`, `gặp`, `bạn`, `toi`, `ten_la`, `địa chỉ`…).

---

## 7. `runs/` — checkpoint

| Đường dẫn | Vai trò |
|---|---|
| `runs/best/` | Run đang dùng: `ensemble.pt`, `classes.json`, `folds.json`, `metrics.json`, `samples.json` |
| `runs/<timestamp>/` | Run đã huấn luyện, tối đa 5 run mới nhất được giữ |
| `runs/experiments/` | Thí nghiệm, không bị `publish_run` xóa và không được `VSLPredictor` chọn |

`runs/experiments/` chứa:

- `bench/`: benchmark theo session (`feature`, `landmark`)
- `p1/`, `p2/`, `p3/`: các ladder thí nghiệm (`ladder.py`, `run_step.sh`, `compare.py`, `build_v3.py`, `build_v4.py`, log); `p3/v3_snapshot/` là snapshot `src/` trước v4 để rollback
- `still_neg/`: so sánh trọng số mẫu giữ tay
- `train_speed/`: đo tốc độ huấn luyện
- `vsl_margin_*`: run thử nghiệm hard-negative margin

---

## 8. `docs/` — tài liệu theo module

| Thư mục | Nội dung |
|---|---|
| `docs/README.md` | Chỉ mục tài liệu |
| `docs/data/` | README + usage cho module data |
| `docs/features/` | README + usage cho module features |
| `docs/model/` | README + usage cho module model |
| `docs/mediapipe_builtin/` | README + usage cho wrapper MediaPipe |
| `docs/visualization/` | README + usage cho module visualization |
| `docs/tue-17-11.md` | Review kiến trúc và dữ liệu (17/11) |
| `docs/ml-audit-17-11.md` | Audit ML (17/11) |
| `docs/bao-cao-du-an-30-11.md` | Báo cáo dự án (30/11) |
| `docs/tong-quan-slides.md` | Dàn ý slide tổng quan |
| `docs/ai-nen-tang.html` | Trang HTML về nền tảng AI |

---

## 9. `vault/` — Obsidian vault

| File | Nội dung |
|---|---|
| `Home.md` | Điểm vào vault |
| `Architecture.md` | Kiến trúc tổng thể |
| `Data-Layout.md` | Bố cục dữ liệu |
| `Feature-Contract.md` | Hợp đồng đặc trưng (schema, phiên bản, nhóm cột) |
| `Dependencies-and-Config.md` | Phụ thuộc và cấu hình |
| `Directory-Structure.md` | Mô tả thư mục |
| `Experiment-Tools.md` | Công cụ thí nghiệm |
| `Setup-and-Development.md` | Cài đặt và phát triển |
| `Modules/` | Module-app, -data, -features, -mediapipe-builtin, -model, -visualization, -web |
| `Workflows/` | Workflow-Data-to-Model, Workflow-Realtime, Workflow-Web-API |

---

## 10. `external/vsl-web/` — frontend Next.js

Bỏ qua `node_modules/` và `.next/` (build cache).

```
external/vsl-web/
├── app/
│   ├── layout.tsx              # Layout gốc
│   ├── page.tsx                # Trang nhận dạng chính
│   ├── van-ban/                # Trang văn bản (route đã build trong .next)
│   ├── personalize.tsx         # Cá nhân hóa mẫu người dùng
│   ├── slider.tsx, switch.tsx  # Thành phần giao diện
│   ├── theme-toggle.tsx        # Đổi sáng/tối
│   ├── globals.css
│   └── api/compose/route.ts    # API ghép câu
├── lib/
│   ├── recognizer.ts           # Nhận dạng ký hiệu trên trình duyệt
│   ├── landmarks.ts            # Xử lý landmark phía client
│   ├── voter.ts                # Bỏ phiếu theo frame
│   ├── sentence.ts             # Ghép câu
│   ├── subject.ts              # Chủ ngữ/đối tượng
│   ├── memory.ts               # Bộ nhớ cá nhân
│   └── theme.ts                # Chủ đề giao diện
├── public/mediapipe/           # Model .task, .tflite và WASM của MediaPipe
├── scripts/
│   ├── copy-mediapipe.mjs      # Sao chép tài nguyên MediaPipe
│   └── dev-lan.mjs             # Chạy dev server trong mạng LAN (HTTPS)
├── certificates/               # Chứng chỉ TLS cho LAN (lan-cert.pem, lan-key.pem)
├── AGENTS.md, README.md        # Hướng dẫn cho agent và README của frontend
├── package.json, package-lock.json
├── next.config.ts, tsconfig.json, next-env.d.ts
└── .env.example
```

---

## 11. Luồng dữ liệu chính

```
Webcam / video
   │
   ▼
frame_padding (1280×1280)              src/features/frame.py
   │
   ▼
MediaPipe pose + hand                  src/builtin/mediapipe_builtin/
   │
   ▼
extract → 383 đặc trưng/frame          src/features/extract.py
   │
   ▼
process_sequence → (30, 434)           src/features/extract.py
   │
   ▼
Ensemble (VSLNet / HandPairNet / SignFormer) + từ chối   src/model/
   │
   ▼
Bỏ phiếu theo frame → chuỗi từ        src/app/voting.py
   │
   ▼
Ghép câu tiếng Việt (Groq LLM)         src/app/sentence.py
```

Quy trình huấn luyện: `data/raw` → `reextract` → `augment` → `train` → `publish_run` → `runs/best`.

---

## 12. Lệnh thường dùng

```bash
# Test
.venv/bin/python -m unittest tests.test_predict tests.test_app tests.test_server

# Huấn luyện thử với dữ liệu tổng hợp
.venv/bin/python -m src.model.training --demo --folds-to-run 1 --epochs 5

# Chạy webcam / API
.venv/bin/python -m src.app
.venv/bin/python -m src.app.server --port 8000
```
