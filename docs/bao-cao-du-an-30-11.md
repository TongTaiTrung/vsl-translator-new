# Báo cáo dự án VSL Translator — 30/11/2026

Dịch Ngôn ngữ ký hiệu Việt Nam (VSL) từ video sang văn bản tiếng Việt. Báo cáo tổng hợp từ mã nguồn, `runs/best/metrics.json`, `runs/experiments/` và lịch sử git tại commit `6e2f178`.

## 1. Tóm tắt

| Hạng mục | Hiện trạng |
|---|---|
| Số lớp | 31 (chữ cái, dấu thanh/dấu mũ, từ và cụm từ) |
| Dữ liệu gốc | 421 video (5–30 video/lớp), 1395 mẫu sau augmentation |
| Model đang dùng | `runs/best` (run `20261128_202026`), VSLNet, ensemble 6 model (5 fold + 1 full-data) |
| CV accuracy | 0.9976 ± 0.0048, macro-F1 0.998 (CI 95% accuracy: [0.993, 1.000]) |
| Mô phỏng live (fast, `still_neg/w05`) | 393/421 đúng (93.3%) |
| Test | 185 unit test, tất cả pass (~8 s) |
| Mã nguồn | ~6.6k dòng Python trong `src/` + web app Next.js trong `external/vsl-web` |
| Feature version | v8 |

**Nhận định chính:** độ chính xác CV đã bão hoà và **không còn phản ánh chất lượng thực tế**, vì phần lớn lớp được quay trong một session duy nhất. Rủi ro lớn nhất hiện nay là chênh lệch setup quay (camera, ánh sáng, người ký) và các lớp động (dấu thanh, `gặp`, `ten_la`) bị nhận nhầm hoặc bỏ sót khi dùng live.

## 2. Pipeline

```
video BGR ─► pad 1280×1280 ─► MediaPipe pose + hand ─► 383 đặc trưng/frame
        ─► process_sequence ─► (30, 434) ─► ensemble + từ chối ─► bỏ phiếu ─► câu tiếng Việt
```

- **Trích đặc trưng** (`src/features/extract.py`, 585 dòng): tọa độ tay theo khung lòng bàn tay (`hand_local`), vector tới mũi (`face_vec`), tỉ lệ tay làm proxy độ sâu (`hand_scale`), tiếp xúc tay–thân (`body_contact`), độ cong ngón (`finger_curl`, v7) và độ khép vòng ngón cái–trỏ (`hand_closure`, v8).
- **Chuỗi** (`process_sequence`): resample về 30 frame, thêm 39 cột vận tốc và 12 cột "stroke" (biên độ chuyển động lớn nhất) để bắt các nét vẩy ngắn của dấu sắc/huyền/nặng.
- **Phân loại** (`src/model/training.py`, 1325 dòng): `VSLNet` (GroupStem → MultiScaleBlock → GRU → head), cùng `HandPairNet` và `SignFormer` (SignFormer đã cài và có test nhưng chưa kiểm chứng trên ladder).
- **Suy luận** (`src/model/predict.py`): `VSLPredictor` với từ chối `ambiguous` / `low_confidence`, phiên stream riêng cho mỗi client.
- **Ứng dụng**: webcam (`python -m src.app`), Flask API (`src/app/server.py`: `/api/predict`, `/api/stream`, `/api/memory/...`), web Next.js 16 / React 19 có ghép câu bằng Groq (tuỳ chọn, dùng key của người dùng) và chạy được qua LAN bằng HTTPS.

## 3. Dữ liệu

| Số video | Lớp |
|---|---|
| 30 | `h`, `m` |
| 20 | `a`, `c`, `dấu hỏi`, `dấu ă`, `gặp` |
| 15–16 | `age`, `cảm ơn`, `dấu nặng`, `g`, `i`, `k`, `n`, `r`, `t`, `ten_la`, `u`, `xin chào`, `y`, `địa chỉ` |
| 5 | `b`, `dấu huyền`, `dấu sắc`, `dấu â,ô,ê`, `dấu ơ,ư`, `e`, `l`, `o`, `toi`, `v` |

- Có 10 lớp chỉ có 5 mẫu, nên mỗi fold chỉ còn 1 mẫu validation cho các lớp này và metric của chúng rất nhiễu.
- 11 lớp được đánh dấu động (`dynamic_classes`): `age`, `cảm ơn`, 5 lớp dấu, `gặp`, `ten_la`, `xin chào`, `địa chỉ`.
- Dung lượng: `data/` 1.4 GB, `runs/` 196 MB (`runs/` được commit vào git).
- Augmentation dùng landmark (`src/features/view.py`) để mô phỏng góc camera, khoảng cách, cỡ tay và sai lệch khớp ngón; mẫu augment giữ nhóm của mẫu gốc nên không rò rỉ giữa các fold.

## 4. Kết quả model `runs/best`

**Cấu hình chính:** `vslnet`, `d_model=128`, `gru_hidden=96`, kernel `[3,5,9]`, 2 block, head linear, `presence_norm`, `distractor_geometry`, hard-negative margin 0.8, still negatives với trọng số 0.5. Best epoch là 10–15; temperature = 1.0 (chạm biên); ngưỡng từ chối 0.2.

**Lỗi OOF:** chỉ có 1 lỗi (`c` → `a`). Chỉ `a` (F1 0.976) và `c` (F1 0.974) dưới 1.0.

**Cặp gần nhau nhất** (xác suất trung bình dồn cho lớp đối thủ):

| Lớp thật | Đối thủ | p đối thủ |
|---|---|---|
| dấu hỏi | dấu ă | 0.023 |
| c | a | 0.016 |
| cảm ơn | xin chào | 0.015 |
| toi | l | 0.009 |
| dấu ă | dấu hỏi | 0.008 |
| ten_la | g | 0.006 |

## 5. Mô phỏng live (`src/app/live_sim.py`)

Phát lại clip gốc theo luồng stream với tay giơ lên/hạ xuống, dùng model fold held-out (`runs/experiments/still_neg/`).

**Chế độ thường:** 393/421 đúng (93.3%), 13 sai, 15 bỏ sót, 14 từ thừa. Các lớp yếu:

| Lớp | Đúng | Nhầm chủ yếu |
|---|---|---|
| dấu huyền | 20% | → dấu hỏi |
| dấu ă | 50% | → dấu hỏi |
| age | 67% | bỏ sót |
| cảm ơn | 80% | → xin chào |
| dấu hỏi | 80% | → dấu ă, dấu huyền |

**Chế độ `--still`** (giữ tư thế nhưng không làm động tác; ở đây *bỏ sót là kết quả mong muốn* với lớp động): tổng 298/421. Các lớp động phần lớn đã bị từ chối đúng (`gặp` 0%, `dấu huyền` 0%, `dấu hỏi` 5%), nhưng `xin chào` (73%), `địa chỉ` (80%), `dấu nặng` và `dấu sắc` (60%) vẫn được chấp nhận chỉ từ tư thế tĩnh. Như vậy model vẫn dựa một phần vào hình tay tĩnh ở các lớp này.

## 6. Tiến trình gần đây (42 commit)

- **24/11:** feature v7 (`finger_curl`), quay lại `toi`, chế độ nhận diện turbo x4/x6/x8, web tải MediaPipe từ CDN, câu luôn kết thúc bằng dấu câu.
- **25–26/11:** tối ưu tốc độ, model mới.
- **28/11:** 3 đợt refactor; model hiện tại `20261128_202026`.
- **29/11:** cập nhật `.gitignore`, commit "mixed 2 ways".

## 7. Chất lượng mã và kiểm thử

- 16 module test `unittest`, 185 test, tất cả pass. Phạm vi gồm predictor, re-extract, augmentation, training, server, memory, camera, view, checkpoint và still negatives.
- Quy ước: mỗi file chỉ có 1 doc comment tiếng Anh ở đầu; lý do thiết kế ghi trong vault Obsidian (`vault/`); cột đặc trưng luôn lấy từ `FEATURE_SLICES`, không hard-code chỉ số.
- `publish_run` tự động đưa run mới lên `runs/best` và chỉ giữ 5 run gần nhất.
- Hạn chế: `tests/` không có `__init__.py`, nên phải liệt kê từng module thay vì dùng `discover`.

## 8. Rủi ro và đề xuất

1. **Lệch session/setup (rủi ro cao nhất).** Cần quay một **tập test session mới** (setup khác, người ký khác nếu có thể) và dùng nó làm thước đo chính thay cho CV. Dùng `src/model/benchmark.py` để hold-out theo `class@session`.
2. **Nhóm dấu thanh** (`dấu huyền`/`dấu hỏi`/`dấu ă`) nhầm nhiều khi live. Nên quay thêm mẫu (đặc biệt `dấu huyền` và `dấu sắc`, mới có 5 mẫu) và xem lại cột stroke với nét cong của dấu hỏi.
3. **Lớp động được chấp nhận từ tư thế tĩnh** (`xin chào`, `địa chỉ`, `dấu nặng`, `dấu sắc`): thử tăng `still_negative_weight` hoặc `still_negative_fraction` riêng cho các lớp này.
4. **Lớp ít mẫu** (10 lớp × 5 video): bổ sung lên ít nhất 15 mẫu để metric có ý nghĩa.
5. **Temperature chạm biên** (1.0, `at_bound`): calibration hiện không có tác dụng vì OOF gần như không có lỗi; chỉ nên đánh giá lại khi có tập test session mới.
6. **SignFormer** chưa được kiểm chứng; chỉ nên chạy ladder so sánh sau khi có tập test mới, vì trên dữ liệu hiện tại mọi kiến trúc đều chênh nhau dưới 1 mẫu.

## 9. Tài liệu liên quan

- `vault/Home.md`: kiến trúc, contract đặc trưng, workflow
- `docs/tue-17-11.md`, `docs/ml-audit-17-11.md`: rà soát dữ liệu và ML ngày 17/11
- `external/vsl-web/README.md`: chạy web app và dùng qua LAN
