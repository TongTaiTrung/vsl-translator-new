# VSL Web

Web app Next.js (HTML/CSS thuần, không thư viện UI) để nhận diện ngôn ngữ ký hiệu Việt Nam từ webcam,
tự ghép các từ thành câu hoàn chỉnh bằng Groq với API key của chính người dùng.

## Chạy

1. Chạy Flask API dự đoán ở root dự án (cần checkpoint trong `runs/*/ensemble.pt`):

   ```bash
   .venv/bin/python -m src.app.server --port 8000
   ```

2. Chạy web app:

   ```bash
   cd external/vsl-web
   npm install
   npm run dev
   ```

3. Mở http://localhost:3000, bấm nút tròn **Bắt đầu phiên dịch** trong khung camera. Groq API key (không bắt
   buộc) nhập trong **Cài đặt** (biểu tượng bánh răng góc trên); không có key thì các từ được ghép thô.

Trình duyệt gọi API qua `/vsl-api/...` cùng origin với trang; Next chuyển tiếp tới Flask ở
`VSL_API_ORIGIN` (mặc định `http://127.0.0.1:8000`, xem `.env.example`), nên Flask chỉ cần nghe ở 127.0.0.1.
Muốn trình duyệt gọi thẳng API thì đặt `NEXT_PUBLIC_VSL_API_URL` hoặc đổi trong phần Cài đặt.

### Nhận diện liên tục

Trong **Cài đặt → Nhận diện**, bật **Nhận diện liên tục**. Ký liền các từ khác nhau. Hạ tay ít nhất 0,6 giây để lặp cùng một từ. Dùng **Kết thúc câu** hoặc **Dừng phiên dịch** để xử lý hết phần còn chờ và chốt từ cuối. Đổi chế độ sẽ bỏ các frame chưa chốt, nên kết thúc câu trước khi đổi.

Chế độ này nhắm tới 30 fps. Số fps thực phụ thuộc camera và MediaPipe trên thiết bị. Mỗi phiên có bộ giải mã riêng, dùng các cửa sổ 6–38 frame có tay và quy hoạch động thay cho bộ đếm phiếu. Trình duyệt giữ tối đa 60 frame landmark chờ gửi. Nếu đầy, frame chờ cũ nhất bị bỏ. **Chờ** hiển thị khi có hơn hai frame trong hàng đợi, **Bỏ** đếm các frame bị loại hoặc gửi lỗi. Độ trễ trên màn hình tính từ frame cuối của lần gửi đến khi nhận phản hồi.

`POST /api/stream` với `{"continuous":true}` mở phiên. Gửi landmark và timestamp thu hình (ms) theo thứ tự đến `POST /api/stream/<sid>`. Mỗi phần tử trong `steps` ứng với một frame và có thể chứa nhiều từ trong `commits`. Với mỗi từ, `frames` là số frame có tay được chọn, `back` là số frame có tay sau đoạn đó tính đến bước hiện tại. `preview` là dự đoán tạm. `POST /api/stream/<sid>/flush` chốt phần còn lại. Phiên thường vẫn dùng tốc độ và số phiếu trong cài đặt.

### Mở trên điện thoại / máy khác cùng mạng LAN

Trình duyệt chỉ cho dùng camera trên trang HTTPS (trừ `localhost`), nên chạy dev server bằng HTTPS thay cho
`npm run dev` (Next chỉ cho một dev server mỗi thư mục, hãy tắt cái cũ trước):

```bash
npm run dev:lan
```

Script (`scripts/dev-lan.mjs`) tự tạo chứng chỉ tự ký cho `localhost` + IP LAN hiện tại vào `certificates/`
(tạo lại khi IP đổi), nghe ở `0.0.0.0:3000` và in ra địa chỉ dạng `https://192.168.x.x:3000`. Mở địa chỉ đó
trên điện thoại (cùng Wi-Fi), trình duyệt cảnh báo chứng chỉ thì chọn "Nâng cao → Tiếp tục" (Safari: "Hiển thị
chi tiết → Truy cập trang web này"), rồi cho phép camera. Trên máy chủ vẫn mở được `https://localhost:3000`.
Nếu điện thoại không vào được, kiểm tra tường lửa macOS có cho `node` nhận kết nối đến không.

## Cách hoạt động

- Webcam mở ở độ phân giải 16:9 lớn nhất (giống `src/features/camera.py`).
- **MediaPipe chạy trên trình duyệt** (`lib/landmarks.ts`, `@mediapipe/tasks-vision` cùng phiên bản 1.1.1 với
  MediaPipe Python, chế độ VIDEO, đúng 2 file model `.task` của `src/builtin/mediapipe_builtin/models`, thêm
  `blaze_face_short_range.tflite`).
  **Chỉ nhận diện người chính** (`lib/subject.ts`, `MainSubjectIsolator`): FaceDetector chạy mỗi 4 frame, chọn mặt
  to và gần giữa khung nhất (bỏ mặt rộng < 5% khung), nội suy khung crop đầu + thân trên + sải tay, làm mượt EMA;
  không thấy mặt thì dùng vùng giữa khung. Pose + hand chạy trên ảnh crop đó (cạnh dài ≤ 512 px); tay (tối đa 4)
  được khoá theo cổ tay của pose chính (trong 0.45 × bề rộng vai), các tay khác bị bỏ. `numPoses` mặc định 1
  (`RecognizerOptions.numPoses`, 2 để loại cả người đi ngang phía sau trong vùng crop). Bật "Hiện khung crop người
  chính (debug)" trong Cài đặt để xem khung: liền = khung đã làm mượt, đứt = vùng thực đưa vào model, xanh dương = mặt
  (xanh lá = đã khoá mặt, cam = vùng mặc định).
  Toạ độ crop được đổi về canvas **1280×1280** giống hệt `src/features/frame.py:frame_padding`
  (scale đều cho cạnh dài = 1280, đặt giữa, nền đen; lật gương trước nếu chọn "Tay thuận: Trái" trong Cài đặt,
  vì dữ liệu train do người thuận tay phải ký và không lật, nên lật ảnh làm tay trái được nhận như tay phải)
  để toạ độ landmark chuẩn hoá cùng tỉ lệ như lúc trích đặc trưng train. Chỉ landmark (pose 33 điểm, 0–2 tay
  21 điểm + world landmark, ~2.7 KB JSON/frame) được gửi lên API, không gửi ảnh; server chỉ chạy `extract` và
  model. Mặc định dùng GPU (WebGL, ~34 ms/frame trên máy dev; CPU/WASM ~57 ms), GPU lỗi thì tự chuyển CPU.
- WASM và model được `scripts/copy-mediapipe.mjs` chép vào `public/mediapipe/` (không commit) tự động trước
  `npm run dev` / `npm run build`; chạy tay bằng `npm run mediapipe`. Lần mở camera đầu tiên tải ~31 MB (wasm +
  model). Mặc định trình duyệt lấy chúng từ CDN (jsDelivr cho wasm `@mediapipe/tasks-vision@1.1.1`, Google
  `storage.googleapis.com/mediapipe-models` cho model; giống hệt từng byte bản local) để không phải kéo qua tunnel
  chậm như Tailscale Funnel; CDN lỗi thì tự dùng `public/mediapipe/`. Đặt `NEXT_PUBLIC_MEDIAPIPE_CDN=0` lúc build
  để luôn dùng bản local (ví dụ mạng LAN không có Internet). Đổi phiên bản `@mediapipe/tasks-vision` thì sửa cả
  `TASKS_VISION_VERSION` trong `lib/landmarks.ts`.
- **Giao diện điện thoại** (`pointer: coarse`): khi bắt đầu phiên dịch, camera phủ toàn màn hình (né tai thỏ bằng
  `env(safe-area-inset-*)`); trạng thái và fps ở hai góc trên, phụ đề (các từ vừa ký, từ đang chờ chốt lấp dần theo
  phiếu, câu đã ghép; chưa ký thì hiện câu vừa xong) ở góc dưới trái, nút đổi camera trước/sau, xoá từ cuối, kết
  thúc câu, dừng dọc mép phải. Bấm dừng để về trang thường (cài đặt, hội thoại). Camera trước hiện lật gương, camera
  sau hiện đúng chiều; landmark gửi lên không đổi theo camera vì cả hai đều cho ảnh không lật như webcam lúc thu.
- **Máy chậm (điện thoại), chế độ thường**: MediaPipe trên điện thoại thường không kịp 15 fps. Mọi thứ tính theo thời gian chứ
  không theo số frame: server giữ cửa sổ 2 giây theo timestamp của client và trả `hand_frames`/`buffered` theo
  đơn vị nhịp 15 fps; nhịp dự đoán, thời lượng ghi mẫu cá nhân và cửa sổ của từ đã chốt cũng tính bằng ms. Vòng
  thu dùng `setTimeout` sau mỗi frame (không dồn tick như `setInterval`) để vẫn nhường event loop cho mạng và
  giao diện. Điện thoại (`pointer: coarse`) mở camera trước ở 720p thay vì độ phân giải lớn nhất: model chỉ
  nhận ảnh crop ≤ 512 px nên 4K chỉ làm chậm. HUD hiện fps thu thật (màu cam khi < 12 fps). Phát lại 321 clip
  gốc ở 7.5 fps: cửa sổ theo số frame cũ đúng 89%, ở 5 fps không bao giờ dự đoán; cửa sổ theo thời gian giữ
  nguyên như 15 fps.
- Chế độ thường thu 15 fps, cửa sổ dự đoán 30 frame (2 giây). App mở một phiên `POST /api/stream` (phản hồi phải có
  `landmarks: true`) rồi gửi **từng frame ngay khi detect xong** tới `POST /api/stream/<id>` dạng JSON
  `{ landmarks, timestamps, predict, ... }`. Chỉ mỗi `strideFrames` frame mới gửi `predict: true`; các request
  còn lại chỉ thêm frame vào cửa sổ (`predicted: false`). Server giữ cửa sổ 30 frame; phiên nhận landmark không
  tạo landmarker MediaPipe trên server. Preflight CORS của JSON được cache 1 ngày (`Access-Control-Max-Age`),
  server bật HTTP/1.1 keep-alive. Định dạng landmark: `src/features/landmarks.py`.
- Độ trễ đo trên máy dev (từ lúc chụp frame tới lúc có kết quả, gồm MediaPipe trên trình duyệt): ~50 ms; server
  chỉ còn ~18 ms mỗi request dự đoán. Server mặc định chạy model trên CPU 1 luồng (`--device cpu
  --torch-threads 1`). Luôn chỉ một request đang chạy; HUD trên video hiện độ trễ (di chuột để xem thời gian
  MediaPipe mỗi frame).
- **Tốc độ nhận diện** (Cài đặt, `SPEED_PRESETS` trong `lib/recognizer.ts`): đánh đổi độ chính xác lấy tốc độ.
  Server dự đoán trên `window` frame gần nhất ngay khi có `min_frames` frame (`predict_raw` nội suy về 30).
  Thời gian từ lúc bắt đầu ký tới lúc chốt từ, đo trên trình duyệt:

  | Mức | Cửa sổ | Bắt đầu dự đoán | Gửi mỗi | Chốt từ sau |
  |---|---|---|---|---|
  | Chuẩn | 30 frame (2 s) | 30 frame | 5 frame | ~1.5 s |
  | Nhanh | 20 frame | 12 frame | 3 frame | ~1.0 s |
  | Rất nhanh | 15 frame | 8 frame | 2 frame | ~0.8 s |

  Cửa sổ ngắn hơn thì model thấy ít ký hiệu hơn, dễ nhầm hơn lúc đưa tay lên hoặc chuyển ký hiệu. Giảm
  `Số phiếu để chốt từ` xuống 1 còn nhanh hơn nữa.
- Mỗi phản hồi là một phiếu (`lib/voter.ts`, port từ `src/app/voting.py`): cùng nhãn đủ `Số phiếu để chốt từ`
  lần liên tiếp thì chốt từ. `hand_frames` trong phản hồi phân biệt nghỉ tay / đang vào ký hiệu / đang ký.
- Nghỉ tay liên tục 3 giây (chỉnh được) sau khi đã có từ thì kết thúc câu. Câu được ghép bằng Groq qua route
  `app/api/compose` (prompt port từ `src/app/sentence.py`); không có key hoặc Groq lỗi thì ghép thô.

## Groq API key

Key nằm trên trình duyệt người dùng và được gửi kèm từng yêu cầu ghép câu trong header `x-groq-key`.
Route `/api/compose` chỉ chuyển tiếp nó tới Groq, không lưu và không ghi log. Key chỉ được lưu vào
`localStorage` khi người dùng tích **Ghi nhớ key trên trình duyệt này**.

## Lệnh khác

```bash
npm run typecheck   # kiểm tra kiểu
npm run build       # build production
npm start           # chạy bản build
```
