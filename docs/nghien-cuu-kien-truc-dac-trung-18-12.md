# Nghiên cứu kiến trúc mô hình và trích xuất đặc trưng — 18/12/2026

Câu hỏi: làm thế nào để kiến trúc mô hình tối ưu và mạnh hơn, và trích xuất đặc trưng mạnh hơn, cho pipeline hiện tại (đặc trưng v8, chuỗi `(30, 480)`, ensemble VSLNet).

Báo cáo dựa trên ba nguồn:

1. Mã nguồn và các báo cáo trước: [tue-17-11.md](tue-17-11.md), [ml-audit-17-11.md](ml-audit-17-11.md), [bao-cao-tong-quan.md](bao-cao-tong-quan.md), `runs/experiments/*/README.md`.
2. Phép thử chỉ suy luận (không train) trên `runs/best` (run `20261218_185232`). Script và kết quả nằm trong `runs/experiments/research/` (mục 8).
3. Tài liệu công bố đến tháng 12/2026 (mục 9).

Mức bằng chứng ghi trong ngoặc vuông:

- **[Đo]**: đo trên dữ liệu hoặc checkpoint của dự án.
- **[TL]**: kết quả công bố trong tài liệu, trên dữ liệu khác và nhiều người ký.
- **[GT]**: giả thuyết, cần thí nghiệm để kiểm chứng.

---

## 0. Tóm tắt

1. **Dữ liệu hiện tại không đủ để chọn kiến trúc "mạnh nhất".**
   - Có 521 video gốc của 39 lớp, do 2–3 thành viên nhóm ký (meta chưa ghi ai ký clip nào), và gần như mỗi lớp chỉ có một phiên quay.
   - CV đã bão hoà: 99,2%, khoảng tin cậy 95% là [98,5%; 99,8%].
   - Audit 17/11 cho thấy một mô hình bag-of-frames 16,5k tham số cũng đạt 99,4% (trên bộ 12 lớp lúc đó). Vì vậy kiến trúc nào cũng sẽ "hoà" trên CV.
   - Phải đổi thước đo trước, tức là có tập kiểm tra với người ký khác và phiên khác. Con số thực địa duy nhất hiện có là khoảng 70% (phiên bản 1, với người ký mới).
2. **Tài liệu thống nhất rằng khi dữ liệu ít, độ chính xác lúc dùng thật phụ thuộc chủ yếu vào dữ liệu nhiều người ký, chuẩn hoá đặc trưng và tiền huấn luyện, không phải vào độ lớn mô hình.** [TL]
   - Mô hình pose tiền huấn luyện trên ASL Citizen tra cứu một-mẫu từ điển tiếng ký Flemish (10.235 ký hiệu) đạt Rec@1 0,374. Khi tiền huấn luyện bằng dữ liệu tiếng ký Flemish sẵn có, con số chỉ là 0,089.
   - Chuẩn hoá cộng nội suy khung xương nâng độ chính xác từ 40,0% lên 48,2%.
   - Giữa các họ kiến trúc tốt (GCN, Transformer, Conv1D + Transformer), chênh lệch chỉ vài điểm.
3. **Phép thử mới trên `runs/best`** [Đo]:
   - **Người thuận tay trái** (mô phỏng bằng cách phản chiếu clip): chỉ đúng **10,1%**, so với 99,5% ở clip gốc.
     - Bộ đặc trưng v8 **phản chiếu chính xác**: sai lệch ≈ 0 ở mọi nhóm cột.
     - Vì vậy chỉ cần phản chiếu trước khi dự đoán là lấy lại 99,5%, **không cần quay thêm dữ liệu**.
     - **Ứng dụng đã có sẵn phép lật này:** `mirror_data` (server `--mirror-data`, `StreamConfig.mirror_data`, `mirrorData` trên web). Nhưng nó từng được mô tả là "khớp lúc thu dữ liệu" chứ không phải "tay thuận", và mặc định tắt, nên người thuận tay trái khó biết mình phải bật nó. Đã sửa cùng ngày: web nay có lựa chọn "Tay thuận: Phải / Trái" (mục 4, F1).
   - **Góc quay mô phỏng**: 94,3% với biên độ như lúc train; 86,5–89,2% với biên độ "hard". Lỗi dồn về lớp `m`.
   - **Mô hình dựa vào nhóm đặc trưng nào:**
     - Bỏ toàn bộ nhóm **hình tay**: độ chính xác giảm từ 99,5% xuống 32,3%.
     - Bỏ nhóm **chuyển động**: giảm xuống 80,5%.
     - Bỏ nhóm **vị trí**: vẫn 99,3%, tức mô hình gần như không dùng tới.
     - Nhóm vị trí lại **dễ vỡ nhất** khi đổi góc quay mô phỏng. Độ lệch bằng khoảng 1,5 lần biên giữa các lớp, trong khi của hình tay chỉ khoảng 0,4.
     - Độ lệch này đến từ **góc quay và khoảng cách camera**: chỉ đổi camera vẫn lệch 1,47 lần biên, còn chỉ dời vị trí ký thì 0,64. Độ chính xác cũng vậy: chỉ đổi camera còn 88,3%, chỉ dời vị trí ký vẫn 99,3%.
     - Với bộ từ hiện tại thì chưa ảnh hưởng. Nhưng khi thêm từ chỉ khác nhau ở *vị trí* (một trong 5 thành tố của Thông tư 17), đặc trưng vị trí phải bền hơn.
4. **Đề xuất, xếp theo mức bằng chứng, khả năng đo được và chi phí:**

| # | Việc | Bằng chứng | Đo bằng | Chi phí |
|---|---|---|---|---|
| 1 | **Đo đúng trước**: quay tập kiểm tra với người ký và phiên mới; xin quyền VSL400 và kiểm tra Multi-VSL có trùng từ không | [Đo] [TL] | độ chính xác và macro-F1 xuyên người ký | 1–2 buổi quay; ký thoả thuận dữ liệu (người dùng tự làm) |
| 2 | **Hỗ trợ người thuận tay trái**: trình bày `mirror_data` sẵn có thành lựa chọn "tay thuận" (đã làm 18/12, còn thử với người thật); sau đó mới làm chế độ tự nhận tay thuận (mục 4, F1) | [Đo]: 10,1% → 99,5% | `probe.py` (dòng phản chiếu) | bước đầu đã xong |
| 3 | **Trích lại `landmarks.npz` cho 85 clip** của `bạn`, `có ích`, `d`, `p`, `s`, `x`, `đ` | [Đo] | 521/521 clip có landmark; live_sim đủ 39 lớp | vài phút chạy `reextract` |
| 4 | **Đầu phụ dự đoán thành tố ký hiệu** (hình tay, vị trí, chuyển động, hướng, số tay) | [TL]: +~9 điểm trên WLASL | xuyên người ký; tỉ lệ nhận đúng từ mới | gán nhãn 39 lớp (nhờ giáo viên duyệt) và khoảng 100 dòng code |
| 5 | **Tiền huấn luyện nhánh landmark trên dữ liệu nhiều người ký**, giữ nhánh đặc trưng thủ công (mô hình lai) | [TL] mạnh nhất | như #4 và độ trễ | lớn: trích MediaPipe cho hàng chục nghìn video |
| 6 | **Đặc trưng vị trí bền hơn khi đổi camera** | [Đo] trong bộ mô phỏng: nhóm dễ vỡ nhất | bộ cặp từ chỉ khác vị trí; `probe_view_split.py` | trung bình |
| 7 | **Chữ ký đường đi (log-signature)** cho quỹ đạo, bổ sung cho `PATH` | [TL] [GT] | cặp dấu ă/hỏi/ngã; WER khi ký chậm | nhỏ (chỉ sửa `process_sequence`, train lại) |
| 8 | **Conv1D + Transformer nhỏ, ensemble đa dạng, chưng cất về 1 mô hình** (có thể chạy trên trình duyệt) | [TL] [GT] | mọi metric stress và độ trễ | trung bình đến lớn |

---

## 1. Hiện trạng và giới hạn đo lường

| Hạng mục | Giá trị |
|---|---|
| Dữ liệu | 521 video gốc, 39 lớp (22 chữ cái, 8 dấu, 9 từ), 5–30 video mỗi lớp |
| Phiên quay | Gần như mỗi lớp một phiên. Theo meta, `a` có 2 phiên; theo các audit trước, `m` cũng có 2 phiên |
| Landmark gốc | Có `landmarks.npz` cho 436 clip. Thiếu ở 85 clip (`bạn` 20, `có ích` 15, `d`, `p`, `s`, `x`, `đ` mỗi lớp 10), dù video gốc vẫn còn |
| Mô hình | VSLNet (GroupStem → 2 khối conv đa tỉ lệ → BiGRU → attention pooling), khoảng 480k tham số mỗi mô hình. Ensemble 6 mô hình (5 fold + 1 full-data) |
| CV | 0,992 ± 0,011. Có 4 lỗi: bạn→d, c→a, cảm ơn→xin chào, d→l. Temperature chạm biên 1,0 |

Hệ quả:

- Mỗi lớp gắn với một phiên quay, nên CV đo khả năng nhận lại **người ký và bối cảnh đã thấy**, không đo khả năng tổng quát hoá. Các báo cáo 17/11 và 30/11 đã chỉ ra điều này.
- CV đã bão hoà nên không xếp hạng được kiến trúc. Vì vậy ladder P2/P3 (audit 17/11) phải chấm bằng metric thay thế: đổi nhãn khi có tay khác chen vào, chấp nhận nhầm lớp chưa học, độ bền nhiễu, độ tách cặp khó. Mục 5 cũng chỉ đề xuất các thay đổi **có cơ chế rõ** và có metric thay thế để kiểm chứng, không chọn theo độ "mới".

---

## 2. Phép thử nhanh trên `runs/best` [Đo]

Thiết lập:

- Mỗi clip gốc được chấm bằng **mô hình của fold không thấy clip đó** (OOF).
- "Chấp nhận" theo đúng luật của `VSLPredictor`: xác suất ≥ 0,65 và chênh lệch top-2 ≥ 0,08.

Kiểm tra trước khi tin số liệu:

- Dòng "Gốc (521)" tái lập đúng 0,992 (4 lỗi) như `metrics.json`. Điều này xác nhận mô hình thứ i ứng với fold i.
- Đặc trưng trích lại từ `landmarks.npz` khớp với đặc trưng đã lưu: sai số tuyệt đối lớn nhất ở p95 là 6·10⁻⁸.

### 2.1. Độ chính xác theo điều kiện

| Điều kiện | n | Top-1 | Chấp nhận và đúng | Chấp nhận sai | p(lớp đúng) trung bình |
|---|---:|---:|---:|---:|---:|
| Gốc (521 clip) | 521 | 0,992 | 0,988 | 0,002 | 0,911 |
| Gốc (436 clip có landmark) | 436 | 0,995 | 0,993 | 0,002 | 0,915 |
| Góc quay mô phỏng, biên độ như lúc train | 436 | 0,943 | 0,929 | 0,011 | 0,862 |
| Góc quay mô phỏng "hard" (2 biến thể/clip, seed 0) | 872 | 0,892 | 0,860 | 0,009 | 0,806 |
| Góc quay mô phỏng "hard" (3 biến thể/clip, seed 1) | 1308 | 0,865 | — | — | — |
| **Phản chiếu (người thuận tay trái)** | 436 | **0,101** | 0,050 | **0,055** | 0,084 |
| Phản chiếu rồi chuẩn hoá về tay phải (`SIDE_COLUMNS` / `LEFT_MIRROR`) | 436 | **0,995** | — | — | — |
| Chấm cả clip lẫn bản phản chiếu của nó, lấy bản tự tin hơn (TTA)\*\* | 436 | 0,995 | 0,993 | 0,002 | 0,915 |

\*\* Phản chiếu hai lần trả về đúng clip gốc, nên hai bản được chấm là như nhau dù người ký thuận tay nào. Vì vậy con số này đúng cho cả người thuận tay phải lẫn tay trái.

Nhận xét:

- **Người thuận tay trái gần như không dùng được.**
  - Chỉ `gặp` (ký hiệu hai tay, gần đối xứng) đúng 20/20. `ten_la` đúng 5/15, `age` 4/15. Mỗi lớp còn lại đúng 0–3 clip.
  - Trong 12 cặp nhầm nhiều nhất, 6 cặp đổ về `bạn` (51 clip), 2 cặp về `gặp` (21 clip) và 1 cặp về `xin chào` (14 clip, toàn bộ là `địa chỉ`).
  - Giải thích khả dĩ [GT]: trong dữ liệu train, tay trái chỉ xuất hiện nhiều ở các ký hiệu hai tay (`bạn`, `gặp`, `age`, `ten_la`, `địa chỉ`). Vì vậy mô hình hiểu "một bàn tay ở cột tay trái" là một phần của ký hiệu hai tay.
  - Nguy hiểm hơn, 5,5% clip bị **chấp nhận sai**, tức hệ thống tự tin trả về nhầm từ.
  - Đây là con số khi để mặc định (`mirror_data` tắt). Bật `mirror_data` sẽ lật ảnh trước MediaPipe. Trong mô phỏng, lật video của "người thuận tay trái" thêm một lần chính là video gốc, nên kết quả trở về 99,5%.
- **Bộ đặc trưng v8 đối xứng chính xác** (`probe_mirror.json`): khi chuẩn hoá clip phản chiếu về tay phải, sai lệch so với clip gốc ≈ 0 ở cả 15 nhóm cột (lớn nhất 0,004 độ lệch chuẩn ở một cột `hand_local`). Mọi phép biến đổi cần thiết đã có sẵn trong `SIDE_COLUMNS` và `LEFT_MIRROR`. Chỉ phải đổi thêm dấu thành phần y, z của `inter_hand_vec` và vận tốc của nó.
- **Góc quay "hard"**:
  - Lớp yếu nhất là `b` (6/10), `g` (19/30), `u`, `t`, `m`, `c`.
  - Lỗi dồn về `m` (`probe_hard_conf.json`, 15 cặp nhầm nhiều nhất): 43 clip, từ u, a, g, n, c, dấu ă, h, r, t. Xếp sau là `dấu nặng` (12 clip, từ c, n, age) và `h` (11 clip, từ n, r).
  - `m` và `h` là hai lớp nhiều clip nhất (30 mỗi lớp), và `m` có 2 phiên quay. Giả thuyết [GT]: lớp nhiều mẫu và đa dạng hơn có vùng quyết định rộng hơn, nên thành nơi "hứng" mẫu lệch.
  - Audit 17/11 đã chỉ ra `m`–`n` là cặp gần nhất về đặc trưng: bỏ `m` khỏi tập train thì 100% clip `m` bị đoán là `n`. Ở đây n→m cũng nằm trong nhóm nhầm chính.
  - Đây thêm một lý do để **mọi** lớp đều có nhiều phiên quay, và để cân bằng số mẫu giữa các lớp.

### 2.2. Mô hình dựa vào nhóm đặc trưng nào (ablation)

Cách làm: gán nhóm cột bằng trung bình lúc train, tức là giá trị 0 sau chuẩn hoá, rồi chấm OOF.

| Bỏ nhóm | Số cột | Top-1 gốc | p đúng | Top-1 "hard" | p đúng "hard" |
|---|---:|---:|---:|---:|---:|
| (không bỏ) | — | 0,995 | 0,915 | 0,892 | 0,806 |
| **Toàn bộ vị trí** (`hand_pos`, `inter_hand_vec`, `body_contact`, `hand_contact`, `face_vec`, `hand_scale`) | 61 | 0,993 | 0,910 | 0,891 | 0,794 |
| **Toàn bộ hình tay** (`handshape`, `hand_local`, `finger_curl`, `hand_closure`) | 302 | **0,323** | 0,187 | 0,243 | 0,134 |
| **Toàn bộ chuyển động** (`motion`, `stroke`, `path`) | 97 | **0,805** | 0,557 | 0,692 | 0,459 |
| chỉ `motion` | 39 | 0,972 | 0,642 | 0,844 | 0,524 |
| chỉ `path` | 46 | 0,982 | 0,905 | 0,876 | 0,790 |
| chỉ `hand_local` | 120 | 0,991 | 0,894 | 0,870 | 0,741 |
| chỉ `orientation` | 18 | 0,995 | 0,912 | 0,890 | 0,795 |

Cách đọc bảng:

- Phép thử này đo **mức mô hình đang dựa vào** một nhóm, không đo mức nhóm đó **cần thiết**.
- Các nhóm hình tay chồng thông tin lên nhau, nên bỏ riêng một nhóm sẽ đánh giá thấp vai trò của nó. Vì vậy dùng các dòng "toàn bộ" làm kết luận chính.

### 2.3. Nhóm nào dễ vỡ khi đổi góc quay (không dùng mô hình)

Cách làm:

- Lấy trung bình đặc trưng theo thời gian rồi chuẩn hoá z.
- Phân loại theo tâm lớp gần nhất (NC), bỏ chính clip khi tính tâm.
- "Độ lệch / biên" = khoảng cách giữa clip gốc và bản "hard", chia cho khoảng cách từ clip tới tâm lớp khác gần nhất. Giá trị lớn hơn 1 nghĩa là phép đổi góc đẩy mẫu đi xa hơn biên giữa các lớp.

| Nhóm | Số cột | NC trên clip gốc | NC trên "hard" | Độ lệch / biên (trung vị) |
|---|---:|---:|---:|---:|
| **Vị trí (tổng)** | 61 | 0,812 | **0,351** | **1,50** |
| `hand_pos` | 18 | 0,766 | 0,321 | 1,68 |
| `body_contact` | 22 | 0,606 | 0,218 | 1,85 |
| `face_vec` | 12 | 0,642 | 0,284 | 1,53 |
| `hand_scale` | 2 | 0,188 | 0,083 | 13,5 |
| **Hình tay (tổng)** | 302 | 0,890 | **0,750** | **0,42** |
| `handshape` | 76 | 0,888 | 0,741 | 0,51 |
| `hand_local` | 120 | 0,844 | 0,709 | 0,44 |
| `finger_curl` | 90 | 0,872 | 0,736 | 0,49 |
| `hand_closure` | 16 | 0,729 | 0,518 | 0,68 |
| `orientation` | 18 | 0,791 | 0,642 | 0,60 |
| Chuyển động (tổng) | 97 | 0,420 | 0,312 | 0,77 |

**Tách phần do camera và phần do vị trí ký** (`probe_view_split.py`):

- Mỗi clip rút một lần tham số "hard", rồi tách thành từng phần:
  - "chỉ camera": giữ yaw, pitch, roll và khoảng cách; bỏ dời vị trí, cỡ tay và lệch khớp ngón;
  - "chỉ vị trí ký": chỉ giữ phần dời tay so với thân (`shift`).
- Vì cùng một lần rút, các dòng so sánh ghép cặp được với nhau.

| Phần của "hard" | Top-1 OOF | Vị trí: NC | Vị trí: lệch/biên | Hình tay: NC | Hình tay: lệch/biên | Chuyển động: lệch/biên |
|---|---:|---:|---:|---:|---:|---:|
| Toàn bộ | 0,878 | 0,339 | 1,56 | 0,706 | 0,42 | 0,75 |
| Bỏ dời vị trí | 0,881 | 0,353 | 1,50 | 0,716 | 0,42 | 0,75 |
| Chỉ camera | 0,883 | 0,362 | 1,47 | 0,734 | **0,07** | 0,75 |
| Chỉ dời vị trí ký | **0,993** | 0,663 | 0,64 | 0,892 | 0,00 | 0,07 |

Ba điều rút ra:

- **Nhóm vị trí dễ vỡ vì camera, không phải vì giả định dời vị trí.** Bỏ phần dời vị trí thì độ lệch gần như không đổi (1,56 → 1,50).
- **Độ chính xác giảm cũng hoàn toàn do camera.** Chỉ dời vị trí ký thì mô hình vẫn đúng 99,3%. Điều này khớp với ablation: mô hình gần như không dùng nhóm vị trí.
- **Hình tay gần như bất biến với camera** (0,07 lần biên, đúng như thiết kế `hand_local`/`finger_curl`). Độ lệch 0,42 ở "hard" đến từ phần mô phỏng sai lệch khớp ngón của MediaPipe (`finger_sigma`) và cỡ tay.

### 2.4. Giới hạn của các phép thử

- **Biến thể góc quay sinh từ chính bộ mô phỏng `src/features/view.py`**, cùng bộ đã sinh augmentation lúc train; mức "hard" chỉ mở rộng biên độ.
  - Vì vậy đây là phép thử độ bền **trong họ biến đổi của bộ mô phỏng**, không phải bằng chứng xuyên bối cảnh quay.
  - Tham số `shift` dời tay so với thân theo thiết kế. Phép tách ở cuối mục 2.3 cho thấy nó không phải nguồn chính của độ lệch nhóm vị trí. Dù vậy, biên độ camera trong bộ mô phỏng vẫn là giả định, chưa phải mức dao động đo từ người thật.
- Khi lấy trung bình theo thời gian, thông tin động bị mất, nên NC đánh giá thấp nhóm chuyển động.
- Phản chiếu landmark mô phỏng người thuận tay trái *ký đối xứng hoàn hảo*. Người thật sẽ khác thêm ở cách ký riêng. Dù vậy, mức 10,1% đủ cho thấy đây là lỗ hổng thật.

---

## 3. Tài liệu: điều gì thực sự giúp nhận dạng ký hiệu từ khung xương

### 3.1. Kiến trúc [TL]

| Họ | Đại diện | Điểm chính | Kết quả |
|---|---|---|---|
| GCN đa luồng | SL-GCN trong SAM-SLR (CVPRW 2021) | 4 luồng joint / bone / joint-motion / bone-motion, ghép muộn | Hạng 1 thử thách CVPR 2021 nhận dạng độc lập người ký (AUTSL). Trên VSL400 (chia theo người ký, camera trước): 85,35% top-1, cao nhất trong các baseline\* |
| Transformer trên pose | SPOTER (WACVW 2022), PoseFormer | Nhẹ; chuẩn hoá và augmentation riêng cho pose | SPOTER 83,63% trên VSL400\*, sát SAM-SLR |
| Conv1D + Transformer | Hạng 1 Kaggle GISLR 2023 (250 ký hiệu ASL, landmark MediaPipe) | 192 chiều; (3 khối conv + 1 khối transformer) × 2; BatchNorm + Swish; drop_path 0,2; dropout 0,8 sau pooling và AWP λ = 0,2 chỉ bật từ epoch 15; ensemble 4 seed; train từ đầu | Khoảng 0,89 private LB (nguồn thứ ba, chưa xác minh) |
| Transformer sửa tư thế tay | Siformer (ACM MM 2024) | Sửa tư thế tay theo ràng buộc giải phẫu; cách ly đặc trưng để chịu được thiếu điểm; suy luận thích ứng | SOTA trên WLASL100 và LSA64 |
| Mô hình rất nhỏ | SignBart (2025) | Mã hoá x, y riêng, nối bằng cross-attention | 96,04% trên LSA64 với dưới 0,75M tham số |

\* Số liệu VSL400 lấy từ bản tóm tắt bài báo, cần đối chiếu bảng gốc trong PDF.

Kết luận cho dự án:

- VSLNet hiện tại (nhánh theo nhóm đặc trưng → conv đa tỉ lệ → BiGRU → attention pooling) đã thuộc nhóm kiến trúc hợp lý cho dữ liệu nhỏ.
- Đổi sang GCN hay Transformer lớn hơn **khó** mang lại khác biệt đo được trên dữ liệu một người ký.
- Những thứ tài liệu cho thấy có tác dụng lớn hơn:
  - dùng chung trọng số giữa hai tay kèm chuẩn hoá tay thuận;
  - ensemble gồm các thành viên **khác nhau** (khác luồng, khác kiến trúc);
  - tiền huấn luyện.

### 3.2. Đặc trưng và bộ ước lượng khung xương [TL]

- **MediaPipe vẫn là lựa chọn tốt cho bàn tay** khi ít tài nguyên (De Coster 2023, cùng quy trình phân loại, độ chính xác validation):

  | Bộ ước lượng | Độ chính xác |
  |---|---|
  | MediaPipe 2D | 48,15% |
  | OpenPose | 39,27% |
  | MMPose/HRNet | 36,49% |

  - MediaPipe cũng nhanh nhất: 4,8 FPS trên CPU, so với 1,1–1,3 FPS của hai bộ kia trên GPU (theo cấu hình máy trong bài).
  - Nhược điểm: mất **cả bàn tay** ở 8–11% số frame (corpus VGT), và khoảng 20–24% frame khi ký theo một đánh giá năm 2026. MediaPipe không trả độ tin cậy cho từng điểm.
- **Độ sâu z của MediaPipe kém tin cậy.** Thêm z làm giảm độ chính xác (45,93% so với 48,15%). Điều này khớp với lựa chọn của dự án: giảm trọng số z (`CONTACT_Z`, `TORSO_Z`) và không ước lượng pitch.
- **Chuẩn hoá là then chốt.** Chuẩn hoá cộng nội suy đạt 48,15%; không có cả hai chỉ 40,01%.
- **Chuỗi độ dài thay đổi tốt hơn cửa sổ cố định** (48,15% so với 40,56%). Dự án resample mọi clip về 30 frame. Điểm này đáng thử lại khi đã có tập kiểm tra thật [GT].
- **Bộ ước lượng toàn thân mới hơn (RTMW, DWPose)** [GT]: có thể chính xác hơn với bàn tay nhưng nặng hơn. Báo cáo này chưa tìm được so sánh trực tiếp với MediaPipe trên bàn tay khi ký. Chưa nên đổi khi chưa tự đo trên dữ liệu của dự án.
- **Đặc trưng của các đội đầu GISLR:** tọa độ chuẩn hoá, chuyển động (sai phân trước/sau), 210 khoảng cách giữa các cặp điểm bàn tay, 15 góc ngón. Dự án đã có các đặc trưng tương đương hoặc giàu hơn (`hand_local`, `finger_curl`, `handshape`, `hand_closure`).
- **Chữ ký đường đi (path signature, log-signature):**
  - Bất biến khi đổi tham số thời gian, tức bất biến với tốc độ ký.
  - Gọn, và mã hoá được diện tích có dấu của quỹ đạo, đúng thứ phân biệt ⌣ / ʔ / ∿.
  - Đã dùng cho nhận dạng hành động và cử chỉ từ khung xương (Logsig-RNN; Yang và cộng sự 2017).
- **Âm vị học ký hiệu:**
  - Thêm nhiệm vụ phụ dự đoán thành tố (hình tay, vị trí, chuyển động…) tăng khoảng 9 điểm top-1 trên WLASL (Kezar 2023).
  - Các thành tố nhận ra được với khoảng 85% (Sem-Lex).
  - Thông tư 17 cũng mô tả ký hiệu bằng 5 thành tố, nên hướng này khớp với thiết kế đặc trưng sẵn có của dự án.

### 3.3. Dữ liệu ngoài và tiền huấn luyện [TL]

| Bộ dữ liệu | Ngôn ngữ | Quy mô | Người ký | Cách lấy / giấy phép |
|---|---|---|---|---|
| **VSL400** (Sci Data 2026) | VSL | 400 từ, 74.259 clip, 3 góc quay (trước, trái 45°, phải 45°) | 28 (23 người Điếc), chia tập theo người ký | Metadata CC BY 4.0. Video truy cập có kiểm soát qua **Data Usage Agreement** trên Zenodo. Không có chữ cái ngón tay. Danh sách từ chưa xem được |
| **Multi-VSL** (WACV 2025) | VSL | 1.000 từ, 84.764 video, 3 góc quay | 30 | Google Drive (repo GitHub). **Không ghi giấy phép**, phải hỏi tác giả. File nhãn chỉ có mã số, chưa có từ |
| **PopSign ASL v1.0** (NeurIPS 2023) | ASL | 250 ký hiệu, hơn 210.000 video điện thoại | 47 người Điếc | **CC BY 4.0**. Bản v2 thêm khoảng 170k video từ 49 người. Phụ lục NeurIPS nói dữ liệu được dùng cho "cuộc thi Kaggle" nhưng không nêu cuộc thi nào. GISLR (landmark MediaPipe Holistic, 250 ký hiệu) có thể là dữ liệu này, chưa xác nhận; giấy phép bản Kaggle cũng chưa xác minh |
| **ASL Citizen** (Microsoft, 2023) | ASL | 2.731 ký hiệu, khoảng 84k video webcam | nhiều người ký | Giấy phép Microsoft Research, **chỉ cho nghiên cứu phi thương mại** |
| **FSboard** (CVPR 2025) | đánh vần ngón tay ASL | 3,2 triệu ký tự | 147 | Giấy phép chưa xác minh. Hữu ích cho hình tay chữ cái |

Bằng chứng chuyển giao:

- **Tiền huấn luyện khác ngôn ngữ vẫn có lợi lớn** (Vandendriessche 2025, PoseFormer trên pose và tay MediaPipe):

  | Bộ cần tra cứu | Tiền huấn luyện trên ASL Citizen (Rec@1) | Tiền huấn luyện trên dữ liệu Flemish (Rec@1) |
  |---|---|---|
  | 10.235 ký hiệu Flemish | 0,374 | 0,089 |
  | 100 ký hiệu | 0,888 | 0,506 |

  Đặc trưng **khuôn mặt và khẩu hình làm giảm** khả năng chuyển giao giữa ngôn ngữ.
- **Từ tiếng ký Hà Lan sang tiếng ký Flemish** (De Coster 2023): tinh chỉnh toàn mạng tăng 1,15 điểm cho mô hình pose. **Đóng băng** bộ mã hoá thì **giảm** điểm.
- **Tiền huấn luyện tự giám sát quy mô lớn**:
  - SHuBERT: khoảng 1.000 giờ ASL, đa luồng tay/mặt/thân. Báo cáo cải thiện rõ trên ASL Citizen và Sem-Lex, kém nhẹ trên WLASL2000.
  - Uni-Sign: 69 điểm, mỗi bộ phận một bộ mã hoá GCN.
  - Hướng này mạnh nhưng vượt quá tài nguyên hiện tại của nhóm.
- **Đa góc quay thật** giúp tới +19,75% (Multi-VSL), và mọi baseline của VSL400 đều tăng khi train bằng 3 góc. Đây là "augmentation góc quay" thật, đúng thứ bộ mô phỏng `view.py` đang cố bắt chước.

Rủi ro khi dùng dữ liệu ngoài:

- Biến thể vùng miền: ký hiệu ở VSL400 và Multi-VSL có thể khác cách ký theo Thông tư 17 hoặc vùng Tây Nam Bộ mà nhóm dùng.
- Bối cảnh quay khác.
- MediaPipe Holistic (bản cũ) và Tasks (bản dự án dùng) cho landmark khác nhau. GISLR không có `hand_world`.
- Vì vậy nên **tự trích MediaPipe từ video gốc** bằng chính pipeline của dự án, thay vì dùng landmark có sẵn.

### 3.4. Công thức huấn luyện của các đội đầu [TL]

| Nhóm kỹ thuật | Hạng 1 GISLR | Hạng 2 GISLR | Dự án hiện có |
|---|---|---|---|
| Augmentation hình học | (không có trong phần đã đọc) | affine, lật, **xoay cây ngón tay** | góc quay, khoảng cách, cỡ tay, lệch khớp ngón (`view.py`) |
| Augmentation thời gian | (không có trong phần đã đọc) | nội suy thời gian, che frame/điểm | time-warp, cắt đầu/cuối, che tối đa 6% frame, bỏ ngẫu nhiên nhóm đặc trưng |
| Thay bộ phận cùng lớp | — | có | chưa |
| Regularization | drop_path, **late dropout 0,8**, **AWP** | label smoothing 0,5–0,7, trọng số lớp | dropout, EMA, label smoothing 0,1, hard-negative margin |
| Chưng cất | — | teacher 4 lớp → student 3 lớp | chưa |
| Ensemble | 4 seed | CNN + Transformer khác nhau | 5 fold + 1 full, **cùng kiến trúc** |

---

## 4. Đề xuất cho trích xuất đặc trưng

### F1. Chuẩn hoá tay thuận (ưu tiên cao, bằng chứng [Đo])

- **Đã có sẵn ở mức ảnh:** `mirror_data` lật ảnh theo chiều ngang trước MediaPipe.
  - Server và ứng dụng desktop dùng `cv2.flip` (`src/app/server.py`, `src/app/realtime.py`).
  - Web lật canvas trước khi chạy MediaPipe trên trình duyệt (`external/vsl-web/lib/subject.ts`), rồi mới gửi landmark lên server.
  - Dữ liệu được thu với `mirror=False`, nên người thuận tay trái chỉ cần bật nó là ký hiệu của họ trở thành ảnh gương, tức giống người thuận tay phải.
- **Bước 1 (đã làm 18/12):** đổi cách trình bày, không thêm cơ chế mới.
  - Web thay công tắc "Lật ảnh khi nhận diện (khớp lúc thu dữ liệu)" bằng lựa chọn "Tay thuận: Phải / Trái" ở đầu mục Nhận diện (`external/vsl-web/app/page.tsx`).
  - `mirrorData` được suy ra: Phải giữ giá trị lúc thu dữ liệu, Trái đảo lại.
  - Cài đặt cũ đã bật lật ảnh được chuyển thành "Trái", nên hành vi không đổi.
  - Trợ giúp `--mirror-data` của `src/app/realtime.py` và tài liệu ghi cùng quy tắc.
  - Còn lại: thử với một người thuận tay trái thật.
- **Cảnh báo: không thêm một phép lật `handedness` thứ hai chồng lên `mirror_data`.** Hai lần lật triệt tiêu nhau và đưa người thuận tay trái về lại mức 10%.
- **Bước 2: chế độ tự nhận tay thuận (`auto`).**
  - Dự đoán cả bản gốc lẫn bản phản chiếu, lấy bản tự tin hơn. Trên dữ liệu trong-phiên đạt 99,5% cho cả hai tay.
  - Nên phản chiếu ở mức landmark hoặc đặc trưng, không chạy MediaPipe lần hai trên ảnh lật: MediaPipe chiếm hơn 95% chi phí mỗi frame.
  - Phản chiếu landmark: `x → 1 − x` cho pose và bàn tay, đổi chỉ số trái/phải của pose (11↔12, 13↔14, 15↔16…), `x → −x` cho `hand_world`.
  - Cách tương đương trên đặc trưng: hoán đổi `SIDE_COLUMNS` qua `LEFT_MIRROR`, rồi đổi dấu y, z của `inter_hand_vec` và vận tốc của nó. `probe_mirror.py` cho thấy kết quả khớp tới sai số làm tròn.
  - Mỗi clip có hai lần "cơ hội", nên phải đo tỉ lệ chấp nhận nhầm trên input không phải ký hiệu trước khi bật mặc định.
- **Mẫu do người dùng thêm** (`/api/memory/sample`, registry): web trích mẫu qua cùng bộ dò đã lật, nên mẫu đã ở dạng chuẩn hoá. Cần kiểm tra lại khi người dùng đổi tay thuận sau khi đã lưu mẫu.
- **Không nên** chỉ thêm augmentation phản chiếu lúc train. Mô hình sẽ phải học cả hai phía, tốn dung lượng và dễ nhầm các ký hiệu khác nhau ở phía. Chuẩn hoá thì chính xác và miễn phí.
- **Khoá bằng test:** thêm unit test kiểm `canonical(features(mirror(L))) ≈ features(L)`. Nếu sau này đổi extractor làm vỡ đối xứng, test sẽ báo ngay. Tính đối xứng này cũng là điều kiện để `HandPairNet` và `SignFormer` dùng chung trọng số hai tay một cách đúng đắn.

### F2. Trích lại landmark cho 85 clip (ưu tiên cao, chi phí gần 0)

- `bạn`, `có ích`, `d`, `p`, `s`, `x`, `đ` chưa có `landmarks.npz`, dù video trong `data/raw/` vẫn còn đủ.
- Hệ quả hiện tại:
  - `make_variant` lùi về nhiễu đặc trưng thay vì mô phỏng góc quay;
  - `live_sim` và benchmark liên tục bỏ qua các lớp này (README thí nghiệm tĩnh ghi thiếu `bạn` và `đ`).
- Cách sửa: chạy `src/data/reextract.py` cho các lớp này, rồi augment và train lại.

### F3. Đặc trưng vị trí bền hơn (cần trước khi mở rộng từ vựng) [Đo] [GT]

- **Vấn đề:** nhóm vị trí lệch khoảng 1,5–1,9 lần biên khi đổi góc quay mô phỏng, và phần lớn là do góc quay và khoảng cách camera (mục 2.3: chỉ đổi camera vẫn 1,47). Mô hình hiện gần như không dùng nhóm này (mục 2.2). Khi có cặp từ chỉ khác vị trí, mô hình buộc phải dùng nó.
- **Hướng làm** [GT]:
  1. Mã hoá vị trí thành **mức thuộc vùng cơ thể** (mặt, cằm, ngực, cạnh thân, không gian trung tính), với kernel co theo cỡ người. Mức thuộc vùng chịu được lệch nhỏ tốt hơn tọa độ thô. `body_contact` đã làm theo hướng này; nên có thêm bản chỉ dùng x, y vì z không tin cậy.
  2. Tìm thang đo ít đổi theo góc quay. Độ rộng vai co lại khi người ký xoay so với camera (yaw), nên mọi tọa độ chia cho nó bị phóng to theo. Có thể thử khoảng cách hai mắt, chiều dài cẳng tay, hoặc kết hợp nhiều thang.
  3. Với ký hiệu gần mặt: dùng tọa độ tương đối với mặt.
  4. **Augmentation biên độ ký:** thêm tham số `amplitude` cho `ViewParams`, co giãn quỹ đạo cổ tay quanh giữa hai vai ±20%. Người ký khác nhau ký rộng hẹp khác nhau, và bộ mô phỏng hiện chưa có tham số này.
- **Đo:**
  - Dòng "chỉ camera" của `probe_view_split.py`: độ lệch / biên của nhóm vị trí phải dưới 1.
  - Quay một bộ nhỏ các cặp từ chỉ khác vị trí, rồi so độ tách cặp.

### F4. Chữ ký đường đi cho quỹ đạo [TL] [GT]

- **Làm:** với mỗi tay, tính log-signature bậc 2–3 của quỹ đạo đầu ngón trỏ (đã chuẩn hoá theo điểm đầu và độ dài) và của vector đầu ngón − lòng bàn tay.
  - Thêm một bản có kênh thời gian, để giữ cả nhịp ký.
  - Mỗi tay khoảng 5–14 cột.
  - Bậc 2 chính là diện tích Lévy, tính được bằng numpy trong vài dòng. Bậc cao hơn dùng thư viện `iisignature`.
- **Vì sao:** `PATH` hiện là đặc trưng thủ công (rẽ dọc, độ cong, móc cuối…). Log-signature là mô tả có nền tảng toán học, bất biến tốc độ, bổ sung chứ không thay thế. Trong `closest_rivals` của `metrics.json`, dấu ngã → dấu ă đứng thứ 3 và dấu hỏi → dấu ă đứng thứ 6. Benchmark liên tục cũng chèn thừa dấu hỏi và dấu ă khi ký chậm.
- **Chi phí:** chỉ sửa `process_sequence`, không cần trích lại, nhưng phải train lại. Thêm cột vào cuối chuỗi theo cùng cách `PATH_SLICE` đã làm, để checkpoint cũ vẫn chạy.

### F5. Lọc rung landmark (One-Euro filter) [GT]

- MediaPipe rung từng frame, nhất là ở khớp ngón. `process_sequence` hiện chỉ khử gai lớn.
- Đề xuất:
  - Đo độ rung của `finger_curl` và `hand_closure` trong các đoạn giữ yên của chữ cái tĩnh.
  - Thử bộ lọc One-Euro trên landmark trước `extract`, dùng giống nhau ở train và serve.
- Thay đổi này làm đổi đặc trưng thô, nên phải tăng `FEATURE_VERSION` và trích lại. Chỉ làm khi đo được lợi ích bằng live_sim và tập kiểm tra mới.

### F6. Biểu diễn "di động" để tiền huấn luyện (điều kiện cho A2)

- Định nghĩa một tập đặc trưng mỗi frame **tính được từ mọi nguồn MediaPipe**:
  - 20 điểm `hand_local` của mỗi tay;
  - vị trí và vận tốc cổ tay trong hệ thân;
  - hướng lòng bàn tay;
  - cờ có/không có tay.
- Bỏ các cột phụ thuộc mạnh vào z và khuôn mặt. Khi không có `hand_world`, tính từ landmark ảnh, nhưng phải đo độ lệch giữa hai cách này trên dữ liệu của dự án.

### F7. Những gì không nên thêm lúc này

- Đặc trưng phụ thuộc z hoặc ước lượng pitch: tài liệu và kinh nghiệm của dự án đều cho thấy chúng kém tin cậy.
- Khuôn mặt và khẩu hình: bộ từ hiện tại chưa cần, và tài liệu cho thấy chúng làm giảm khả năng chuyển giao.

---

## 5. Đề xuất kiến trúc

### A1. Đầu phụ dự đoán thành tố ký hiệu (ưu tiên đầu tiên về kiến trúc) [TL]

- **Làm:**
  - Lập bảng thuộc tính cho 39 lớp, nên nhờ giáo viên duyệt:

    | Thuộc tính | Giá trị ví dụ |
    |---|---|
    | Hình tay | A, B, C, O, 1, V, Y… |
    | Vị trí | trung tính, mặt, cằm, ngực, cạnh thân |
    | Chuyển động | không, vẩy xuống, vòng cung, zigzag, lặp… |
    | Hướng lòng bàn tay | trước, trong, xuống… |
    | Số tay | 1, 2 đối xứng, 2 bất đối xứng |

  - Thêm các đầu phân loại phụ trên embedding đã pool, với tổng trọng số loss khoảng 0,3.
- **Vì sao:**
  - Có bằng chứng tăng khoảng 9 điểm (Kezar 2023).
  - Các lớp có chung hình tay hoặc chuyển động được chia sẻ tín hiệu học, điều quý giá khi lớp chỉ có 5 video.
  - Embedding mang cấu trúc thành tố, giúp tính năng thêm từ mới (registry).
  - Cho **phản hồi sư phạm từng thành tố**, ví dụ "hình tay đúng, chuyển động chưa đúng". Điều này khớp mục tiêu giáo dục của đề tài.
- **Đo:**
  - độ chính xác xuyên người ký (tập E0);
  - tỉ lệ nhận đúng từ mới trong `fewshot_eval`;
  - không được giảm trên CV.

### A2. Mô hình lai hai nhánh và tiền huấn luyện [TL] [GT]

```mermaid
flowchart LR
    L["landmark chuẩn hoá<br/>(tay thuận = phải, F1/F6)"] --> H["bộ mã hoá bàn tay dùng chung<br/>20 điểm × 2 tay + token 'vắng tay'"]
    F["480 đặc trưng v8"] --> G["GroupStem (giữ nguyên)"]
    H --> M["ghép + chiếu 192 chiều"]
    G --> M
    M --> T["(3 × Conv1D depthwise + 1 × Transformer) × 2"]
    T --> P["attention + mean + max pooling"]
    P --> C["đầu lớp (cosine)"]
    P --> A["đầu phụ thành tố (A1)"]
    P --> E["embedding cho registry"]
```

- **Nhánh landmark:**
  - Dùng lại `PointShapeEncoder` của `SignFormer` và cơ chế dùng chung trọng số hai tay cùng token "vắng tay" của `HandPairNet`.
  - Cả hai đã có trong `training.py` và có unit test.
- **Khối thời gian:** theo thiết kế hạng 1 GISLR (conv depthwise kết hợp một lớp attention, BatchNorm + Swish, drop_path). Khoảng 0,6–1M tham số, tức vẫn nhỏ và chạy CPU được.
- **Hai giai đoạn:**
  1. **Tiền huấn luyện** nhánh landmark và khối thời gian trên dữ liệu nhiều người ký. Thứ tự ưu tiên:
     - VSL400 hoặc Multi-VSL, vì cùng ngôn ngữ và có 3 góc quay thật;
     - PopSign, vì là CC BY 4.0 và quay bằng điện thoại giống cách dùng của app.

     Trích MediaPipe bằng chính pipeline của dự án. Ước tính thô:
     - VSL400 có khoảng 54 giờ video cho 3 góc, tức khoảng 18 giờ góc trước.
     - Ở 15 fps (tốc độ thu của dự án) là khoảng 1 triệu frame.
     - Với khoảng 34 ms/frame (đo trên M3 trong audit 17/11), mất khoảng 9 giờ cho một tiến trình, ít hơn nếu chạy song song.
  2. **Tinh chỉnh** trên dữ liệu của nhóm, có thêm nhánh đặc trưng v8.
     - Tinh chỉnh toàn mạng với learning rate nhỏ cho phần đã tiền huấn luyện. Không đóng băng (De Coster 2023).
     - Giữ still negatives và tay thứ hai lọt khung.
- **Đo:**
  - xuyên người ký;
  - tỉ lệ nhận đúng từ mới (registry);
  - live_sim "hard" và `--still`;
  - WER khi ký liên tục;
  - độ trễ.

### A3. Ensemble đa dạng và chưng cất [TL] [GT]

- Ensemble hiện là 6 bản của **cùng một** VSLNet trên cùng đặc trưng, nên các thành viên rất tương quan.
- Thay bằng 2–3 thành viên khác nhau, ví dụ VSLNet trên đặc trưng, mô hình lai A2, và một seed hoặc kiến trúc khác.
- Dùng ensemble làm teacher, **chưng cất** về một student (KL trên xác suất mềm, T khoảng 2–4), rồi xuất ONNX INT8.
- Lợi ích phụ: một student khoảng 2–4 MB có thể chạy bằng onnxruntime-web, gỡ phụ thuộc máy chủ (một giới hạn đã nêu trong báo cáo tổng quan). Việc này cần port `extract` và `process_sequence` sang TypeScript, kèm test đối chiếu trên `landmarks.npz`. Đây là việc lớn, làm sau.

### A4. Regularization và augmentation, thử từng thứ một theo ladder [TL]

Mỗi bước 3 seed với fold cố định, như ladder P2/P3:

1. Late dropout (0,5–0,8 sau pooling, bật từ khoảng epoch 15) và AWP (λ 0,1–0,2), theo hạng 1 GISLR.
2. Augmentation theo bộ phận: co giãn chiều dài tay ±15%, xoay và co bàn tay quanh cổ tay, biên độ ký (F3).
3. Thay bộ phận giữa hai clip cùng lớp (hạng 2 GISLR), ví dụ quỹ đạo của clip A với hình tay của clip B. Làm ở mức landmark để giữ nhất quán giữa các nhóm cột.
4. Trọng số lớp hoặc hiệu chỉnh để `m` bớt thành nơi "hứng" mẫu lệch (mục 2.1).

### A5. Nhận diện liên tục (để sau)

- Lỗi chính của decoder hiện tại là chèn thừa khi ký chậm.
- Một đầu CTC hoặc đầu dự đoán ranh giới, huấn luyện trên chuỗi ghép từ clip đơn, có thể giảm lỗi này.
- Chỉ nên làm sau khi có video ký liên tục thật để đo.

---

## 6. Lộ trình thí nghiệm và tiêu chí chấp nhận

| Bước | Việc | Điều kiện trước | Metric chính | Chấp nhận khi |
|---|---|---|---|---|
| E0 | Tập kiểm tra xuyên người ký và phiên: ≥ 2 người mới × ≥ 8 clip mỗi lớp, ngày khác, camera khác. Xin quyền VSL400 và đối chiếu danh sách từ | — | acc và macro-F1 có khoảng tin cậy | Cố định trước mọi tinh chỉnh; chỉ dùng để chấm |
| F1 | Bước 1 (đã làm): trình bày `mirror_data` thành "tay thuận". Bước 2: chế độ tự nhận | — | thử thật với người thuận tay trái; dòng phản chiếu trong `probe.py`; chấp nhận nhầm với input không phải ký hiệu | Bước 1: người thuận tay trái được nhận như người thuận tay phải. Bước 2: ≥ 0,99 OOF, chấp nhận nhầm không tăng |
| F2 | Trích lại landmark cho 85 clip | — | 521/521 clip có landmark | live_sim đủ 39 lớp |
| A1 | Đầu phụ thành tố | E0 | xuyên người ký; từ mới (`fewshot_eval`) | tăng có ý nghĩa qua 3 seed, CV không giảm |
| A2 | Tiền huấn luyện và mô hình lai | E0, F6, quyền dữ liệu | như A1, thêm độ trễ | tăng xuyên người ký ≥ 5 điểm; độ trễ ≤ 2 lần hiện tại |
| F4 | Log-signature | — | độ tách cặp dấu; WER ký chậm | WER ở 60 frame/ký hiệu giảm, không mất ở tốc độ nhanh |
| F3 / A4 | Vị trí bền và augmentation | E0 | dòng "chỉ camera" của `probe_view_split.py`; cặp từ chỉ khác vị trí | độ lệch / biên của nhóm vị trí < 1 |
| A3 | Ensemble đa dạng và chưng cất | A2 | mọi metric stress, độ trễ | student kém teacher ≤ 0,5 điểm |

Nguyên tắc giữ từ các audit trước:

- Mỗi thay đổi là một thí nghiệm có đối chứng: cùng fold, ≥ 3 seed, không gộp nhiều thay đổi vào một lần chạy.
- Augmentation luôn đi cùng nhóm với video gốc; chỉ chấm trên mẫu gốc.

---

## 7. Không nên làm lúc này

- **Tăng độ lớn hoặc độ sâu mô hình:** không có cách đo lợi ích, lại tăng rủi ro mô hình học dấu vết của phiên quay.
- **Thêm luồng RGB hoặc optical flow:** đi ngược thiết kế bảo mật (chỉ gửi khung xương, không gửi ảnh) và tốn tính toán.
- **SupCon hoặc triplet trên dữ liệu một phiên mỗi lớp:** mô hình sẽ học tín hiệu phiên (audit 17/11).
- **Chọn kiến trúc theo CV.**

---

## 8. Tái lập

Chạy từ thư mục gốc. Kết quả phụ thuộc checkpoint `runs/best` lúc chạy (ở đây là `20261218_185232`).

```bash
.venv/bin/python -m runs.experiments.research.probe > runs/experiments/research/probe.json
```

```bash
.venv/bin/python -m runs.experiments.research.probe_mirror > runs/experiments/research/probe_mirror.json
```

```bash
.venv/bin/python -m runs.experiments.research.probe_hard_conf > runs/experiments/research/probe_hard_conf.json
```

```bash
.venv/bin/python -m runs.experiments.research.probe_view_split > runs/experiments/research/probe_view_split.json
```

- `probe.py`: OOF trên clip gốc, góc quay mô phỏng (train/"hard"), phản chiếu, ablation nhóm và NC theo nhóm. Chạy khoảng 5 phút trên máy phát triển.
- `probe_mirror.py`: kiểm tra tính đối xứng của hợp đồng đặc trưng và độ chính xác sau khi chuẩn hoá tay thuận.
- `probe_hard_conf.py`: các cặp nhầm chính ở góc quay "hard".
- `probe_view_split.py`: tách góc quay "hard" thành phần do camera và phần do vị trí ký, rồi đo độ chính xác và độ nhạy theo nhóm. Chạy khoảng 1 phút.

---

## 9. Nguồn

Kiến trúc và công thức huấn luyện:

- Jiang và cộng sự, *Skeleton Aware Multi-modal Sign Language Recognition* (SAM-SLR, CVPRW 2021): [arXiv 2103.08833](https://arxiv.org/abs/2103.08833); SAM-SLR-v2: [arXiv 2110.06161](https://arxiv.org/pdf/2110.06161)
- Boháček & Hrúz, *Sign Pose-based Transformer for Word-level Sign Language Recognition* (SPOTER, WACVW 2022): [PDF](https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.pdf)
- Hoyeol Sohn, *1st place solution – 1DCNN combined with Transformer* (Kaggle GISLR): [writeup](https://www.kaggle.com/competitions/asl-signs/writeups/hoyeol-sohn-1st-place-solution-1dcnn-combined-with)
- Lời giải hạng 2 GISLR: [github.com/ffs333/2nd_place_GISLR](https://github.com/ffs333/2nd_place_GISLR)
- Pu, Lim & Chong, *Siformer* (ACM MM 2024): [arXiv 2503.20436](https://arxiv.org/abs/2503.20436)
- *SignBart* (2025): [arXiv 2506.21592](https://arxiv.org/abs/2506.21592)
- *Dynamic Spatial-Temporal Aggregation for Skeleton-Aware SLR* (DSTA-SLR): [arXiv 2403.12519](https://arxiv.org/pdf/2403.12519)

Đặc trưng, ước lượng khung xương, âm vị học:

- De Coster và cộng sự, *Towards the extraction of robust sign embeddings for low resource sign language recognition* (2023): [arXiv 2306.17558](https://arxiv.org/html/2306.17558)
- *Evaluation of Pose Estimation Systems for Sign Language Translation* (2026): [arXiv 2604.24609](https://arxiv.org/html/2604.24609)
- Kezar, Thomason & Sehyr, *Improving Sign Recognition with Phonology* (EACL 2023): [arXiv 2302.05759](https://ar5iv.labs.arxiv.org/html/2302.05759)
- Kezar và cộng sự, *The Sem-Lex Benchmark* (ASSETS 2023): [arXiv 2310.00196](https://arxiv.org/abs/2310.00196v1)
- Liao và cộng sự, *Logsig-RNN* (2021): [arXiv 2110.13008](https://ar5iv.labs.arxiv.org/html/2110.13008); Yang và cộng sự, *Developing the Path Signature Methodology and its Application to Landmark-based Human Action Recognition* (2017): [arXiv 1707.03993](https://arxiv.org/pdf/1707.03993)

Dữ liệu và tiền huấn luyện:

- *A Multi-view Dataset for Vietnamese Word-Level Sign Language Recognition* (VSL400, Sci Data 2026): [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13812441); Zenodo [10.5281/zenodo.17943574](https://doi.org/10.5281/zenodo.17943574); Data Usage Agreement: [zenodo.org/records/21366957](https://zenodo.org/records/21366957)
- Dinh và cộng sự, *Sign Language Recognition: A Large-Scale Multi-View Dataset and Comprehensive Evaluation* (Multi-VSL, WACV 2025): [trang bài báo](https://openaccess.thecvf.com/content/WACV2025/html/Dinh_Sign_Language_Recognition_A_Large-Scale_Multi-View_Dataset_and_Comprehensive_Evaluation_WACV_2025_paper.html); [repo](https://github.com/Etdihatthoc/Multi-VSL_WACV_2025)
- *PopSign ASL v1.0* (NeurIPS 2023): [trang dữ liệu](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/); [bài báo](https://proceedings.neurips.cc/paper_files/paper/2023/hash/00dada608b8db212ea7d9d92b24c68de-Abstract.html)
- *ASL Citizen*: [giấy phép](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/); [bài báo](https://arxiv.org/pdf/2304.05934)
- *FSboard* (CVPR 2025): [arXiv 2407.15806](https://arxiv.org/abs/2407.15806)
- Vandendriessche và cộng sự, *Representing Signs as Signs: One-Shot ISLR to Facilitate Functional Sign Language Technologies* (2025): [arXiv 2502.20171](https://arxiv.org/abs/2502.20171)
- *SHuBERT* (ACL 2025): [arXiv 2411.16765](https://arxiv.org/abs/2411.16765); *Uni-Sign* (ICLR 2025): [arXiv 2501.15187](https://arxiv.org/abs/2501.15187); *SignCLIP* (EMNLP 2024): [arXiv 2407.01264](https://arxiv.org/abs/2407.01264)

Các điểm chưa xác minh được:

- bảng số liệu VSL400 (lấy từ bản tóm tắt);
- điểm 0,89 và tập 118 landmark của hạng 1 GISLR (nguồn thứ ba);
- giấy phép bản Kaggle GISLR và FSboard;
- giấy phép của Multi-VSL;
- danh sách từ của VSL400 và Multi-VSL (để biết có trùng 9 từ của dự án không).
