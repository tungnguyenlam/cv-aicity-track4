# Giải thích chi tiết kiến trúc ORTHO-CAS: Cái gì tái sử dụng, cái gì mới của nhóm?

![ORTHO-CAS: what is reused vs. what is new](ortho_cas_contributions.png)

> Tài liệu đồng hành chuyên sâu cho sơ đồ [`docs/figures/ortho_cas_contributions.png`](ortho_cas_contributions.png) (vẽ bởi [`docs/figures/ortho_cas_contributions.py`](ortho_cas_contributions.py)). Dành cho 4 thành viên nhóm **ORTHO-CAS** chuẩn bị báo cáo tiến độ và trả lời phản biện môn COMP3040/5030 — **AI City Challenge 2026 Track 4** (*Text-Based Person Anomaly Search* — tìm kiếm người có hành vi bất thường bằng văn bản, bộ dữ liệu PAB2026).
>
> **Cách đọc tài liệu này:** Các giải thích đặt `(trong ngoặc đơn)` được chèn chủ động để giải nghĩa nhanh các thuật ngữ dễ gây bối rối hoặc nhắc lại khái niệm đã xuất hiện ở phần trước.

---

## 1. Đọc hình thế nào?

Sơ đồ được mã hóa bằng **màu sắc**, **5 dải chức năng (bands)** và **3 loại mũi tên**. Nắm 3 quy ước này sẽ đọc thông toàn bộ pipeline trong 30 giây.

### Quy ước màu sắc (Legend ở góc trên phải)
| Màu trong hình | Ý nghĩa | Cách nói khi thuyết trình |
| :--- | :--- | :--- |
| **Xám nhạt** (`Reused existing method`) | Phương pháp có sẵn trong literature / mã nguồn mở mà nhóm tái sử dụng | *"Khối này là nền tảng đã được chứng minh tốt, nhóm kế thừa chứ không nhận công."* |
| **Xanh ngọc đậm** (`Our contribution`) | Đóng góp phương pháp của nhóm (*theo hiểu biết của nhóm — to our knowledge*, cần ablation để chứng minh hiệu quả) | *"Đây là phần nhóm thiết kế mới cho bài toán Sim2Real TPAS trong giới hạn ≤ 24 GB VRAM."* |
| **Xanh ngọc nhạt** (`Our engineering/analysis`) | Kỹ thuật dữ liệu, chốt bảo vệ (guardrails), giao thức đánh giá và phát hiện thực nghiệm của nhóm | *"Phần kỹ thuật hệ thống và kiểm toán dữ liệu giúp pipeline chạy sạch và đánh giá công bằng."* |
| **Nền trắng viền xám** | Dữ liệu đầu vào / đầu ra (I/O pills) | Tập dữ liệu train gốc, danh sách Top-$K$ trung gian, và hai đầu ra xếp hạng cuối. |
| **Hình thoi viền cam** | Bộ rẽ nhánh quyết định (`Route?`) | Cổng điều phối chỉ gửi ~30–35% truy vấn khó sang VLM 2B để tiết kiệm tính toán. |
| **Nhãn vàng `NEW`** | Điểm nhấn mới ở Stage 2 | Tín hiệu **Subspace disagreement** (bất đồng giữa 2 nhánh trực giao) tận dụng trực tiếp đầu ra Stage 1. |

### 5 dải (bands) của sơ đồ
1. **Dải `0. DATA` (trên cùng):** Chuẩn bị dữ liệu huấn luyện từ 1.01M ảnh tổng hợp → lọc core-set 200k (tập lõi tinh gọn) → ghép cặp **counterfactual twins** (ảnh song sinh có ngoại hình giống nhưng hành động khác). Dải này **chỉ chạy một lần trước và trong lúc huấn luyện Stage 1**, hoàn toàn không chạy lúc suy luận (inference).
2. **Dải `STAGE 1 — WiSE-Ortho-DoRA dual encoder` (trái):** Bộ mã hóa hai nhánh (*dual encoder* = mã hóa ảnh và văn bản độc lập thành vector, rồi so khớp bằng tích vô hướng). Toàn bộ 36,773 ảnh gallery được mã hóa trước 1 lần; khi có câu hỏi, hệ thống tìm kiếm bằng **một phép nhân ma trận duy nhất (single-matmul)** để lọc ra **Top-$K=12$** ứng viên và **margin** (độ tự tin = điểm Top-1 trừ điểm Top-2).
3. **Dải `STAGE 2 — Uncertainty-routed` (giữa):** Bộ định tuyến kiểm tra 3 nhóm tín hiệu bất định; nếu **bất kỳ** tín hiệu nào kích hoạt, hệ thống gửi Top-12 ứng viên sang `Qwen3-VL-Reranker-2B` (*cross-encoder* = mô hình ngôn ngữ–thị giác đọc trực tiếp ảnh và toàn bộ câu chữ cùng lúc) để chấm lại. ~65–70% truy vấn dễ đi đường vòng bỏ qua VLM.
4. **Dải `STAGE 3 — Calibrated assignment` (phải):** Quy đổi điểm cosine (từ truy vấn không route ở Stage 1) và **VLM logits** (điểm thô trước hàm sigmoid từ Qwen3-VL ở Stage 2) về cùng một thang xác suất $[0, 1]$ bằng **Platt scaling**, rồi xuất **song song 2 giao thức**: `Streaming-safe ranking` (xử lý từng câu hỏi độc lập) và `Batch-injective ranking` (ghép cặp tối ưu toàn lô qua `CH-SIA`).
5. **Dải `EVALUATION & ANALYSIS` (dưới cùng):** Không phải một bước trong inference, mà là hạ tầng đánh giá (tập validation 18.6:1 không rò rỉ, báo cáo song song 2 giao thức, biên Pareto mAP–VRAM/FLOPs) và các phát hiện thực nghiệm then chốt đã dẫn đường cho thiết kế.

### Quy ước mũi tên: nét liền vs nét đứt
- **Mũi tên nét liền màu xám đậm (`—▸`) — Luồng suy luận (Inference flow):** Đường đi thực tế của truy vấn và ảnh lúc kiểm thử. Chú ý ở **Stage 1**, mũi tên nét liền xuất phát từ mép phải hộp `Gram-Schmidt orthogonal split`, vòng xuống mép phải rồi đi thẳng vào `Hubness suppression` — **cố tình bỏ qua hộp `Asymmetric loss`** vì hàm loss chỉ tồn tại lúc huấn luyện.
- **Mũi tên nét đứt màu xanh ngọc (`- -▸`) — Luồng huấn luyện (Training-time flow):** Đi từ dải `0. DATA` vòng qua mép ngoài bên trái (nhãn `feeds Stage 1 training (adapters + ortho head)`) nạp dữ liệu vào `Asymmetric loss`, sau đó có mũi tên nét đứt chĩa ngược lên hộp `Gram-Schmidt` biểu diễn luồng gradient (đạo hàm ngược) cập nhật trọng số của DoRA adapters và các projection heads.
- **Mũi tên nét đứt màu xám (`- -▸`, nhãn `No (bypass)`) — Đường tắt cho truy vấn dễ:** Từ đỉnh phải hình thoi `Route?` chạy thẳng sang hộp `Per-source Platt scaling` ở Stage 3. Khoảng 65–70% truy vấn rõ ràng đi theo đường này để giữ nguyên điểm cosine từ Stage 1 mà không tốn một FLOP nào cho `Qwen3-VL-Reranker-2B`.

---

## 2. Bài toán & vì sao khó?

**Đề bài (AI City Challenge 2026 Track 4 — PAB2026):** Cho một câu mô tả bằng văn bản $T_q$ (trong tập **1,978 truy vấn**) mô tả cả ngoại hình lẫn hành vi (bình thường *normal* hoặc bất thường *anomaly*) của một người đi bộ, hệ thống phải xếp hạng **36,773 ảnh CCTV thật** (gọi là *gallery*) sao cho bức ảnh đúng người và đúng hành vi đứng ở hạng cao nhất. Thước đo chính là **mAP** (*mean Average Precision* — khi mỗi query có 1 ảnh đúng thì $\text{AP} = 1/\text{rank}$, tức hạng 1 được 1.0, hạng 2 được 0.5) và **Recall@$k$** (`R@1`, `R@5`, `R@10` = tỷ lệ truy vấn có ảnh đúng lọt vào Top-$k$). Điểm đặc biệt khó: dữ liệu huấn luyện duy nhất là **~1.01 triệu ảnh tổng hợp** sinh bởi mô hình diffusion (PAB — *Pedestrian Anomaly Benchmark*, Yang et al., ICCV 2025, `arXiv:2411.17776`), **không có ảnh CCTV thật nào trong tập train**.

### Ví dụ đồ chơi (Toy example) để nhìn rõ gốc rễ bài toán
Giả sử trong gallery CCTV có hai ảnh chụp **cùng một người đàn ông mặc áo khoác đỏ, quần đen, đeo balo xám, đứng ở hành lang ga tàu**:
- **Ảnh A (normal):** *"A man in a red jacket and black pants with a grey backpack is calmly walking along the station platform."* (đang đi bộ bình thường)
- **Ảnh B (anomaly):** *"A man in a red jacket and black pants with a grey backpack suddenly loses balance and is falling onto the station platform floor."* (đang trượt ngã xuống sàn)

Hai bức ảnh này giống nhau tới ~90% số pixel (màu áo đỏ, quần đen, balo xám, ánh sáng, gạch sàn, góc camera); điểm khác biệt duy nhất nằm ở **tư thế cơ thể** (*đứng đi* vs *ngã*). Khi đưa qua dual encoder chuẩn (`SigLIP2`, nơi mỗi ảnh chỉ nén thành 1 vector duy nhất):
1. **Ngoại hình lấn át hành động (Appearance-over-Action):** Vector của Ảnh A và Ảnh B nằm rất sát nhau (thực đo trung vị cosine giữa cặp ảnh ngoại hình tương tự lên tới **0.864** trong [`runs/mine_cf_hf/mined/siglip2-so400m-384/report.json`](../../runs/mine_cf_hf/mined/siglip2-so400m-384/report.json)). Khi câu hỏi tìm người đang *ngã* (Ảnh B), mô hình rất dễ xếp Ảnh A lên Top-1 chỉ vì tín hiệu "áo đỏ + balo xám + ga tàu" quá mạnh.
2. **Xung đột đạo hàm (Gradient conflict) nếu fine-tune theo cách thường:** Nếu dùng hàm InfoNCE thông thường (*kéo cặp đúng `(caption B, Ảnh B)` lại gần và đẩy mọi ảnh khác — kể cả Ảnh A — ra xa*), đạo hàm buộc toàn bộ vector đẩy Ảnh A ra khỏi caption B. Nhưng Ảnh A cũng mặc áo đỏ, đeo balo xám ở ga tàu — đẩy Ảnh A ra xa sẽ vô tình **phá hỏng đặc trưng ngoại hình** vốn rất cần để phân biệt người áo đỏ với 36,771 người áo xanh/trắng/đen khác trong gallery!

### 4 rào cản kỹ thuật cụ thể (kèm nguồn kiểm chứng)
1. **Khoảng cách Sim2Real (*Simulation-to-Real domain shift* — học ảnh ảo, thi ảnh thật):**
   - Ảnh train là ảnh AI diffusion sạch, ánh sáng đều; ảnh test là camera giám sát thật (mờ, nén JPEG mạnh, góc cao, thiếu sáng).
   - Đồng thời tỷ lệ nhiễu (*distractor ratio* = số ảnh gallery chia số truy vấn) lên tới **18.6 : 1** (36,773 : 1,978). Hệ quả đo trực tiếp trên PAB2026 trong [`runs/exp2_siglip2_audit/exp2b_real_test_report.json`](../../runs/exp2_siglip2_audit/exp2b_real_test_report.json): khoảng cách điểm giữa ứng viên hạng 1 và hạng 2 (**margin** = $s_{(1)} - s_{(2)}$) trên tập test thật **sụp giảm 4.6×** so với tập synthetic (trung vị `p50 = 0.00653` trên real test so với `0.03003` trên synthetic 3k). Vì margin thật nhỏ hơn gần 5 lần, mọi ngưỡng lọc margin cố định (ví dụ "route nếu margin < 0.03") học từ tập synthetic đều hỏng hoàn toàn khi sang test thật.
2. **Giới hạn 64 token của SigLIP2 & hai bẫy tiền xử lý âm thầm:**
   - Bộ mã hóa văn bản của `SigLIP2-SO400M-384` chỉ đọc tối đa **64 token** (~45–50 từ tiếng Anh), mọi từ phía sau bị cắt bỏ hoàn toàn. Kiểm toán tập test thật PAB2026 ([`exp2b_real_test_report.json`](../../runs/exp2_siglip2_audit/exp2b_real_test_report.json)) cho thấy **31.95%** (`632/1,978`) truy vấn vượt quá 64 token (dài tới 127 token) — mà trong câu mô tả người, phần hành động bất thường hay nằm ở nửa sau nên bị cắt mất đúng trọng tâm.
   - Hai bẫy kỹ thuật của chính `SigLIP2` mà nhóm phát hiện qua audit (ghi nhận trong `WORKLOG.md`): (i) phải đặt `padding="max_length"` (không dùng `padding=True` động theo batch) vì bộ pooling của SigLIP2 trong `transformers` trích vị trí token cuối `[:, -1]`; và (ii) Gemma tokenizer của SigLIP2 **không tự chuyển chữ thường** (case-sensitive), nên quên `.lower()` làm giảm điểm đáng kể trên dữ liệu thật.
3. **Hiện tượng Hubness & va chạm Top-1 (Collisions):**
   - **Nguồn gốc thông tin (lý thuyết + đo thực tế):**
     - *Chiều vector $D = 1152$* là kích thước embedding đầu ra của `google/siglip2-so400m-patch14-384` — kiểm chứng tại [`runs/mine_cf_hf/mined/siglip2-so400m-384/report.json`](../../runs/mine_cf_hf/mined/siglip2-so400m-384/report.json) (`"embedding_dim": 1152`), [`src/models/wise_ortho_dora.py`](../../src/models/wise_ortho_dora.py) (`dim: int = 1152`), và dung lượng index FP16 `real_gallery_siglip2_embs.npy` ($36{,}773 \times 1{,}152 \times 2\text{ bytes} = 84.72\text{ MB}$).
     - *Hiện tượng hubness* (*"một số điểm trung tâm trong không gian nhiều chiều trở thành láng giềng gần nhất của rất nhiều truy vấn khác nhau"*) là hiện tượng kinh điển của hình học không gian chiều cao (*curse of dimensionality*), được chứng minh toán học bởi Radovanović et al. (JMLR 2010, *"Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data"*) và là động lực trực tiếp của các thuật toán khử hubness trong cross-modal retrieval như **CSLS** (Conneau et al., ICLR 2018) và **QB-Norm** (Bogolin et al., CVPR 2022).
     - *Bằng chứng đo trực tiếp trên PAB2026 của nhóm:* Trong [`runs/exp2_siglip2_audit/exp2b_real_test_report.json`](../../runs/exp2_siglip2_audit/exp2b_real_test_report.json), khi dùng `SigLIP2` đóng băng tìm cho 1,978 truy vấn trong 36,773 ảnh thật, chỉ có **1,640 ảnh Top-1 duy nhất** — tức **30.18%** (`597/1,978`) truy vấn bị đụng Top-1 trực tiếp vào cùng một ảnh "hub", và **48.08%** (`951/1,978`) truy vấn có ảnh Top-1 lọt vào Top-2 của truy vấn khác!
4. **Ràng buộc phần cứng ≤ 24 GB VRAM:**
   - Các đội top đầu bảng xếp hạng dùng tổ hợp VLM 29 tỷ tham số trên GPU A100-80GB / L40-48GB và chạy cross-encoder 8B trên toàn bộ mọi truy vấn (~98,900 lượt forward). Nhóm đặt mục tiêu toàn bộ quá trình huấn luyện và suy luận phải chạy gọn trong **≤ 24 GB VRAM** (1 GPU Colab L4 24 GB + Mac mini M4 16 GB RAM).

---

## 3. Giải phẫu từng khối theo đúng thứ tự pipeline

> **Trạng thái trung thực trước khi đọc (cập nhật 2026-12-15):** Toàn bộ mã nguồn cho Data, Stage 1, Stage 2, Stage 3 và Evaluation harness đã được viết và kiểm thử đơn vị (`41/41` unit tests pass). Lọc dữ liệu, đóng gói core-set, đào/ghép counterfactual twins, baseline `B0` và các pilot `Exp 1–3` đã chạy xong. **`M1` và `M2` đã train xong** (checkpoint công khai tại HF [`tungnguyenlam/cvaicity-models`](https://huggingface.co/tungnguyenlam/cvaicity-models)), **`M3`** (`M2` + `Qwen3-VL-Reranker-2B`) đạt **91.02 mAP** trên PAB2026 eval server. **`M4` (`CH-SIA`) chưa chạy**, và các ablation từng thành phần của nhóm chưa chạy. Số liệu chi tiết ở Mục 5.

---

### Dải `0. DATA` — Chuẩn bị dữ liệu huấn luyện

#### 3.1. `Synthetic PAB train (1.01M imgs)`
- **(a) Vấn đề giải quyết:** Cung cấp nguồn dữ liệu duy nhất có đủ nhãn `(ảnh, caption, hành động normal/anomaly, bối cảnh scene)` để huấn luyện mô hình phân biệt hành vi người đi bộ.
- **(b) Cơ chế:** Tập dữ liệu PAB2026 gồm 75 shard (`imgs_0`..`imgs_74`), tổng cộng **1,013,606 dòng** metadata thô (~96 GB ảnh nén). Mỗi ảnh được tạo từ một **prompt slot** `(subdir, idx)` (trong đó `subdir` thuộc `goal` = hành động bình thường, `wentwrong` / `full` = hành động bất thường; `idx` là số thứ tự kịch bản gốc) và được mô hình diffusion sinh lặp lại hàng chục lần qua các shard khác nhau.
- **(c) Reused hay Ours:** **Dữ liệu gốc cuộc thi (I/O)** — không phải đóng góp.
- **(d) Code:** Đọc, tách `slot_key` và chuẩn hóa chuỗi `action_norm`, `scene_norm` trong [`src/data/coreset.py`](../../src/data/coreset.py).
- **(e) Trạng thái:** **Đã kiểm toán và đồng bộ xong** (75 shard đã mirror lên HF repo `tungnguyenlam/CVaicity`).

#### 3.2. `Action×Scene stratified core-set (200k)`
- **(a) Vấn đề giải quyết:** Tập 1.01M ảnh có 3 vấn đề nghiêm trọng: (1) nặng ~96 GB nên tải/đọc trực tiếp trên Google Colab rất chậm và nghẽn I/O; (2) lặp nhiều lần cùng một prompt slot (~55×), gây dư thừa; và (3) **mất cân bằng lớp cực đoan** — riêng nhãn `falling` (ngã) chiếm ~24.72% toàn bộ dataset (~39.34% nhóm anomaly), còn hàng nghìn tổ hợp `(hành động, bối cảnh)` hiếm chỉ có vài ảnh. Nếu lấy mẫu ngẫu nhiên (uniform sampling), mô hình sẽ bị ngập trong ảnh `falling` và mất các hành động hiếm.
- **(b) Cơ chế từng bước:**
  1. **Tách train/val không rò rỉ theo prompt slot:** Giữ riêng 5 shard `70..74` cho tập validation, rồi **loại bỏ hoàn toàn mọi dòng trong 70 shard train (`0..69`) có chung `(subdir, idx)`** với tập validation (`369,786` dòng bị gỡ khỏi tập train thô để đạt chính xác **`0` slot trùng lặp**; còn `576,164` dòng train sạch).
  2. **Lấy mẫu phân tầng vòng tròn (*greedy round-robin stratification*):** Gom 576k dòng train vào từng giỏ **stratum** = cặp `(action_norm, scene_norm)`. Thuật toán đi vòng qua từng giỏ, mỗi vòng bốc 1 ảnh cho tới khi chạm ngân sách **200,000 ảnh**, đồng thời áp đặt mức trần cho nhãn `falling` (`falling_cap_ratio = 0.1`, kết quả thực tế `falling` chỉ còn **4.0%** = 8,000 ảnh). Nhờ cách đi vòng tròn, mọi giỏ hiếm đều được lấy trước nên giữ nguyên **100.0%** toàn bộ 13,899 hành động, 2,190 bối cảnh và 46,295 tổ hợp `(action, scene)`.
  3. **Đóng gói thân thiện với NVMe:** Đóng gói 200k ảnh thành 70 shard `.tar` và một file zip không nén `train_coreset_200k.zip` nặng **19.45 GB** (thay vì 96 GB), cho phép Colab tải một lần vào ổ NVMe cục bộ để train tốc độ cao.
- **(c) Reused hay Ours:** **Our engineering/analysis (xanh ngọc nhạt)** — kỹ thuật lọc dữ liệu có kiểm soát giúp giảm 80% dung lượng mà giữ trọn độ phủ hành động.
- **(d) Code:** [`src/data/coreset.py`](../../src/data/coreset.py), [`src/data/pack_tar.py`](../../src/data/pack_tar.py), [`scripts/pack_coreset_zip.py`](../../scripts/pack_coreset_zip.py).
- **(e) Trạng thái:** **Đã implement và đã chạy xong** (báo cáo tại [`data/curated/curation_report.json`](../../data/curated/curation_report.json); file zip 19.45 GB đã đẩy lên HF Hub).

#### 3.3. `Counterfactual twins: embedding-mined (98.9% coverage) + given PAB2025 pairs (25%)`
- **(a) Vấn đề giải quyết:** Để dạy nhánh hành động $\tilde{z}_{\text{act}}$ phân biệt hai ảnh *cùng người / cùng cảnh nhưng khác hành động* (như ví dụ áo đỏ *đi bộ* vs *ngã* ở Mục 2), ta cần ghép cho mỗi ảnh neo (*anchor*) ít nhất một **counterfactual twin** (ảnh song sinh đối chứng). Tuy nhiên: (1) metadata PAB2026 không có cột cặp sẵn `hard_i_id`; (2) ngay cả khi ghép lại từ metadata tập train PAB2025 (cùng 1,013,605 ảnh gốc), chỉ **25.0%** (`50,093/200,000`) ảnh neo trong core-set có sẵn bạn cặp nằm trong core-set 200k (phần lớn bạn cặp còn lại không nằm trong 200k hoặc rơi vào các prompt slot đã giữ riêng cho tập val).
- **(b) Cơ chế từng bước (Option B — Ưu tiên Given + Bổ sung Mined):**
  1. **Đào bằng embedding (`scripts/mine_counterfactuals.py`):** Dùng `SigLIP2-SO400M-384` đóng băng (text đã `.lower()`, `padding="max_length"`) mã hóa toàn bộ 200,000 ảnh và caption một lần trên Colab L4 (mất 1,985 giây). Với mỗi ảnh neo $a$, quét Top-64 ảnh gần nhất theo cosine ảnh $\cos(v_a, v_c)$ và chỉ nhận ứng viên $c$ khi qua đủ **4 bộ lọc**:
     - *Tương đồng ngoại hình cao:* $\cos(v_a, v_c) \ge 0.75$ (đảm bảo cùng phong cách người/bối cảnh).
     - *Khác nhãn hành động:* $\text{action\_norm}(c) \neq \text{action\_norm}(a)$.
     - *False-negative guard 1 (chống nhãn nhiễu bằng caption):* $\cos(t_a, v_c) < \cos(t_a, v_a)$ — yêu cầu caption gốc $t_a$ vẫn khớp ảnh gốc $a$ hơn ảnh $c$. *(Tại sao cần guard này cho mined twin? Vì trong tập synthetic có nhiều tên hành động viết khác nhau nhưng thực chất cùng một hành động, ví dụ `"falling down"` vs `"tripping and falling"`; nếu caption $t_a$ còn khớp ảnh $c$ cao hơn ảnh $a$, rất có thể $c$ thực chất là **false-negative** = mẫu đúng bị gán nhầm làm mẫu sai! Guard này đã chặn 465,076 ứng viên nhiễu.)*
     - *False-negative guard 2 (chống caption trùng lặp):* $\cos(t_a, t_c) < 0.95$ — loại cặp có hai câu mô tả gần như giống hệt nhau (chặn 123 ứng viên).
     - Cuối cùng xếp ưu tiên các ứng viên **cùng bối cảnh `scene_norm`** lên trước, sau đó giảm dần theo $\cos(v_a, v_c)$, lưu tối đa 3 twins/anchor.
  2. **Ghép ưu tiên cặp có sẵn từ tập train PAB2025 (`scripts/merge_counterfactuals.py`):** Chỉ đọc tập **train** PAB2025 (tuyệt đối không chạm tập test). Với những ảnh neo mà bạn cặp `hard_i_id` cũng nằm trong core-set 200k và khác `action_norm` (50,093 ảnh = **25.0%**; loại 364 cặp trùng `action_norm`), đặt cặp given này vào vị trí đầu tiên của danh sách `cf_image_ids` và đánh dấu `cf_is_given = True`.
     - **Điểm tinh tế:** Cặp given **cố ý bỏ qua False-negative guard 1**. Lý do: vì đây là cặp song sinh do bộ dữ liệu sinh ra có chủ đích (`goal` bình thường $\leftrightarrow$ `full/wentwrong` bất thường), nếu `SigLIP2` đóng băng cho $\cos(t_a, v_{\text{twin}}) \ge \cos(t_a, v_a)$ thì đó **không phải lỗi nhãn mà là ca khó cực kỳ quý giá** cần dạy mô hình sửa! Nhóm đo được tỷ lệ nhầm lẫn này của SigLIP2 đóng băng (`frozen_confusion_on_given`) là **2.0%**.
     - Khi huấn luyện (`train.py`), dataset ưu tiên chọn given twin với xác suất `--cf-given-prob` (mặc định `1.0`), nếu anchor không có given twin thì lấy đều trên các mined twins.
  3. **Tái sử dụng vector cache cho $\mathcal{L}_{\text{KL}}$:** Hai file `img_embs_fp16.npy` và `txt_embs_fp16.npy` sinh ra ở bước đào twins được giữ lại làm **teacher cố định** cho số hạng KL lúc train Stage 1 — nhờ đó khi train không phải nạp thêm bản sao SigLIP2 thứ hai vào VRAM (tiết kiệm ~40% bộ nhớ GPU).
- **(c) Reused hay Ours:** **Our contribution (xanh ngọc đậm)** — quy trình tự đào counterfactual twins trong không gian embedding có 2 lớp chống false-negative, kết hợp hợp nhất ưu tiên cặp given từ tập train PAB2025 (nâng tổng độ phủ lên **99.16%**).
- **(d) Code:** [`scripts/mine_counterfactuals.py`](../../scripts/mine_counterfactuals.py) và [`scripts/merge_counterfactuals.py`](../../scripts/merge_counterfactuals.py).
- **(e) Trạng thái:** **Đã implement và đã chạy xong trên Colab L4**; số liệu lưu tại [`runs/mine_cf_hf/mined/siglip2-so400m-384/report.json`](../../runs/mine_cf_hf/mined/siglip2-so400m-384/report.json) và [`runs/mine_cf/merge_report.json`](../../runs/mine_cf/merge_report.json). *(Lưu ý thể lệ: vẫn cần xác nhận quy định Track 4 về việc dùng metadata tập train PAB2025; nếu không được phép, chỉ cần dùng riêng nhánh mined vốn đã đạt độ phủ 98.86%.)*

---

### Dải `STAGE 1` — `WiSE-Ortho-DoRA` dual encoder (Single-matmul search)

#### 3.4. `SigLIP2-SO400M (frozen prior v0)`
- **(a) Vấn đề giải quyết:** Cần một bộ mã hóa hai nhánh (*dual encoder*) vừa mạnh sẵn trên ảnh đời thật (vì đã pre-train trên hàng tỷ cặp ảnh–chữ thực tế) vừa đủ nhỏ để chạy trong ≤ 24 GB VRAM và tìm kiếm siêu nhanh trên 36,773 ảnh.
- **(b) Cơ chế:** Đóng băng toàn bộ trọng số gốc của `google/siglip2-so400m-patch14-384` (ảnh đầu vào $384\times 384$, patch $14\times 14$, vector đầu ra chiều $D = 1152$, tổng ~0.88B tham số, suy luận <4 GB VRAM). Vector chuẩn hóa L2 từ nhánh đóng băng này gọi là **frozen prior** $v_0 \in \mathbb{R}^{1152}$ (cho ảnh) và $t_0 \in \mathbb{R}^{1152}$ (cho văn bản). Index 36,773 ảnh lưu ở FP16 chỉ nặng **84.72 MB**, tìm kiếm toàn gallery tốn `<1 ms/query`.
- **(c) Reused hay Ours:** **Reused existing method (xám)** — mô hình nền của Google.
- **(d) Code:** [`src/models/siglip2_wrapper.py`](../../src/models/siglip2_wrapper.py).
- **(e) Trạng thái:** **Đã implement và đã chạy baseline `B0`** trên PAB2026 eval server (42.38 mAP) và PAB2025 diagnostic (76.89 / 79.08 mAP).

#### 3.5. `DoRA adapters (r = 16)`
- **(a) Vấn đề giải quyết:** Nếu cập nhật toàn bộ 0.88B tham số (*full fine-tuning*) trên ảnh diffusion, mô hình vừa vượt 24 GB VRAM (vì optimizer AdamW giữ trạng thái gấp 3–4× kích thước tham số trainable) vừa dễ học vẹt phong cách ảnh ảo và quên ảnh CCTV thật (*catastrophic forgetting*).
- **(b) Cơ chế:** Dùng **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, Liu et al., ICML 2024 — một kỹ thuật *PEFT = Parameter-Efficient Fine-Tuning*). Khác với LoRA chuẩn chỉ cộng thêm ma trận hạng thấp $\Delta W = B A$ vào trọng số gốc $W_0$, DoRA phân rã trọng số thành **độ lớn vô hướng $m$** (*magnitude*) và **hướng đơn vị** (*direction*), rồi chỉ áp cập nhật hạng thấp lên phần hướng:
  $$W' = m \cdot \frac{W_0 + B A}{\|W_0 + B A\|_c}$$
  (trong đó $\|\cdot\|_c$ là chuẩn theo từng cột). Cách tách độ lớn–hướng này giúp đường học sát với full fine-tuning hơn LoRA thuần trong khi chỉ huấn luyện **~1.5% tham số**. Trong code, DoRA ($r = 16$, `lora_alpha = 32`, `dropout = 0.05`) chỉ gắn lên **6 tầng transformer trên cùng** (`n_dora_layers = 6`) của cả nhánh vision và text — giữ nguyên các tầng đáy xử lý biên/màu sắc cơ bản.
- **(c) Reused hay Ours:** **Reused existing method (xám)** — cài đặt chuẩn qua thư viện `peft` (`use_dora=True`).
- **(d) Code:** [`src/models/wise_ortho_dora.py`](../../src/models/wise_ortho_dora.py) (`WiSEOrthoDoRA.__init__`).
- **(e) Trạng thái:** **Đã train xong `M1`** (vanilla DoRA; A100, 2 epoch = 3,124 bước, 1 h 30 m, 11.7 GB VRAM peak) và `M2`. `M1` + `B1` (mAP): **92.37** val_syn_18x / **55.31** ucc / **76.69** PAB2026 server, so với `B1` đóng băng 72.65 / 26.07. Checkpoint: [`tungnguyenlam/cvaicity-models`](https://huggingface.co/tungnguyenlam/cvaicity-models) (thư mục `m1/`).

#### 3.6. `WiSE-FT residual gate β`
- **(a) Vấn đề giải quyết:** Ngay cả khi chỉ train 1.5% tham số bằng DoRA, học hoàn toàn trên ảnh tổng hợp vẫn có nguy cơ kéo biểu diễn lệch khỏi miền CCTV thật (*Sim2Real drift*).
- **(b) Cơ chế:** Kế thừa tinh thần của **WiSE-FT** (*Robust Fine-Tuning of Zero-Shot Models*, Wortsman et al., CVPR 2022): giữ lại biểu diễn zero-shot gốc $v_0$ (ảnh) / $t_0$ (text) của mô hình đóng băng và pha trộn với phần đã thích nghi bằng tham số điều tiết $\beta \in [0, 1]$ (đặt ở công thức ghép vector $e$ trong Mục 3.7).
  - $\beta = 0$: dùng 100% `SigLIP2` đóng băng (chính là `B0`).
  - $\beta = 1$: dùng 100% hai nhánh thích nghi $(z_{\text{app}}, \tilde{z}_{\text{act}})$.
  - **Lợi ích kỹ thuật cực lớn:** Sau khi train xong một lần, ta có thể **quét (sweep) $\beta \in \{0.2, 0.35, 0.5, 0.65, 0.8\}$ trên tập validation mà không phải train lại một bước nào!**
- **(c) Reused hay Ours:** **Reused existing method (xám)** — ý tưởng neo về mô hình zero-shot lấy từ WiSE-FT.
- **(d) Code:** [`src/models/wise_ortho_dora.py`](../../src/models/wise_ortho_dora.py) (`compose_wise_embedding`).
- **(e) Trạng thái:** **Đã sweep $\beta$ trên `M2`** (mAP val_syn_18x / ucc): $\beta = 0$ 72.58 / 26.12 (= frozen), 0.5 91.77 / 49.64, 0.8 94.46 / 56.74, 0.9 94.68 / 57.63, **1.0 94.99 / 57.83**, tức tăng đơn điệu theo $\beta$. **Phát hiện:** neo về frozen prior $v_0$ **không giúp** ($v_0$ yếu hơn head đã train 20–30 mAP nên mọi trọng số $1-\beta$ chỉ làm loãng), vì vậy `M2` suy luận với $\beta = 1.0$. Giả thuyết “chống quên Sim2Real” **không được xác nhận** trên dữ liệu thật.

#### 3.7. `Gram-Schmidt orthogonal split: z_app ⊥ z̃_act, query gate α(T)`
- **(a) Vấn đề giải quyết:** Nếu để ngoại hình và hành động nằm chung trong một vector, ngoại hình (chiếm ~80–90% pixel) sẽ luôn át tín hiệu hành động. Các công trình trước như **LightAIR** (`arXiv:2608.09152`) đã dùng phép chiếu trực giao nhưng chỉ làm trên **cross-encoder ~233M** — kiểu kiến trúc đó phải ghép cặp từng ảnh với từng câu nên **không thể tìm kiếm nhanh trên 36,773 ảnh**. Nhóm cần tách ngoại hình–hành động ngay bên trong một **dual encoder** mà vẫn giữ được tốc độ tìm kiếm một phép nhân ma trận.
- **(b) Cơ chế & công thức từng bước:**
  1. **Hai đầu chiếu residual khởi tạo bằng 0 (`ResidualSubspaceHead`):** Từ vector đầu ra $h \in \mathbb{R}^{1152}$ của backbone gắn DoRA, hai đầu MLP nhẹ (`LayerNorm → Linear(1152→512) → GELU → Linear(512→1152)`) cộng residual rồi chuẩn hóa L2: $z = \operatorname{norm}(h + \Delta(h))$. Lớp `fc2` được khởi tạo bằng **0** (`nn.init.zeros_`) để ở bước train đầu tiên, $z_{\text{app}}$ và $z_{\text{act}}$ trùng đúng với biểu diễn tốt sẵn có của SigLIP2 thay vì phá hỏng không gian vector bằng nhiễu ngẫu nhiên.
  2. **Trực giao hóa Gram-Schmidt ngay trong forward pass:** Để loại bỏ thành phần ngoại hình còn dính trong nhánh hành động thô $z_{\text{act}}$, ta trừ đi hình chiếu của $z_{\text{act}}$ lên phương của $z_{\text{app}}$, rồi chuẩn hóa độ dài L2 về 1:
     $$\tilde{z}_{\text{act}} = \operatorname{norm}\!\left(z_{\text{act}} - \frac{\langle z_{\text{act}}, z_{\text{app}} \rangle}{\|z_{\text{app}}\|_2^2 + \epsilon}\, z_{\text{app}}\right)$$
     - $\langle z_{\text{act}}, z_{\text{app}} \rangle$: tích vô hướng (đo mức độ "dính" thông tin ngoại hình trong $z_{\text{act}}$).
     - $\frac{\langle z_{\text{act}}, z_{\text{app}} \rangle}{\|z_{\text{app}}\|_2^2 + \epsilon}\, z_{\text{app}}$: hình chiếu vuông góc của $z_{\text{act}}$ lên trục $z_{\text{app}}$ ($\epsilon = 10^{-6}$ để không bao giờ chia 0).
     - **Ví dụ hình học 2 chiều cho dễ hình dung:** Giả sử $z_{\text{app}} = (1, 0)$ (trục "áo đỏ + ga tàu") và $z_{\text{act}} = (0.8, 0.6)$ (đang bị dính 0.8 phần ngoại hình và chỉ có 0.6 phần "đang ngã"). Tích vô hướng $\langle z_{\text{act}}, z_{\text{app}} \rangle = 0.8$. Trừ đi hình chiếu: $(0.8, 0.6) - 0.8\cdot(1, 0) = (0, 0.6)$. Chuẩn hóa L2: $\tilde{z}_{\text{act}} = (0, 1)$ — giờ $\langle z_{\text{app}}, \tilde{z}_{\text{act}} \rangle = 0$ (vuông góc tuyệt đối, sạch phần chiếu ngoại hình!).
     - *Chi tiết cài đặt chống lỗi số:* Trong [`gram_schmidt_orthogonalize`](../../src/models/wise_ortho_dora.py), code chạy **2 lượt Gram-Schmidt lặp** ở FP32 để triệt tiêu sai số làm tròn dấu phẩy động, kèm nhánh fallback tất định (chọn trục tọa độ ít thẳng hàng nhất với $z_{\text{app}}$) nếu $z_{\text{act}}$ và $z_{\text{app}}$ vô tình cộng tuyến.
  3. **Cổng trọng số phụ thuộc câu hỏi $\alpha(T)$ (`AlphaGate`):** Một mạng MLP nhỏ (`LayerNorm → Linear(1152→128) → GELU → Linear(128→1) → sigmoid`) đọc vector văn bản $h_T$ và xuất ra một số vô hướng $\alpha(T) \in (0, 1)$. Trực giác: câu mô tả nhiều chi tiết quần áo sẽ có $\alpha(T)$ nhỏ (ưu tiên $z_{\text{app}}$), câu nhấn mạnh hành vi bất thường như *"suddenly collapses / fights"* sẽ học cách nâng $\alpha(T)$ lên (ưu tiên $\tilde{z}_{\text{act}}$).
  4. **Ghép vector đơn cho tìm kiếm single-matmul:**
     $$e = \left[\sqrt{1-\beta}\, v_0,\; \sqrt{\beta(1-\alpha)}\, z_{\text{app}},\; \sqrt{\beta\alpha}\, \tilde{z}_{\text{act}}\right] \in \mathbb{R}^{3D}$$
     - **Tại sao lại có dấu căn $\sqrt{\cdot}$?** Vì mỗi khối $v_0, z_{\text{app}}, \tilde{z}_{\text{act}}$ đều là vector đơn vị (chuẩn L2 $= 1$), nên bình phương chuẩn của $e$ là $(1-\beta) + \beta(1-\alpha) + \beta\alpha = 1$ (tự động là vector đơn vị!). Khi lấy tích vô hướng giữa vector câu hỏi $e_T$ và vector ảnh $e_I$ (lúc train với cùng trọng số $\alpha$), dấu căn bình phương lên thành đúng tổ hợp lồi của 3 điểm cosine:
       $$\langle e_T, e_I \rangle = (1-\beta)\langle t_0, v_0 \rangle + \beta(1-\alpha)\langle z_{\text{app}}^T, z_{\text{app}}^I \rangle + \beta\alpha\langle \tilde{z}_{\text{act}}^T, \tilde{z}_{\text{act}}^I \rangle$$
     - *Chi tiết quan trọng lúc suy luận ngoại tuyến (gallery encoding):* Khi mã hóa trước 36,773 ảnh gallery mà chưa biết câu hỏi $T$, ảnh dùng giá trị đối xứng cố định $\alpha = 0.5$ trong `encode_images`, còn mỗi câu hỏi dùng $\alpha(T)$ riêng. Khi đó tích vô hướng $\langle e_T, e_I \rangle = (1-\beta)\langle t_0, v_0 \rangle + \beta\sqrt{0.5(1-\alpha(T))}\langle z_{\text{app}}^T, z_{\text{app}}^I \rangle + \beta\sqrt{0.5\,\alpha(T)}\langle \tilde{z}_{\text{act}}^T, \tilde{z}_{\text{act}}^I \rangle$ — vẫn tìm toàn gallery bằng **một phép nhân ma trận duy nhất** (`<1 ms/query`) mà không phải encode lại ảnh cho từng câu hỏi!
- **(c) Reused hay Ours:** **Our contribution (xanh ngọc đậm)** — theo hiểu biết của nhóm, đây là lần đầu đưa tách trực giao Gram-Schmidt + query gate $\alpha(T)$ vào một dual encoder kết hợp WiSE-FT cho bài toán TPAS.
- **(d) Code:** [`src/models/wise_ortho_dora.py`](../../src/models/wise_ortho_dora.py) (`gram_schmidt_orthogonalize`, `ResidualSubspaceHead`, `AlphaGate`, `compose_wise_embedding`, `WiSEOrthoDoRA`).
- **(e) Trạng thái:** **Đã train `M2`** (A100, 2 epoch, 2 h 43 m, 20.3 GB VRAM peak; checkpoint [`tungnguyenlam/cvaicity-models`](https://huggingface.co/tungnguyenlam/cvaicity-models), thư mục `m2/`). `M2` ($\beta = 1.0$) vượt `M1` ở cả 3 tầng: **+2.6** mAP val_syn_18x (94.99), **+2.5** ucc (57.83), **+1.4** PAB2026 server (78.08 so với 76.69). **Chưa chạy ablation `M2 w/o Gram-Schmidt`**, nên chưa tách được đóng góp riêng của phép trực giao khỏi các head và loss.

#### 3.8. `Asymmetric loss: L_app (twins masked) + λ1 L_act (margin on twins) + λ2 KL to frozen`
- **(a) Vấn đề giải quyết:** Chỉ tách hai nhánh bằng Gram-Schmidt là chưa đủ: nếu huấn luyện cả hai nhánh bằng cùng một hàm loss, nhánh ngoại hình vẫn bị phạt oan trên các cặp song sinh (xung đột đạo hàm) và cả mô hình vẫn có thể trượt khỏi phân phối ảnh CCTV thật.
- **(b) Cơ chế & giải phẫu từng số hạng:**
  $$\mathcal{L} = \mathcal{L}_{\text{app}}(\text{twins masked}) + \lambda_1\,\mathcal{L}_{\text{act}}(\text{margin on twins}) + \lambda_2\,\mathrm{KL}(p_\theta \,\|\, p_{\text{frozen}})$$
  (Mặc định trong `TrainConfig`: $\lambda_1 = 0.5$, $\lambda_2 = 0.5$, hinge margin $m = 0.25$, temperature $\tau = 0.07$.)

  1. **$\mathcal{L}_{\text{app}}$ — InfoNCE đối xứng hai chiều có che mặt nạ twins (`appearance_infonce_loss`):**
     - Trong mỗi batch gồm $B$ cặp ảnh–chữ neo `(img_i, txt_i)` và $B$ ảnh counterfactual twin đi kèm `(cf_i)`, ta ghép thành ma trận ảnh kích thước $2B \times D$ (`[img_0..img_{B-1}, cf_0..cf_{B-1}]`).
     - Ma trận điểm tương đồng `logits_t2i` có kích thước $B \times 2B$:
       - Ô đường chéo `(i, i)` là **positive** (ảnh đúng của câu $i$).
       - Ô `(i, B + i)` (chính ảnh song sinh của câu $i$) bị **che mặt nạ bằng `-1e9`** trước khi tính softmax! Nhờ vậy nhánh ngoại hình $z_{\text{app}}$ **không bị phạt** khi thấy ảnh người áo đỏ đang ngã giống ảnh người áo đỏ đang đi bộ.
       - Các ô `(i, B + j)` với $j \neq i$ (ảnh song sinh của *người khác* trong batch) vẫn làm negative bình thường, giúp nhánh ngoại hình học phân biệt các danh tính khác nhau càng chặt hơn.
       - *(Bug đã phát hiện & vá trong audit:* Với ~0.84% ảnh neo không có twin nên mang ảnh placeholder toàn số 0, toàn bộ cột `B + k` của các placeholder đó cũng bị che `-1e9` cho mọi câu hỏi để không làm hỏng softmax InfoNCE.)*
     - Lấy trung bình hai chiều `0.5 * (loss_t2i + loss_i2t)` (text-to-image và image-to-text).

  2. **$\lambda_1\,\mathcal{L}_{\text{act}}$ — Tách hành động mạnh trên nhánh trực giao $\tilde{z}_{\text{act}}$ (`action_counterfactual_loss`):**
     - Chỉ tính trên các ảnh neo có twin hợp lệ (`cf_valid_mask`). Với mỗi mẫu $i$, tính điểm cosine giữa text và ảnh đúng $s_i^+ = \cos(t_{\text{act}, i}, v_{\text{act}, i})$ và điểm với ảnh song sinh khác hành động $s_i^{\text{cf}} = \cos(t_{\text{act}, i}, v_{\text{act}, i}^{\text{cf}})$, rồi cộng 2 thành phần:
       - **Contrastive cross-entropy:** ghép cột $s_i^{\text{cf}}$ vào cuối hàng điểm in-batch chia cho nhiệt độ $\tau = 0.07$ rồi tính cross-entropy ép $s_i^+$ thắng cả in-batch lẫn twin.
       - **Hinge margin loss** (*hàm phạt bản lề*):
         $$\mathcal{L}_{\text{hinge}, i} = \max\!\big(0,\; m - (s_i^+ - s_i^{\text{cf}})\big)$$
         Nếu ảnh đúng hành động chưa hơn ảnh song sinh ít nhất một khoảng $m = 0.25$ trong không gian $\tilde{z}_{\text{act}}$, mô hình nhận phạt tuyến tính cho tới khi tách đủ rộng.

  3. **$\lambda_2\,\mathrm{KL}(p_\theta \,\|\, p_{\text{frozen}})$ — Chưng cất giữ prior ảnh thật (`kl_distillation_loss`):**
     - Tính phân phối softmax (nhiệt độ $\tau = 0.07$) trên ma trận tương đồng batch $B \times B$ của mô hình đang train ($p_\theta$) và của `SigLIP2` đóng băng ($p_{\text{frozen}}$, đọc trực tiếp từ cache `img_embs_fp16.npy` / `txt_embs_fp16.npy` nên **0 VRAM phụ thêm**).
     - Tính phân kỳ KL (*Kullback–Leibler divergence* = đo mức độ sai lệch phân phối) đối xứng theo cả hàng (t2i) và cột (i2t): `0.5 * (kl_row + kl_col)`. Số hạng này đóng vai trò "dây neo" ngăn mô hình biến dạng quá đà sang đặc trưng ảnh AI diffusion.

- **(c) Reused hay Ours:** **Our contribution (xanh ngọc đậm)** — thiết kế bất đối xứng: che twin ở $\mathcal{L}_{\text{app}}$ để triệt xung đột đạo hàm, ép margin trên twin ở $\mathcal{L}_{\text{act}}$, và dùng cache embeddings cho $\mathcal{L}_{\text{KL}}$.
- **(d) Code:** [`src/models/losses.py`](../../src/models/losses.py) (`WiSEOrthoLoss`) và vòng lặp train tại [`src/models/train.py`](../../src/models/train.py) (cùng `CCTVAugmentation` chỉ dùng mờ/nén JPEG chất lượng 40–85 nhẹ, tránh các augmentation gây hại Sim2Real như paraphrase hay watermark).
- **(e) Trạng thái:** **Đã train `M2` với loss này** ($\lambda_1 = \lambda_2 = 0.5$; cuối huấn luyện `loss_app` 0.037 / `loss_act` 0.074 / `loss_kl` 0.090). **Chưa chạy ablation** w/o `L_act` / w/o masking / w/o `KL`.

#### 3.9. `Hubness suppression: QB-Norm / Dual-Softmax`
- **(a) Vấn đề giải quyết:** Như đã đo ở Mục 2, trên PAB2026 thật có **30.18%** truy vấn bị đụng Top-1 trực tiếp vào các ảnh "hub" (ảnh trung tâm hút nhiều truy vấn). Nếu không khử hubness ở cuối Stage 1, Top-12 ứng viên gửi sang Stage 2 sẽ bị ô nhiễm bởi các ảnh hub và tỷ lệ va chạm tiếp tục dồn gánh nặng lên Stage 3.
- **(b) Cơ chế & công thức (tách bạch Streaming vs Batch):**
  - **Chế độ Streaming-safe — QB-Norm (`apply_qb_norm_streaming`):** Dùng một **querybank tham chiếu cố định** (tập truy vấn độc lập với tập test, ví dụ tập câu từ train/val) tính sẵn ma trận tương đồng $S^{\text{qb}}$ với gallery. Khi có 1 truy vấn test $q$ mới đến, với mỗi ảnh $j$:
    - Chế độ **CSLS** (*Cross-Domain Similarity Local Scaling*, Conneau et al., ICLR 2018): trừ đi mức độ "hấp dẫn trung bình" của ảnh $j$ trên Top-$k$ (mặc định $k=10$) truy vấn gần nó nhất trong querybank:
      $$s'_{q,j} = s_{q,j} - \alpha \cdot \frac{1}{k}\sum_{r \in \text{Top-}k(j)} S^{\text{qb}}_{r,j}$$
      *(Ví dụ nhanh: Ảnh hub X khớp câu hỏi $q$ được `0.26`, nhưng trên querybank nó có điểm trung bình Top-10 tới `0.24` → sau CSLS với $\alpha=0.5$ chỉ còn `0.26 - 0.12 = 0.14`. Ảnh đúng Y khớp $q$ được `0.24`, nhưng trên querybank chỉ đạt `0.14` → sau CSLS còn `0.24 - 0.07 = 0.17` → Ảnh đúng Y vượt lên thắng ảnh hub X!)*
    - Chế độ **DIS** (*Dynamic Inverted Softmax*): thay trung bình Top-$k$ bằng LogSumExp mịn $T \log \sum_r \exp(S^{\text{qb}}_{r,j}/T)$.
    - Vì querybank cố định, điểm của 1 truy vấn hoàn toàn **không phụ thuộc các truy vấn test khác** (đạt chuẩn streaming-safe).
  - **Chế độ Batch — Dual-Softmax (`apply_dual_softmax`):** Dùng toàn bộ ma trận $S$ của 1,978 truy vấn test, tính xác suất chuẩn hóa theo **cột** (mỗi ảnh $j$ chia tổng trọng số cho tất cả truy vấn cạnh tranh nó) rồi nhân ngược lại vào điểm gốc:
    $$s'_{q,j} = s_{q,j} \cdot \frac{\exp(s_{q,j} / T_{\text{dsl}})}{\sum_{q'=1}^{N_q} \exp(s_{q',j} / T_{\text{dsl}})}$$
    Ảnh hub được nhiều truy vấn chấm cao sẽ có mẫu số lớn, tự động bị hạ điểm.
- **(c) Reused hay Ours:** **Reused existing method (xám)** — các thuật toán khử hubness chuẩn (QB-Norm / CSLS / Dual-Softmax).
- **(d) Code:** [`src/retrieval/hubness.py`](../../src/retrieval/hubness.py).
- **(e) Trạng thái:** **Đã implement và chạy pilot `Exp 2D`** ([`runs/exp2_siglip2_audit/exp2d_hubness_and_chsia.json`](../../runs/exp2_siglip2_audit/exp2d_hubness_and_chsia.json): giảm va chạm trên PAB2026 thật từ `34.83%` xuống `23.46%` với streaming QB-CSLS và `9.45%` với batch DSL); **chưa chốt siêu tham số $\alpha, T_{\text{dsl}}$ trên `M2`**.

#### 3.10. `Top-K=12 candidates + margins` *(kèm xử lý Long-Query)*
- **(a) Vấn đề giải quyết:** Hai nhiệm vụ cùng lúc: (1) cứu **31.95%** (`632/1,978`) câu truy vấn dài hơn 64 token bị SigLIP2 cắt cụt mà không cần train lại positional embedding; và (2) thu hẹp không gian tìm kiếm từ 36,773 ảnh xuống chỉ **12 ứng viên** để Stage 2 chạy nhanh trong ≤ 24 GB VRAM.
- **(b) Cơ chế:**
  - **Long-Query Fusion (`src/retrieval/long_query.py`, không cần train lại):**
    - Vì sao cách chia đôi ngây thơ `50/50` (`[0:64]` + `[64:128]`) bị hỏng? Vì đoạn đuôi `[64:128]` thường chỉ còn vài từ cụt lủn thiếu ngữ cảnh (như *"near the bench"*), trộn 50% làm loãng ý chính ở đầu câu (thực đo `Exp 2C` làm tụt −5.19 pp R@1 trên câu dài).
    - Giải pháp của nhóm: **`sentence_window_score_mean_max`** (gom các câu trọn vẹn thành từng cửa sổ $\le 64$ token, tính điểm từng cửa sổ rồi gộp $0.7\cdot\text{mean} + 0.3\cdot\text{max}$) hoặc **`sliding_head_tail`** (ghép 1 vector duy nhất $0.75\,e_{\text{head}} + 0.25\,e_{\text{tail}}$, trong đó đuôi lấy đúng 63 token cuối đầy đủ ngữ cảnh, không tốn thêm chi phí search).
  - **Xuất Top-12 + Margin:** Sau bước khử hubness, lấy đúng $K = 12$ ứng viên điểm cao nhất cho mỗi query kèm **margin** $m_q = s_{q,(1)} - s_{q,(2)}$ (hiệu điểm giữa ứng viên hạng 1 và hạng 2). *(Vì sao chọn $K=12$? Trong pilot synthetic `Exp 2A`, 93.3% lỗi R@1 của Stage 1 vẫn nằm gọn trong Top-12.)*
- **(c) Reused hay Ours:** Hộp trên hình là đầu ra trung gian (**I/O**); phần `sentence_window_score_mean_max` / `sliding_head_tail` là kỹ thuật training-free của nhóm.
- **(d) Code:** [`src/retrieval/search.py`](../../src/retrieval/search.py) và [`src/retrieval/long_query.py`](../../src/retrieval/long_query.py).
- **(e) Trạng thái:** **Đã dùng trong mọi bản nộp `M1` / `M2` / `M3`** (`B1` = sentence-window + `.lower()`). Trên `M1`, long-query thêm **+5.9 mAP** ở ucc (55.31 so với 49.39 khi cắt 64 token). Thực tế `M3` rerank top-**20** của `M2` (K = 20 tốt hơn K = 10 trên ucc), không phải top-12.

---

### Dải `STAGE 2` — Uncertainty-routed selective verification (~30–35% queries)

#### 3.11. Nhóm Triggers (`any fires → route`)
Router đánh giá 3 nhóm tín hiệu bất định cho mỗi truy vấn $q$. Chỉ cần **ít nhất một tín hiệu kích hoạt**, $q$ được đưa vào danh sách cần kiểm chứng bằng VLM 2B. Nếu tổng số query kích hoạt vượt quá trần ngân sách `budget_cap` (ví dụ 35%), hàm `_compute_hardness_key` trong [`src/rerank/router.py`](../../src/rerank/router.py) sẽ chấm điểm độ khó tổng hợp (cộng trọng số từ collision + truncation + mức độ bất đồng nhánh + độ nhỏ của margin) để chỉ giữ lại đúng `budget_cap` ca khó nhất.

1. **`Low batch-quantile margin`** *(Reused — xám)*
   - **(a) Vấn đề:** Không thể cố định một ngưỡng margin tuyệt đối (như $m_q \le 0.03$) vì trên test thật margin sụp **4.6×** so với synthetic (`p50 = 0.00653` vs `0.03003`). Ngưỡng học từ synthetic sẽ hiểu nhầm hầu hết query thật là "khó" và đẩy ~95% sang VLM, phá vỡ ngân sách tính toán.
   - **(b) Cơ chế:** Tính phân vị thứ $\tau$ (mặc định $\tau = 0.35$, tức 35% thấp nhất) ngay trên tập margin của lô truy vấn hiện tại: kích hoạt `low_margin` khi $m_q \le Q_\tau(\{m_1, \dots, m_N\})$. *(Ở chế độ streaming thực thụ `streaming=True`, không có lô truy vấn nên router chuyển sang dùng ngưỡng `margin_threshold` đã hiệu chỉnh trước.)*
   - **(c) Reused hay Ours:** **Reused existing method (xám)** — định tuyến theo margin là kỹ thuật phổ biến, được điều chỉnh sang phân vị lô để chịu được dịch chuyển miền (domain shift).
   - **(d) Code:** [`src/rerank/router.py`](../../src/rerank/router.py) (`route_candidates`).
   - **(e) Trạng thái:** **Đã chạy offline trên ucc** (chấm 100% truy vấn một lần rồi quét ngân sách trên cache). Margin-only ở ngân sách 20% / 35%: **61.45 / 64.01** mAP (`M2` Stage 1: 57.75). Bản nộp `M3` cuối định tuyến **100%** truy vấn vì rẻ (PAB2026 ≈ 40k cặp, ~45 phút L4 ở 768 px) và cao hơn ~6 mAP so với 35%, nên ngân sách định tuyến giờ là trục ablation / Pareto.

2. **`Subspace disagreement: z_app vs z̃_act (Top-5 Jaccard)` `[NEW]`** *(Our contribution — xanh ngọc đậm)*
   - **(a) Vấn đề:** Margin một mình có điểm mù nghiêm trọng: **ca "tự tin sai" (*overconfident error*)**. Ví dụ, khi ngoại hình áo đỏ + balo xám khớp cực mạnh với Ảnh A (đang đi bộ), điểm tổng hợp của Ảnh A bỏ xa Ảnh B → margin lớn → trigger 1 tưởng là "dễ" và bỏ qua! Nhưng nếu soi riêng hai nhánh trực giao ở Stage 1, nhánh ngoại hình $z_{\text{app}}$ đang bầu cho các ảnh *áo đỏ đi bộ*, trong khi nhánh hành động $\tilde{z}_{\text{act}}$ lại bầu cho các ảnh *đang trượt ngã*.
   - **(b) Cơ chế & công thức:** Xếp hạng riêng gallery bằng nhánh ngoại hình ($\text{Top5}_{\text{app}}$) và bằng nhánh hành động trực giao ($\text{Top5}_{\text{act}}$), rồi đo độ bất đồng bằng **khoảng cách Jaccard** (*1 trừ tỷ lệ phần giao trên phần hợp*):
     $$d_q = 1 - \frac{\left|\text{Top5}_{\text{app}}(q) \cap \text{Top5}_{\text{act}}(q)\right|}{\left|\text{Top5}_{\text{app}}(q) \cup \text{Top5}_{\text{act}}(q)\right|} \in [0, 1]$$
     - **Ví dụ số cụ thể:**
       - Nếu hai nhánh chọn cùng 5 ảnh giống hệt nhau: $|\cap|=5, |\cup|=5 \Rightarrow d_q = 1 - 5/5 = \mathbf{0.0}$ (đồng thuận tuyệt đối, không cần route).
       - Nếu $\text{Top5}_{\text{app}} = \{A, B, C, D, E\}$ và $\text{Top5}_{\text{act}} = \{A, F, G, H, I\}$ (chỉ trùng đúng 1 ảnh $A$): $|\cap|=1, |\cup|=9 \Rightarrow d_q = 1 - 1/9 = \mathbf{0.889} \ge 0.4$ → **kích hoạt route ngay lập tức** dù margin tổng hợp có cao đến mấy!
     - Mặc định ngưỡng kích hoạt `disagree_threshold = 0.4` (tương đương hai tập Top-5 trùng từ 2 ảnh trở xuống).
   - **(c) Reused hay Ours:** **Our contribution (xanh ngọc đậm + nhãn `NEW`)** — tín hiệu định tuyến đặc thù chỉ tạo được nhờ kiến trúc tách trực giao ở Stage 1.
   - **(d) Code:** [`src/models/wise_ortho_dora.py`](../../src/models/wise_ortho_dora.py) và [`src/rerank/router.py`](../../src/rerank/router.py) (`compute_subspace_disagreement`, `route_candidates`).
   - **(e) Trạng thái:** **Đã chạy offline** trong router đa tín hiệu (margin + subspace disagreement + collision + truncated): trên ucc router hơn margin-only **+0.9 / +1.4 mAP** ở 20% / 35% (62.38 / 65.36 so với 61.45 / 64.01). Trên val_syn_18x thì margin-only lại nhỉnh hơn (97.72 so với 97.07 ở 35%). **Chưa tách riêng** đóng góp của disagreement khỏi các trigger khác.

3. **`Top-1 collision / >64-token query`** *(Our engineering/analysis — xanh ngọc nhạt)*
   - **(a) Vấn đề:** Đánh thẳng vào hai điểm gãy đã đo trên PAB2026 thật: (i) nhiều câu hỏi đang cùng giành một ảnh Top-1 (30.18% va chạm), và (ii) câu dài >64 token (31.95%) có nguy cơ mất thông tin hành động cuối câu ở Stage 1.
   - **(b) Cơ chế:**
     - `top1_collision`: kích hoạt (chỉ trong chế độ batch `streaming=False`) khi ảnh Top-1 của query $q$ cũng là ảnh Top-1 của ít nhất một query khác.
     - `truncated_low_margin`: kích hoạt khi `truncated=True` (query vượt 64 token) **và** margin $m_q$ thấp hơn hoặc bằng trung vị (hoặc `2 * margin_threshold` ở chế độ streaming) — tránh lãng phí VLM cho những câu dài nhưng Stage 1 đã quá chắc chắn.
   - **(c) Reused hay Ours:** **Our engineering/analysis (xanh ngọc nhạt)** — bộ chốt bảo vệ suy trực tiếp từ audit `Exp 1B`/`Exp 2B`.
   - **(d) Code:** [`src/rerank/router.py`](../../src/rerank/router.py), dùng cờ độ dài từ [`src/retrieval/long_query.py`](../../src/retrieval/long_query.py).
   - **(e) Trạng thái:** **Đã chạy offline** như một phần của router đa tín hiệu ở trên; **chưa ablation bật/tắt riêng** từng guard.

#### 3.12. `Route? (~30–35% of queries)` → `Qwen3-VL-Reranker-2B on Top-12`
- **(a) Vấn đề giải quyết:** Dual encoder dù có tách trực giao vẫn nén cả ảnh thành vector trước khi đọc câu hỏi, nên không thể "soi chéo" từng vùng pixel với từng mệnh đề dài 100 token (như *"tay trái giữ vai người bên cạnh trong khi chân trượt"*). Ngược lại, chạy VLM 8B trên toàn bộ 100% truy vấn vượt xa ngân sách 24 GB VRAM.
- **(b) Cơ chế:**
  - Hình thoi `Route?` chỉ cho **~30–35%** truy vấn khó rẽ xuống nhánh **`Yes`** vào `Qwen/Qwen3-VL-Reranker-2B` (chạy BF16 chỉ tốn **~5 GB VRAM** trên Colab L4); ~65–70% truy vấn dễ đi nhánh **`No (bypass)`** sang thẳng Stage 3.
  - Với mỗi cặp `(query gốc đầy đủ không cắt 64 token, ảnh ứng viên trong Top-12)` (ảnh được resize giữ tỷ lệ, cạnh dài tối đa 384 px và làm tròn bội số 32 qua `resize_for_qwen3`), `Qwen3-VL-Reranker-2B` chạy cross-attention giữa chữ và pixel rồi trả về **VLM logit** (hiệu log-xác suất giữa token `"yes"` và `"no"`).
  - Mọi điểm chấm đều được ghi cache vào JSONL theo khóa `(query_id, gallery_id)` để ngắt giữa chừng vẫn resume được và có thể quét nhiều mức routing/calibration mà không phải chạy lại VLM.
  - **Chi phí ước tính cho PAB2026:** ~30–35% của 1,978 truy vấn $\approx$ 600–700 truy vấn $\times$ 12 ảnh $\approx$ **7.2k–8.4k lượt forward 2B** (so với ~98.9k lượt forward 8B của các đội dùng ensemble 29B).
- **(c) Reused hay Ours:** **Reused existing method (xám)** — mô hình mở của Qwen; nhóm chỉ xây lớp wrapper cache/resume và cơ chế chọn lọc query gửi vào.
- **(d) Code:** [`src/rerank/qwen_reranker.py`](../../src/rerank/qwen_reranker.py).
- **(e) Trạng thái:** **Đã chạy full `M3`** trên 100% truy vấn (dùng nguyên mô hình, không fine-tune). ucc: 57.75 → **71.31** mAP (K10, w0.85). PAB2026 server: **91.02 mAP / R@1 86.35** (K20, w0.85, 768 px), so với `M2` 78.08 / 67.34. Chi phí L4: 68.6 ms/cặp, 4.8 GB VRAM peak. Báo cáo: [`runs/rerank/phase3_summary.md`](../../runs/rerank/phase3_summary.md).

---

### Dải `STAGE 3` — Calibrated assignment (Dual-protocol output)

#### 3.13. `Per-source Platt scaling (cosine vs VLM logits)`
- **(a) Vấn đề giải quyết:** Sau Stage 2, mỗi truy vấn đến từ một trong **hai nguồn điểm hoàn toàn lệch thang đo (scale mismatch)**:
  - ~65–70% truy vấn đi đường `No (bypass)` mang điểm **cosine similarity** từ Stage 1 (thường nằm gọn trong khoảng hẹp `0.15 – 0.28`, khoảng cách Top-1 vs Top-2 chỉ cỡ `0.006`).
  - ~30–35% truy vấn đi qua `Qwen3-VL-Reranker-2B` mang **VLM logits** (trải rộng từ `-6` tới `+8`, khoảng cách Top-1 vs Top-2 có thể là `3.5`).
  - Nếu bỏ thẳng hai loại số này vào cùng một bài toán ghép cặp toàn cục (`CH-SIA`), độ chênh `3.5` của VLM sẽ lớn gấp ~500 lần độ chênh `0.006` của cosine — khiến mọi truy vấn có VLM luôn "áp đảo" và cướp ảnh của mọi truy vấn không route!
- **(b) Cơ chế & công thức:** Fit một phép biến đổi logistic **Platt scaling** (Platt, 1999) riêng cho từng nguồn $k \in \{\text{stage1}, \text{stage2}\}$ trên tập validation `val_syn_18x` (tuyệt đối không fit trên test):
  $$p_{q,j} = P(y=1 \mid s_{q,j},\,\text{source}=k) = \sigma(a_k\, s_{q,j} + b_k) = \frac{1}{1 + \exp(-(a_k\, s_{q,j} + b_k))}$$
  - Các tham số $(a_k, b_k)$ được tìm bằng tối ưu hóa BFGS với mục tiêu làm mượt hữu hạn theo Lin et al. (2007): nhãn dương $t_+ = \frac{N_+ + 1}{N_+ + 2}$, nhãn âm $t_- = \frac{1}{N_- + 2}$ (ngăn tham số bùng nổ ra vô cực khi dữ liệu tách tuyến tính).
  - Sau bước này, dù điểm gốc là cosine `0.24` hay VLM logit `+4.2`, tất cả đều được quy về **xác suất thật khớp nhau $p_{q,j} \in (0, 1)$**.
- **(c) Reused hay Ours:** **Reused existing method (xám)** — Platt scaling kinh điển, áp dụng theo từng nguồn điểm.
- **(d) Code:** [`src/assignment/calibration.py`](../../src/assignment/calibration.py) (`PlattCalibrator`).
- **(e) Trạng thái:** **Đã implement + unit-test**; **chưa dùng**: `M3` hiện ghép điểm bằng blend z-score $w \cdot z(s_2) + (1-w) \cdot z(s_1)$ trên top-K ($w = 0.85$, chọn trên ucc) thay cho Platt.

#### 3.14. `CH-SIA: min-cost flow with entropy-weighted slack`
- **(a) Vấn đề giải quyết:** Trong giao thức đánh giá theo lô (*batch*, khi cả 1,978 truy vấn có mặt cùng lúc trên bảng xếp hạng PAB2026), nhiều truy vấn vẫn có thể cùng chọn một ảnh Top-1. Thuật toán ghép cặp 1-1 không trọng số (*unweighted bipartite matching* / Hungarian) mà các đội top thường dùng có hai nhược điểm: (1) coi mức độ tự tin của mọi truy vấn như nhau, nên có thể buộc một truy vấn **rất chắc chắn** phải nhường Top-1 cho một truy vấn **rất phân vân**; và (2) ép cứng tính 1-1 ngay cả khi ứng viên thay thế quá tệ.
- **(b) Cơ chế & công thức từng bước (`solve_chsia`):**
  1. **Đo độ phân vân bằng Entropy Shannon chuẩn hóa:** Trên Top-$K$ ứng viên của truy vấn $q$, biến đổi điểm đã hiệu chỉnh thành phân phối xác suất tổng bằng 1 qua softmax theo nhiệt độ $T$ (`temp = 0.015`): $p_q = (p_{q,1}, \dots, p_{q,K})$, rồi tính:
     $$\hat{H}(p_q) = -\frac{1}{\ln K}\sum_{k=1}^{K} p_{q,k}\ln p_{q,k} \in [0, 1]$$
     - Vì chia cho $\ln K$ (entropy cực đại khi $K$ ứng viên có xác suất đều $1/K$), $\hat{H}(p_q)$ luôn nằm đẹp trong $[0, 1]$: $\hat{H} \approx 0$ nghĩa là truy vấn $q$ **rất tự tin** vào Top-1; $\hat{H} \approx 1$ nghĩa là truy vấn $q$ **phân vân đều** giữa nhiều ứng viên.
  2. **Lập bài toán ghép cặp chi phí cực tiểu (Min-Cost Flow / Linear Sum Assignment):** Thu gọn tập cột xuống hội (*union*) các ảnh xuất hiện trong Top-$K$ của tất cả truy vấn, rồi xây ma trận chi phí gồm hai thành phần:
     - **Hối tiếc có trọng số entropy (*entropy-weighted regret*):** Nếu truy vấn $q$ phải nhận ứng viên thứ $k$ thay vì Top-1 tốt nhất của nó, chi phí hối tiếc là:
       $$C_{q,k} = \big(1.5 - \hat{H}(p_q)\big)\cdot\big(s_{q,(1)} - s_{q,k}\big)$$
       Truy vấn tự tin ($\hat{H} \to 0$) có trọng số gần `1.5`, còn truy vấn phân vân ($\hat{H} \to 1$) chỉ có trọng số `0.5` — chênh nhau tới **3 lần**!
     - **Nhánh lỏng có phạt theo entropy (*entropy-weighted slack*):** Khi bật `slack_base` $\Delta_0 > 0$, mỗi truy vấn $q$ được cấp thêm một cột "slack" riêng (cho phép giữ lại Top-1 không ràng buộc thay vì bị ép gán vào một ứng viên tệ hại) với mức phạt:
       $$\Delta_q = \Delta_0\big(1 - \hat{H}(p_q)\big)$$
  3. **Ví dụ số trực quan (2 truy vấn tranh nhau 1 ảnh $I^*$):**
     - Giả sử **Query 1 (rất tự tin)** có $\hat{H}_1 = 0.10$, Top-1 là $I^*$ (`0.90`), Top-2 là $I_2$ (`0.60`), mất mát điểm nếu nhường = `0.30`.
     - **Query 2 (phân vân)** có $\hat{H}_2 = 0.85$, Top-1 cũng là $I^*$ (`0.55`), Top-2 là $I_3$ (`0.45`), mất mát điểm nếu nhường = `0.10`.
     - Trọng số regret của Query 1 là $1.5 - 0.10 = 1.40 \Rightarrow$ chi phí nếu Query 1 nhường là $1.40 \times 0.30 = \mathbf{0.42}$. Trong khi Query 2 có trọng số $1.5 - 0.85 = 0.65 \Rightarrow$ chi phí nếu Query 2 nhường chỉ là $0.65 \times 0.10 = \mathbf{0.065}$ (nhỏ hơn gấp 6.5×!).
     - Đồng thời phạt slack $\Delta_1 = 0.90\,\Delta_0$ (rất cao, ép giữ kỷ luật ghép cặp) vs $\Delta_2 = 0.15\,\Delta_0$ (rất nhỏ, dễ dịch chuyển êm ái). Bộ giải `scipy.optimize.linear_sum_assignment` sẽ lập tức **giữ $I^*$ cho Query 1** và **điều Query 2 sang $I_3$** — chạy cho cả 1,978 queries trên CPU chỉ mất **~1.2–1.3 giây** (đo trong `Exp 2D`).
- **(c) Reused hay Ours:** **Our contribution (xanh ngọc đậm)** — mở rộng ghép cặp 1-1 chuẩn bằng trọng số hối tiếc và phạt slack theo entropy chuẩn hóa trên thang điểm đã Platt-calibrate.
- **(d) Code:** [`src/assignment/chsia.py`](../../src/assignment/chsia.py) (`compute_normalized_entropy`, `solve_chsia`).
- **(e) Trạng thái:** **Đã implement + unit-test + kiểm thử tốc độ & khử va chạm trong `Exp 2D`** ([`exp2d_hubness_and_chsia.json`](../../runs/exp2_siglip2_audit/exp2d_hubness_and_chsia.json): giảm va chạm về `0.0%` trong `1.18–1.29 s` CPU); **chưa chạy end-to-end `M4` trên `M3` đã calibrate**.

#### 3.15. `Streaming-safe ranking` & `Batch-injective ranking`
- **(a) Vấn đề giải quyết:** Trong thực tế triển khai camera an ninh (streaming), người dùng gõ từng truy vấn lẻ tẻ một — hệ thống **không thể** chờ gom đủ 1,978 truy vấn để giải ghép cặp 1-1 toàn cục như trên bảng xếp hạng cuộc thi.
- **(b) Cơ chế:** Từ đầu ra đã hiệu chỉnh của Platt scaling, sơ đồ tách rõ 2 nhánh đầu ra:
  - **Nhánh trái — `Streaming-safe ranking`:** Đi thẳng xuống không qua `CH-SIA` (kết hợp Stage 1 dùng QB-Norm với querybank cố định và Stage 2 dùng ngưỡng streaming). Đầu ra của truy vấn $q$ hoàn toàn bất biến dù bạn gửi 1 truy vấn hay 1,978 truy vấn.
  - **Nhánh phải — `Batch-injective ranking`:** Đi qua `CH-SIA` (và tùy chọn Dual-Softmax ở Stage 1) để khử va chạm toàn cục, phục vụ so sánh sòng phẳng với các đội dùng batch matching trên leaderboard.
- **(c) Reused hay Ours:** Hai đầu ra xếp hạng (**I/O**), nối trực tiếp với giao thức báo cáo kép ở Dải 4.
- **(d) Code:** [`src/eval/metrics.py`](../../src/eval/metrics.py) và [`src/eval/submission.py`](../../src/eval/submission.py).
- **(e) Trạng thái:** **Đã implement + unit-test**; đã xuất và nộp thành công `B0`, `M1`, `M2`, `M3` lên eval server (mAP 42.38 → 76.69 → 78.08 → **91.02**).

---

### Dải `EVALUATION & ANALYSIS` — Hạ tầng đánh giá & phát hiện thực nghiệm

#### 3.16. `Leak-free synthetic val (18.6:1 distractors)`
- **(a) Vấn đề:** Nếu chia validation ngẫu nhiên từ 75 shard, cùng một prompt slot `(subdir, idx)` (ảnh sinh từ cùng 1 prompt) xuất hiện ở cả train lẫn val gây rò rỉ dữ liệu. Nếu chỉ dùng gallery 1k–3k ảnh thì bài toán quá dễ, không phản ánh được độ khốc liệt 36,773 : 1,978 của PAB2026.
- **(b) Cơ chế:** Rút từ 5 shard giữ riêng `70..74` với **`0` slot trùng tập train**, tạo tập `val_syn_18x` gồm **1,000 truy vấn** (cân bằng 500 normal / 500 anomaly) tìm trên **18,600 ảnh gallery** (đúng tỷ lệ nhiễu **18.6 : 1** giống PAB2026). Dùng để tune $\beta, \lambda_{1,2}, \tau$ và fit Platt scaling mà không chạm dữ liệu test.
- **(c) Reused hay Ours:** **Our engineering/analysis (xanh ngọc nhạt)**.
- **(d) Code:** [`src/data/coreset.py`](../../src/data/coreset.py), manifest [`data/curated/val_syn_18x_manifest.json`](../../data/curated/val_syn_18x_manifest.json).
- **(e) Trạng thái:** **Đã xây dựng và đóng gói `.tar` xong** ([`data/curated/curation_report.json`](../../data/curated/curation_report.json)).

#### 3.17. `Dual-protocol reporting (streaming vs batch)`
- **(a) Vấn đề:** Trộn điểm batch với điểm streaming sẽ che giấu đóng góp thật của mô hình biểu diễn sau mẹo hậu xử lý tập test.
- **(b) Cơ chế:** Mọi mốc mô hình (`B0 → B1 → M1 → M2 → M3 → M4`) được chấm bằng cùng một bộ thước đo thống nhất (`mAP`, `R@1`, `R@5`, `R@10`, `R@12`, `unique_top1`, `collision_pct`, `margin_quantiles`) trên cả hai cột Streaming và Batch.
- **(c) Reused hay Ours:** **Our engineering/analysis (xanh ngọc nhạt)**.
- **(d) Code:** [`src/eval/metrics.py`](../../src/eval/metrics.py).
- **(e) Trạng thái:** **Đã implement + unit-test**; đã chạy trên `B0` và pilot `Exp 2D`.

#### 3.18. `mAP vs VRAM / FLOPs Pareto (≤ 24 GB)`
- **(a) Vấn đề:** Nếu chỉ nhìn một con số mAP duy nhất, người đọc không thấy được sự khác biệt gấp 10–50× về phần cứng giữa các hệ thống 29B trên A100-80GB và hệ thống chạy trên 1 GPU ≤ 24 GB.
- **(b) Cơ chế:** Ghi log đồng thời chất lượng (`mAP`, `R@k`) và chi phí (`peak_vram_gb`, `gpu_hours`, `ms_per_query`, `index_mb`, số lượt forward VLM theo từng mức ngân sách `20% / 30% / 35% / 50% / 100%`) để vẽ biên Pareto (*Pareto frontier* = tập các điểm không bị đối thủ nào vượt ở cả độ chính xác lẫn tài nguyên cùng lúc).
- **(c) Reused hay Ours:** **Our engineering/analysis (xanh ngọc nhạt)**.
- **(d) Code:** **Mới chỉ thiết kế** trong [`docs/implementation_plan.md`](../implementation_plan.md) (`src/eval/pareto.py` chưa được tạo); hàm quét ngân sách `sweep_routing_budgets` đã có sẵn trong [`src/rerank/router.py`](../../src/rerank/router.py).
- **(e) Trạng thái:** **Mới có một phần**: đường cong mAP theo ngân sách định tuyến (20 / 35 / 75 / 100% trên ucc) và VRAM / độ trễ từng stage (train `M1` 11.7 GB, `M2` 20.3 GB trên A100; reranker 4.8 GB, 68.6 ms/cặp trên L4), tất cả ≤ 24 GB. Bảng / biểu đồ Pareto hoàn chỉnh chưa làm.

#### 3.19. `Findings: 4.6× real margin collapse; SigLIP2 padding / lowercase pitfalls; PAB2025 test ⊂ PAB2026 gallery`
- **(a) Vấn đề:** Ngăn cả nhóm mắc 3 sai lầm chết người: dùng ngưỡng margin cố định từ synthetic, dính bug tiền xử lý âm thầm của SigLIP2, và vô tình gây rò rỉ dữ liệu kiểm thử.
- **(b) Cơ chế:** Rút trực tiếp từ pilot `Exp 1–3`, đối chiếu mã băm CRC32 từng byte giữa PAB2025 và PAB2026, và thực nghiệm chẩn đoán `B0` có/không `.lower()`.
- **(c) Reused hay Ours:** **Our engineering/analysis (xanh ngọc nhạt)**.
- **(d) Code / Báo cáo:** [`runs/exp2_siglip2_audit/exp2b_real_test_report.json`](../../runs/exp2_siglip2_audit/exp2b_real_test_report.json), [`runs/b0_pab2025/report.json`](../../runs/b0_pab2025/report.json), [`scripts/eval_b0_pab2025.py`](../../scripts/eval_b0_pab2025.py).
- **(e) Trạng thái:** **Đã đo đạc, xác minh thực tế và vá thẳng vào code** (`padding="max_length"` và `.lower()` trong [`src/models/train.py`](../../src/models/train.py) và [`scripts/mine_counterfactuals.py`](../../scripts/mine_counterfactuals.py)).

---

## 4. "Beyond re-implementing": Ranh giới rõ ràng & kế hoạch Ablation chứng minh

Câu hỏi phản biện chắc chắn sẽ xuất hiện trong báo cáo tiến độ: *"Nhóm chỉ ghép các công cụ có sẵn, hay thực sự có đóng góp phương pháp riêng?"*

> **Nguyên tắc trung thực khoa học:** Mọi tuyên bố về tính mới dưới đây đều ở mức **"theo hiểu biết của nhóm (to our knowledge)"** dựa trên khảo sát tài liệu TPAS 2023–2026, và **chỉ có giá trị khi được chứng minh bằng thực nghiệm ablation** (*bật/tắt từng khối một trong khi giữ nguyên mọi thứ khác*). Nếu một khối mới không cải thiện kết quả khi ablation, nhóm sẽ ghi nhận trung thực hoặc loại bỏ.

| Nhóm | Thành phần cụ thể | Phân tích đối chiếu với literature |
| :--- | :--- | :--- |
| **Tái sử dụng (Reused)** | `SigLIP2-SO400M-384`, `DoRA`, `WiSE-FT`, `QB-Norm / CSLS / Dual-Softmax`, `Qwen3-VL-Reranker-2B`, `Platt scaling`, ý tưởng ghép cặp 1-1 toàn cục (*bipartite matching*) của các đội top | Đều là phương pháp/mô hình đã công bố và chứng minh tốt; nhóm thừa nhận nguồn gốc rõ ràng và kế thừa làm nền tảng. |
| **Đóng góp phương pháp của nhóm (*to our knowledge*)** | **1. Tách trực giao Gram-Schmidt + query gate $\alpha(T)$ trên dual encoder có WiSE-FT** | **LightAIR** (`arXiv:2608.09152`) chỉ dùng phép chiếu trực giao trên **cross-encoder ~233M** (không scale được lên gallery 36.7k ảnh). Nhóm đưa tách trực giao vào **dual encoder** giữ nguyên tốc độ tìm kiếm single-matmul kèm neo prior $v_0$. |
| | **2. Hàm mất mát bất đối xứng trên cặp twins** ($\mathcal{L}_{\text{app}}$ che twins + $\mathcal{L}_{\text{act}}$ margin trên twins + $\mathcal{L}_{\text{KL}}$ từ cache) | Triệt tiêu xung đột đạo hàm ngoại hình–hành động trên cặp song sinh mà không cần nạp bản sao teacher thứ hai vào VRAM. |
| | **3. Quy trình đào counterfactual twins bằng embedding có 2 lớp chống false-negative + hợp nhất cặp given PAB2025 train** | Giải quyết việc PAB2026 thiếu cột `hard_i_id` và độ phủ thấp (25%) của cặp given trong core-set, nâng độ phủ lên **99.16%** mà không cần gán nhãn thủ công. |
| | **4. Trigger `Subspace disagreement` (Top-5 Jaccard giữa $z_{\text{app}}$ và $\tilde{z}_{\text{act}}$)** | Tín hiệu định tuyến mới khai thác trực tiếp cấu trúc hai nhánh trực giao để bắt ca "tự tin sai" mà margin bỏ sót. |
| | **5. `CH-SIA`: min-cost flow với trọng số hối tiếc và slack theo entropy $\Delta_q = \Delta_0(1 - \hat{H}(p_q))$** | Khác ghép cặp cứng không trọng số của các đội top: bảo vệ truy vấn tự tin (entropy thấp) và cho truy vấn mơ hồ (entropy cao) dịch chuyển mềm trên thang điểm đã Platt-calibrate. |
| **Kỹ thuật & Đánh giá của nhóm** | **6. Core-set 200k phân tầng Action×Scene + `val_syn_18x` (18.6:1, 0 slot trùng) + Báo cáo song song Streaming vs Batch + Biên Pareto mAP–VRAM/FLOPs** | Chuẩn hóa thực nghiệm trong ràng buộc ≤ 24 GB và ngăn ảo giác tăng điểm do rò rỉ dữ liệu hoặc trộn giao thức. |

### Danh sách Ablation bắt buộc để chứng minh từng đóng góp
1. **Chứng minh tách trực giao Gram-Schmidt:** So sánh `M2` (`WiSE-Ortho-DoRA`) vs `M2 w/o Gram-Schmidt` (giữ hai đầu MLP nhưng bỏ phép chiếu trực giao) vs `M1` (vanilla DoRA, một nhánh duy nhất) trên cùng core-set 200k và cùng cấu hình train.
2. **Chứng minh hàm mất mát bất đối xứng & dữ liệu twins:** So sánh `M2` đầy đủ vs `M2 w/o L_act` vs `M2 w/o twin masking trong L_app` vs `M2 w/o L_KL`; so thêm `mined-only twins` vs `given + mined twins` (Option B), và `uniform 200k` vs `Action×Scene stratified 200k`.
3. **Chứng minh trigger `Subspace disagreement`:** So sánh `margin-only routing` vs `margin + subspace disagreement` **ở đúng cùng một ngân sách rerank (`budget_cap` bằng nhau, ví dụ cùng 30% hoặc 35% truy vấn)** — chỉ được tính là thắng nếu mAP/R@1 cao hơn tại đúng cùng số lượt gọi `Qwen3-VL-Reranker-2B`.
4. **Chứng minh `CH-SIA` trọng số entropy:** So sánh `Streaming-safe (M3)` vs `Unweighted SIA` (`entropy_weighted=False, slack_base=0`) vs `CH-SIA đầy đủ` (`entropy_weighted=True, slack_base > 0`) trên cùng đầu ra đã Platt-calibrate.

---

## 5. Các con số hiện có (Phân biệt rõ Đo thực tế vs Dự kiến)

> **Quy tắc tuyệt đối:** Mọi con số trong Bảng A đều được **đo thực tế** từ các file báo cáo trong repo; **không** ước đoán hay tự điền số cho các mô hình chưa chạy. **Cập nhật 2026-12-15:** `M1`, `M2`, `M3` đã có điểm đo thực tế (3 dòng cuối Bảng A); `M4` chưa chạy.

### A. Kết quả ĐÃ ĐO THỰC TẾ (Measured)

| Hạng mục | Nguồn kiểm chứng trong repo | Con số đo thực tế | Ý nghĩa / Lưu ý ngữ cảnh |
| :--- | :--- | :--- | :--- |
| **Frozen SigLIP2 `B0` trên PAB2026 eval server** (36,773 ảnh × 1,978 queries, 64-tok) | `WORKLOG.md` (`runs/b0_frozen_siglip2/answer.zip`) | **mAP 42.38** · **R@1 30.84** · **R@5 57.79** · **R@10 66.73** | Điểm nộp server chính thức đầu tiên (chưa `.lower()`, chưa long-query, chưa train). |
| **`B0` chẩn đoán trên PAB2025 test** (1,978 ảnh × 1,978 queries, đóng băng, không tuning) | [`runs/b0_pab2025/report.json`](../../runs/b0_pab2025/report.json) + audit lowercase | **mAP 76.89** (**79.08** khi `.lower()`) · **R@1 65.42** · R@5 90.80 · R@10 95.05.<br>Theo nhóm: **Anomaly 70.33** vs **Normal 83.46** mAP | Khoảng cách 13.13 mAP khẳng định **hành động bất thường là điểm yếu chính**; chỉ dùng chẩn đoán, tuyệt đối không dùng để tune. |
| **Kiểm toán phân phối tập test thật PAB2026** (36,773 × 1,978, frozen SigLIP2) | [`runs/exp2_siglip2_audit/exp2b_real_test_report.json`](../../runs/exp2_siglip2_audit/exp2b_real_test_report.json) | Margin sụp **4.6×** so với synthetic (`p50 = 0.00653` vs `0.03003`); **30.18%** va chạm Top-1 trực tiếp (`597/1,978`, chỉ 1,640 ảnh duy nhất); **31.95%** (`632/1,978`) query > 64 token | Bằng chứng trực tiếp buộc phải có batch-quantile routing, hubness suppression và long-query fusion. |
| **Lọc Core-set 200k & `val_syn_18x`** | [`data/curated/curation_report.json`](../../data/curated/curation_report.json) | **200,000** ảnh core-set từ **1,013,606** dòng thô (giữ 100% 13,899 actions, 2,190 scenes, 46,295 strata; `falling` còn 4.0%); `val_syn_18x`: **1,000** queries (500 normal / 500 anomaly) × **18,600** ảnh (tỷ lệ 18.6:1, `0` slot trùng train) | File `train_coreset_200k.zip` nặng 19.45 GB đã đồng bộ hoàn chỉnh lên HF Hub. |
| **Đào & hợp nhất Counterfactual Twins (200k core-set)** | [`runs/mine_cf_hf/mined/siglip2-so400m-384/report.json`](../../runs/mine_cf_hf/mined/siglip2-so400m-384/report.json), [`runs/mine_cf/merge_report.json`](../../runs/mine_cf/merge_report.json) | **Mined (`cos ≥ 0.75`):** phủ **98.86%** ($\ge 1$ twin), trung vị cos **0.864**, **83.3%** cùng scene.<br>**Merged (Option B):** **25.0%** (`50,093`) anchor có given PAB2025 twin (trung vị image cos **0.697**), **74.1%** (`148,221`) mined-only, **99.16%** tổng độ phủ (`1,686` không có twin); frozen SigLIP2 nhầm caption sang twin thật **2.0%** số lần | Hai lớp guard đã loại 465,076 ứng viên caption-prefers-cf và 123 near-dup caption. |
| **Pilot Stage 2 (`Exp 3`)** | [`runs/exp3_qwen3_2b_audit/report.json`](../../runs/exp3_qwen3_2b_audit/report.json) | `Qwen3-VL-Reranker-2B` (BF16) sửa đúng **42/42** truy vấn khó bị Stage 1 đoán sai (pilot **60 truy vấn** synthetic: R@1 `30.0% → 100.0%`, `0` regression) | **Chỉ là pilot nhỏ 60 truy vấn** để xác nhận năng lực mô hình 2B, **không phải** kết quả toàn tập test thật PAB2026. |
| **`M1` (vanilla DoRA) + `B1`** | `WORKLOG.md` (2026-12-11); checkpoint [`tungnguyenlam/cvaicity-models`](https://huggingface.co/tungnguyenlam/cvaicity-models) `m1/` | mAP / R@1: val_syn_18x **92.37 / 88.00** · ucc **55.31 / 39.66** · PAB2026 server **76.69 / 65.72** (R@5 90.85, R@10 94.24) | Mốc Gate 2; không rò rỉ (0/5,303 caption ucc trùng caption train). |
| **`M2` (`WiSE-Ortho-DoRA`, $\beta = 1.0$) + `B1`** | `WORKLOG.md` (2026-12-11); checkpoint [`tungnguyenlam/cvaicity-models`](https://huggingface.co/tungnguyenlam/cvaicity-models) `m2/` | mAP / R@1: val_syn_18x **94.99 / 91.90** · ucc **57.83 / 42.22** · PAB2026 server **78.08 / 67.34** (R@5 91.35, R@10 94.79) | Hơn `M1` ở cả 3 tầng; $\beta = 1.0$ tốt nhất (neo frozen không giúp). Stage 1 của `M3`. |
| **`M3` (`M2` + `Qwen3-VL-Reranker-2B`, 100% routing)** | [`runs/rerank/phase3_summary.md`](../../runs/rerank/phase3_summary.md), `WORKLOG.md` (2026-12-14) | val_syn_18x **97.72 / 96.50** (K10, w0.7) · ucc **71.31 / 60.49** (K10, w0.85) · PAB2026 server **91.02 / 86.35** (K20, w0.85, 768 px; R@5 96.41, R@10 97.07) | +12.9 mAP / +19.0 R@1 so với `M2` trên server; các tầng offline bám sát server. |

### B. Thông số MỤC TIÊU / DỰ KIẾN (Projected — ban đầu, trước khi train)
- **Ngân sách routing Stage 2:** Dự kiến **~30–35%** tổng số truy vấn (~600–700 / 1,978 queries $\approx$ 7.2k–8.4k lượt forward 2B).
- **Trần tài nguyên phần cứng:** Train và suy luận trọn bộ trong **≤ 24 GB VRAM** (1 GPU Colab L4).
- **Điểm số `M4`:** **Chưa có** (`M1`–`M3` đã đo, xem Bảng A). Bản nộp `M3` định tuyến 100% truy vấn; ngân sách ~30–35% ở trên giờ chỉ còn là điểm so sánh trên đường cong ngân sách.

---

## 6. Lỗi hiểu sai thường gặp (Pitfalls)

1. **Nhầm lẫn "trực giao ($\perp$) = độc lập thống kê (*statistically independent*)":**
   - Gram-Schmidt chỉ ép tích vô hướng tuyến tính $\langle z_{\text{app}}, \tilde{z}_{\text{act}} \rangle = 0$. Hai vector trực giao tuyến tính vẫn có thể chứa thông tin phụ thuộc phi tuyến với nhau (ví dụ thông tin màu áo vẫn có thể mã hóa qua một hàm phi tuyến trong $\tilde{z}_{\text{act}}$). Vì vậy **Gram-Schmidt không bao giờ đứng một mình** — bắt buộc phải đi cùng **asymmetric loss** để buộc $\tilde{z}_{\text{act}}$ học đúng sự khác biệt hành động trên cặp song sinh.
2. **Nhầm lẫn "che mặt nạ (*masking*) twins trong $\mathcal{L}_{\text{app}}$ = vứt bỏ twins":**
   - Ngược lại hoàn toàn! Che mặt nạ trong $\mathcal{L}_{\text{app}}$ chỉ miễn phạt cho nhánh ngoại hình $z_{\text{app}}$ (để $z_{\text{app}}$ không bị ép đẩy hai ảnh cùng một người ra xa nhau). Trong cùng một bước backward đó, chính cặp twin ấy được đưa vào $\mathcal{L}_{\text{act}}$ làm **hard negative chủ lực** để ép nhánh hành động $\tilde{z}_{\text{act}}$ tách biệt rõ ràng.
3. **Nhầm lẫn "route càng nhiều càng tốt mà bỏ qua budget":**
   - Route 100% truy vấn đương nhiên tiệm cận điểm cao nhất của VLM 2B, nhưng làm mất sạch lý do tồn tại của router (trở lại mô hình reranking đại trà đắt đỏ). Giá trị của router nằm ở **sự đánh đổi ngân sách vs độ chính xác (budget–accuracy tradeoff)**: giữ gần trọn mức tăng mAP với chỉ ~30–35% số lượt forward, và mọi so sánh trigger (như `margin-only` vs `+ subspace disagreement`) **bắt buộc phải chốt cùng một `budget_cap`**.
4. **So sánh trực tiếp điểm Streaming với điểm Batch:**
   - Giao thức **Batch** (`Dual-Softmax`, `CH-SIA`, hay bipartite matching của các đội đầu bảng) nhìn thấy toàn bộ 1,978 truy vấn cùng lúc để khai thác ràng buộc 1-1 toàn cục. Giao thức **Streaming** chỉ nhìn từng truy vấn đơn lẻ như camera giám sát thật. So mAP Batch của phương pháp này với mAP Streaming của phương pháp kia là so sánh khập khiễng — vì thế ORTHO-CAS báo cáo riêng cả hai cột.
5. **Cảnh báo benchmark cực kỳ quan trọng — `PAB2025 test ⊂ PAB2026 gallery` (rò rỉ tập kiểm thử):**
   - Kiểm toán mã băm CRC32 từng byte cho thấy **100% (1,978/1,978) ảnh test của PAB2025 nằm nguyên vẹn (byte-identical) bên trong gallery 36,773 ảnh của PAB2026**, và các câu truy vấn của PAB2026 chính là phiên bản viết lại (*perturbed*) của caption PAB2025 (42 câu còn giống nguyên văn).
   - **Quy tắc bắt buộc:** Tuyệt đối **không** dùng nhãn PAB2025 test (hay bộ `multi-weather` sinh từ 1,978 ảnh test đó) để huấn luyện, tinh chỉnh siêu tham số ($\beta, \lambda, \tau$), fit Platt scaling, hay chọn checkpoint — làm vậy sẽ gây **test leakage** (rò rỉ dữ liệu kiểm thử). Nhóm chỉ dùng PAB2025 test như một **phép chẩn đoán trên mô hình đóng băng (`B0`)** để kiểm chứng pipeline; mọi bước tune/calibrate đều chạy trên `val_syn_18x` (không trùng slot với train). Riêng việc dùng cặp `hard_i_id` từ tập **train** PAB2025 (Option B) không chạm tập test, nhưng vẫn cần kiểm tra xác nhận thể lệ Track 4.
6. **Hai bẫy kỹ thuật âm thầm của `SigLIP2`:**
   - Phải dùng `padding="max_length"` (vì `SigLIP2` trích biểu diễn ở vị trí token cuối `[:, -1]`; padding động theo độ dài câu lớn nhất trong batch sẽ làm lệch vị trí pooling).
   - Phải gọi `.lower()` trước khi tokenize (vì Gemma tokenizer của SigLIP2 phân biệt chữ hoa/thường; chỉ riêng `.lower()` đã nâng `B0` đóng băng trên PAB2025 test từ **76.89 → 79.08 mAP** mà không train thêm một bước nào).

---

## 7. Bảng tổng hợp toàn hệ thống

| Thành phần | Stage | Reused / Ours | Vấn đề giải quyết | Trạng thái hiện tại | Ablation chứng minh |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Action×Scene stratified core-set (200k)** | 0. Data | Engineering | Cắt 80% dung lượng, giảm `falling` xuống 4.0%, giữ 100% actions/strata | **Đã chạy xong** (trên HF Hub) | Uniform 200k vs Action×Scene 200k |
| **Counterfactual twins (mined + given)** | 0. Data | **Ours** | Tạo cặp cùng ngoại hình khác hành động (phủ 99.16%, 2 lớp guard) | **Đã chạy xong** (trên HF Hub) | Mined-only vs Given+Mined (Option B) |
| **SigLIP2-SO400M (`v0`) + Long-Query** | Stage 1 | Reused + Eng. | Nền tảng <4 GB VRAM; cứu 31.95% truy vấn >64 token bị cắt cụt | **Đã chạy `B0` + pilot `Exp 2C`** | `B0` (64-tok) vs `B1` (long-query + hubness) |
| **DoRA adapters (`r=16`)** | Stage 1 | Reused | Chỉ train ~1.5% tham số (6 tầng trên cùng) trong ≤ 24 GB VRAM | **Đã train `M1`/`M2`** (server 76.69 / 78.08 mAP) | `B1` vs `M1` (vanilla DoRA) |
| **WiSE-FT residual gate `β`** | Stage 1 | Reused | Neo về frozen prior $v_0$, chống quên Sim2Real, sweep không cần retrain | **Đã sweep trên `M2`**: β = 1.0 tốt nhất (neo frozen không giúp) | Sweep $\beta \in \{0.2, 0.35, 0.5, 0.65, 0.8\}$ |
| **Gram-Schmidt orthogonal split + `α(T)`** | Stage 1 | **Ours** | Tách $z_{\text{app}} \perp \tilde{z}_{\text{act}}$ ngay trên dual encoder, giữ single-matmul | **Đã train `M2`** (+1.4 mAP server so với `M1`); chưa ablation w/o Gram-Schmidt | `M2` vs `M2 w/o Gram-Schmidt` vs `M1` |
| **Asymmetric loss (`L_app` + `L_act` + `KL`)** | Stage 1 | **Ours** | Loại xung đột đạo hàm trên twins, ép tách hành động, giữ prior bằng cache | **Đã train `M2`**; chưa ablation từng thành phần | `M2` vs w/o `L_act` / w/o masking / w/o `KL` |
| **Hubness suppression (QB-Norm / DSL)** | Stage 1 | Reused | Giảm 30.18% va chạm Top-1 do hub ảnh trên test thật | **Đã code + pilot `Exp 2D`** | Không khử vs QB-Norm (stream) vs DSL (batch) |
| **Batch-quantile margin trigger** | Stage 2 | Reused | Thích nghi với margin thật sụp 4.6× so với synthetic | **Đã chạy offline trên ucc** (61.45 / 64.01 mAP ở 20 / 35%) | Fixed threshold vs batch-quantile |
| **Subspace disagreement trigger (`NEW`)** | Stage 2 | **Ours** | Bắt ca "tự tin sai" khi $z_{\text{app}}$ và $\tilde{z}_{\text{act}}$ bất đồng Top-5 | **Đã chạy offline**: router đa tín hiệu +0.9 / +1.4 mAP so với margin-only (ucc) | Margin-only vs `+ disagreement` tại **cùng budget** |
| **Collision / >64-token guard** | Stage 2 | Engineering | Bắt ca đụng Top-1 và truy vấn dài >64 token có margin thấp | **Nằm trong router đa tín hiệu**; chưa ablation riêng | Bật/tắt từng guard ở cùng budget |
| **Qwen3-VL-Reranker-2B (Top-12)** | Stage 2 | Reused | Đọc trọn vẹn caption dài & soi chéo pixel–từ trong ~5 GB VRAM | **Đã chạy full `M3`** (top-20): server 91.02 mAP (+12.9 so với `M2`) | `M2` vs `M3` theo đường cong budget 20–100% |
| **Per-source Platt scaling** | Stage 3 | Reused | Quy đổi cosine (Stage 1) và VLM logits (Stage 2) về cùng xác suất | **Đã code + test**, chưa dùng (`M3` dùng blend z-score) | Raw score fusion vs Platt-calibrated |
| **CH-SIA (entropy-weighted slack)** | Stage 3 | **Ours** | Giải va chạm 1-1 ưu tiên giữ query tự tin, thả mềm query mơ hồ | **Đã code + test + `Exp 2D`**, chưa chạy `M4` | `M3` (stream) vs Unweighted SIA vs `CH-SIA` (`M4`) |
| **Val 18.6:1 + Dual-protocol + Pareto** | Eval | Engineering | Đánh giá không rò rỉ, công bằng streaming vs batch, đo hiệu suất VRAM | Val & metrics **xong**; mới có đường cong ngân sách routing; Pareto đầy đủ chưa làm | Báo cáo xuyên suốt toàn thang `B0 → M4` |

---

## 8. Cheat sheet thuyết trình (10 câu một dòng dễ thuộc)

1. **Định vị bài toán:** ORTHO-CAS giải bài toán tìm người có hành vi bất thường Sim2Real (train 1.01M ảnh diffusion, test 36,773 ảnh CCTV thật) gọn trong **≤ 24 GB VRAM**, thay vì ensemble 29B trên A100-80GB.
2. **Vì sao baseline `B0` tụt mạnh trên PAB2026:** Cùng `SigLIP2` đóng băng đạt **76.89 mAP** trên PAB2025 (anomaly 70.33 vs normal 83.46) nhưng chỉ đạt **42.38 mAP** trên PAB2026 — do gallery lớn gấp 18.6×, caption viết lại/dài hơn 64 token và hành động bất thường là điểm yếu lớn nhất.
3. **Dữ liệu tinh gọn không rò rỉ:** Core-set **200k** cắt 80% dung lượng từ 1.01M dòng, giảm `falling` còn 4.0% nhưng giữ **100%** hành động và bối cảnh, tách `val_syn_18x` tỷ lệ 18.6:1 với **0** prompt slot trùng train.
4. **Counterfactual twins độ phủ 99.16%:** Kết hợp 25.0% cặp given từ tập train PAB2025 với cặp đào bằng embedding (`cos ≥ 0.75`, 2 lớp chống false-negative) tạo dữ liệu đối chứng hành động mà không cần gán nhãn tay.
5. **Điểm mới Stage 1 so với LightAIR:** LightAIR chỉ chiếu trực giao trên cross-encoder ~233M; ORTHO-CAS đưa **Gram-Schmidt $z_{\text{app}} \perp \tilde{z}_{\text{act}}$ + query gate $\alpha(T)$** lên **dual encoder có WiSE-FT**, vẫn tìm 36,773 ảnh bằng **một phép nhân ma trận**.
6. **Lý do có Asymmetric loss:** Che twin trong $\mathcal{L}_{\text{app}}$ để nhánh ngoại hình không bị phạt oan trên cùng một người, đẩy twin sang $\mathcal{L}_{\text{act}}$ để ép tách hành động, và dùng $\mathcal{L}_{\text{KL}}$ từ embedding cache (0 VRAM phụ) chống quên miền ảnh thật.
7. **Lý do dùng Batch-quantile + Subspace disagreement:** Margin trên test thật sụp **4.6×** so với synthetic nên ngưỡng cố định vô dụng; kết hợp phân vị lô với **Top-5 Jaccard disagreement** bắt được cả ca ngoại hình tự tin nhưng hành động sai.
8. **Rerank chọn lọc tiết kiệm chi phí:** Chỉ gửi ~30–35% truy vấn khó (Top-12) qua `Qwen3-VL-Reranker-2B` (~5 GB VRAM), đọc trọn vẹn caption >64 token (pilot 60 query sửa 42/42 lỗi).
9. **Stage 3 giải quyết lệch thang đo và va chạm công bằng:** Platt scaling quy cosine và VLM logits về cùng xác suất, sau đó `CH-SIA` dùng trọng số và slack theo entropy $\Delta_q = \Delta_0(1-\hat{H}(p_q))$ để bảo vệ query tự tin và xuất song song **Streaming-safe** lẫn **Batch-injective**.
10. **Kỷ luật khoa học & trung thực tiến độ:** Nhóm phát hiện **PAB2025 test ⊂ PAB2026 gallery** nên cấm tuyệt đối tuning trên PAB2025 test, đồng thời báo cáo trung thực: `M2` hơn `M1` (+1.4 mAP server) nhưng **ablation từng thành phần** (Gram-Schmidt, `L_act`, masking) **chưa chạy**, và neo WiSE-FT về frozen prior **không giúp** ($\beta = 1.0$ tốt nhất).

---

## 9. Tự kiểm tra trước khi bảo vệ (Self-check)

<details>
<summary><strong>Câu 1:</strong> Tại sao công thức ghép vector $e = [\sqrt{1-\beta}\,v_0,\;\sqrt{\beta(1-\alpha)}\,z_{\text{app}},\;\sqrt{\beta\alpha}\,\tilde{z}_{\text{act}}]$ phải lấy căn bậc hai, và khi encode gallery ngoại tuyến mà chưa biết câu hỏi $T$ thì xử lý $\alpha$ thế nào?</summary>

Vì mỗi khối thành phần ($v_0, z_{\text{app}}, \tilde{z}_{\text{act}}$) đã chuẩn hóa L2 về 1, dấu căn giúp $\|e\|_2 = 1$ và khi nhân tích vô hướng $\langle e_T, e_I \rangle$ hai dấu căn nhân nhau cho ra tổ hợp trọng số của 3 điểm cosine chỉ bằng **một phép matmul duy nhất** (và cho phép sweep $\beta$ không cần train lại). Khi encode 36,773 ảnh gallery trước lúc suy luận, ảnh dùng $\alpha = 0.5$ cố định còn query dùng $\alpha(T)$ riêng, nên trọng số hai nhánh là $\beta\sqrt{0.5(1-\alpha(T))}$ và $\beta\sqrt{0.5\,\alpha(T)}$ — không cần encode lại gallery cho từng query.
</details>

<details>
<summary><strong>Câu 2:</strong> Đã trực giao hóa $z_{\text{app}} \perp \tilde{z}_{\text{act}}$ bằng Gram-Schmidt rồi, tại sao vẫn phải che mặt nạ twins trong $\mathcal{L}_{\text{app}}$?</summary>

Trực giao ($\langle z_{\text{app}}, \tilde{z}_{\text{act}} \rangle = 0$) chỉ loại tương quan tuyến tính giữa hai vector, không loại bỏ **xung đột đạo hàm** trong quá trình học. Nếu không che mặt nạ twin ở $\mathcal{L}_{\text{app}}$, hàm InfoNCE sẽ phạt nhánh ngoại hình vì thấy hai ảnh của cùng một người giống nhau — vừa làm hỏng đặc trưng nhận diện người vừa đẩy gradient xung đột ngược về DoRA adapters.
</details>

<details>
<summary><strong>Câu 3:</strong> Tại sao khi ghép given PAB2025 twins lại <em>bỏ qua</em> caption guard $\cos(t_a, v_c) < \cos(t_a, v_a)$, trong khi với mined twins lại bắt buộc phải dùng?</summary>

Với **mined twins** (đào tự động bằng similarity), nếu caption gốc $t_a$ lại thích ảnh $c$ hơn ảnh $a$, rất nhiều khả năng $c$ thực chất cùng hành động với $a$ chỉ khác cách đặt tên nhãn (**false-negative** — guard này đã lọc bỏ 465,076 ca nhiễu). Ngược lại, **given PAB2025 twins** là cặp song sinh đối chứng đã biết chắc chắn khác hành động (`goal` $\leftrightarrow$ `full/wentwrong`); khi SigLIP2 đóng băng nhầm caption sang ảnh song sinh thật (2.0% trường hợp), đó chính là **hard example quý nhất** để dạy mô hình sửa sai.
</details>

<details>
<summary><strong>Câu 4:</strong> Hiện tượng hubness và con số $D=1152$, 30.18% va chạm Top-1 lấy từ đâu?</summary>

$D=1152$ là chiều vector của `google/siglip2-so400m-patch14-384` (xác nhận trong `runs/mine_cf_hf/mined/siglip2-so400m-384/report.json` và index FP16 84.72 MB). Về lý thuyết, hubness trong không gian chiều cao được chứng minh bởi Radovanović et al. (JMLR 2010) và là cơ sở của CSLS (Conneau 2018) / QB-Norm (Bogolin 2022). Về đo thực tế trên PAB2026, `runs/exp2_siglip2_audit/exp2b_real_test_report.json` ghi nhận chỉ có 1,640 ảnh Top-1 duy nhất cho 1,978 truy vấn (597 truy vấn = **30.18%** đụng Top-1 trực tiếp).
</details>

<details>
<summary><strong>Câu 5:</strong> Làm sao chứng minh trigger mới <code>Subspace disagreement</code> thực sự hiệu quả chứ không phải ăn gian nhờ gửi thêm nhiều query sang VLM?</summary>

Bắt buộc chạy ablation **tại cùng một `budget_cap` cố định** (ví dụ cùng 30% hoặc 35% tổng truy vấn): so sánh `margin-only` với `margin + subspace disagreement` ở đúng cùng số lượt gọi `Qwen3-VL-Reranker-2B`. Chỉ khi mAP/R@1 cao hơn tại cùng ngân sách tính toán thì đóng góp này mới được chứng minh.
</details>

<details>
<summary><strong>Câu 6:</strong> Tại sao trong <code>CH-SIA</code>, công thức phạt slack lại là $\Delta_q = \Delta_0(1 - \hat{H}(p_q))$ chứ không phải $\Delta_0\cdot \hat{H}(p_q)$?</summary>

Vì $\Delta_q$ là **chi phí phạt** khi bỏ ràng buộc 1-1: truy vấn **tự tin** có entropy thấp ($\hat{H} \approx 0$) nên $(1 - \hat{H}) \approx 1$ (phạt slack cao, đồng thời trọng số hối tiếc $1.5 - \hat{H}$ lớn để giữ chắc Top-1 thật). Truy vấn **mơ hồ** có entropy cao ($\hat{H} \approx 1$) nên $(1 - \hat{H}) \approx 0$, dễ dàng nhường ảnh đang tranh chấp và dịch chuyển êm ái sang ứng viên thay thế mà không làm hỏng các truy vấn tự tin.
</details>

<details>
<summary><strong>Câu 7:</strong> Tại sao không dùng PAB2025 test (có sẵn ground-truth CCTV thật) để tune $\beta, \lambda, \tau$ và fit Platt scaling cho PAB2026?</summary>

Audit CRC32 phát hiện **100% (1,978/1,978) ảnh test PAB2025 nằm byte-identical trong gallery 36,773 ảnh PAB2026**, và truy vấn PAB2026 là bản viết lại của caption PAB2025. Tune trên PAB2025 test sẽ gây **test leakage**. Nhóm chỉ dùng PAB2025 test làm chẩn đoán trên mô hình đóng băng (`B0`); mọi bước tuning và Platt calibration chạy trên `val_syn_18x` (0 slot trùng train).
</details>

<details>
<summary><strong>Câu 8:</strong> Hiện tại nhóm đã train xong mô hình nào chưa, và bước kế tiếp ngay sau đây là gì?</summary>

Trả lời thẳng: **Đã train xong `M1`, `M2` và đã chạy `M3`; `M4` chưa chạy.** Điểm PAB2026 server: `B0` 42.38 → `M1` 76.69 → `M2` 78.08 → **`M3` 91.02 mAP** (R@1 86.35). Checkpoint `M1` / `M2` công khai tại HF [`tungnguyenlam/cvaicity-models`](https://huggingface.co/tungnguyenlam/cvaicity-models), tải bằng `python scripts/hf_models.py pull m2`. Phần còn thiếu: ablation từng đóng góp của nhóm (`M2` w/o Gram-Schmidt, w/o `L_act`, w/o masking), `M4` (`CH-SIA`) cho giao thức batch, và bảng Pareto hoàn chỉnh.
</details>
