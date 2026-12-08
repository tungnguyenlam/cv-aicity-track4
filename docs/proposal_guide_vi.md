# Giải thích chi tiết Proposal ORTHO-CAS: Toàn bộ Concept, Từ khóa & Số liệu thực nghiệm

Tài liệu này đi kèm với bản proposal nộp môn học [proposal_ortho_cas.md](file:///Volumes/HP_P900/Users/tungnguyen/Programming/cv-aicity-track4/docs/proposal_ortho_cas.md), giải thích cặn kẽ mọi thuật ngữ kỹ thuật, trực giác toán học, và lý do từng thiết kế bằng tiếng Việt dễ hiểu để cả nhóm nắm vững khi viết báo cáo và thuyết trình.

---

## Phần A — Bức tranh toàn cảnh (Big Picture trong 60 giây)

### 1. Bài toán của nhóm là gì?
Hãy tưởng tượng một thành phố có camera an ninh chụp được **36.773 bức ảnh người đi bộ** (gọi là **Gallery**). Nhân viên giám sát gõ một câu mô tả bằng tiếng Anh (gọi là **Query**, tập test có **1.978 câu**), ví dụ:
> *"Một người đàn ông mặc áo khoác đen, quần jean xanh đang **trượt ngã trên vỉa hè ướt** gần cột đèn."*

Hệ thống phải xếp hạng 36.773 ảnh sao cho **đúng bức ảnh đó nằm ở vị trí số 1 (Top-1)**.

### 2. Tại sao bài toán này RẤT KHÓ? (3 cái bẫy lớn)
1. **Bẫy Sim2Real (Học trên ảnh ảo, thi trên ảnh thật):** Dữ liệu huấn luyện (~1,02 triệu ảnh PAB) là **ảnh sinh bằng AI (diffusion)**, sắc nét, sáng đẹp. Nhưng tập test là **ảnh camera ngoài đời thật** (mờ, thiếu sáng, nhiều vật che khuất). Nếu train quá kỹ vào ảnh ảo, model sẽ "học vẹt" chất liệu ảnh AI và rớt điểm thê thảm khi gặp ảnh thật.
2. **Bẫy Ngoại hình đè Hành động (Appearance-over-Action):** Trong ảnh, màu áo quần, giới tính, bối cảnh chiếm 80–90% số pixel, còn **hành động bất thường** (ngã, va đầu, trượt chân) chỉ là tư thế tinh tế của tay chân. Model tìm kiếm thông thường rất dễ nhầm *"đúng người áo đỏ nhưng đang đi bộ bình thường"* với *"người áo đỏ đang trượt ngã"*. Thực nghiệm `Exp 2A` của nhóm đo được: trong các ca đoán sai Top-1, tới **82,59%** là sai hành động và **50,89%** nhầm giữa hành động bình thường (normal) và bất thường (anomaly)!
3. **Bẫy Phần cứng (Hardware Bottleneck):** Các đội Top 1–2 trên leaderboard (UIT, Xiilab) chạy tổ hợp model khổng lồ tới **29 tỷ tham số** trên GPU A100-80GB / L40-48GB và mất gần **98.900 lượt chạy cross-encoder 8B**. Nhóm mình chỉ có **Mac mini M4 (16 GB RAM)** + **Colab T4/L4 (15–24 GB VRAM)** — không thể chạy theo kiểu "đốt GPU" đó được.

### 3. ORTHO-CAS giải quyết bằng 3 Trụ cột (3 Pillars) như thế nào?
Hãy hình dung ORTHO-CAS giống một **quy trình điều tra 3 bước thông minh**:
- **Trụ cột 1 (`WiSE-Ortho-DoRA` — Vòng lọc siêu tốc có "hai cặp mắt"):** Dùng model nhỏ gọn `SigLIP2-SO400M` (~0,88B tham số, chỉ tốn 84,72 MB cho cả 36.773 ảnh, tìm kiếm chưa tới 1 mili-giây/câu) để lọc ra Top-12 ứng viên sáng giá nhất. Điểm mới là nhóm **tách riêng không gian Ngoại hình và không gian Hành động vuông góc với nhau** để ngoại hình không "át tiếng" hành động, đồng thời chỉ học trên **150k–200k ảnh tinh tuyển (Core-Set)** thay vì 1 triệu ảnh trùng lặp.
- **Trụ cột 2 (`Uncertainty-Routed Micro-VLM` — Chỉ gọi chuyên gia khi ca khó):** Trong 1.978 câu hỏi, khoảng 65–70% câu ở Vòng 1 đã quá rõ ràng, không cần chấm lại. Chỉ **30–35% ca mập mờ / tranh chấp** mới gửi cho chuyên gia VLM nhỏ gọn `Qwen3-VL-Reranker-2B` (~5 GB VRAM) đọc kỹ **cả câu dài + nhìn trực tiếp từng ảnh Top-12** để xếp hạng lại. Cách này giảm chi phí tính toán rerank tới **~45–50 lần**.
- **Trụ cột 3 (`CH-SIA` — Trọng tài chống đụng hàng có hiệu chỉnh):** Trên ảnh thật (`Exp 2B`), có tới **30,18% câu hỏi bị chỉ chung vào đúng 1 bức ảnh Top-1**. Trụ cột 3 quy đổi điểm của Vòng 1 và Vòng 2 về cùng một thang xác suất chuẩn, rồi giải bài toán phân bổ tối ưu (Min-Cost Flow) trên CPU (<5 giây) sao cho câu nào "chắc ăn" thì giữ ảnh, câu nào "lưỡng lự" thì nhường sang ứng viên phù hợp tiếp theo.

---

## Phần B — Giải thích kĩ toàn bộ Concept & Từ khóa (Từ A → Z)

### Nhóm 1: Bài toán, Dữ liệu & Thước đo đánh giá

#### 1. `TIPR` vs `TPAS`
- **TIPR (Text-based Image Person Retrieval):** Tìm người theo mô tả văn bản truyền thống (chủ yếu mô tả áo quần, túi xách, người đang *đi bộ bình thường*).
- **TPAS (Text-based Person Anomaly Search):** Phiên bản nâng cấp khó hơn của AI City Track 4 — phải tìm đúng **cả ngoại hình lẫn hành động bất thường** (ngã, va chạm, đánh nhau, trượt chân...).
- **Vì sao cần phân biệt:** Các model TIPR cũ (IRRA, APTM, RaSa) áp thẳng sang TPAS tụt xuống còn 9,9–30,6% R@1 vì chúng chỉ nhìn quần áo, không hiểu tư thế hành động.

#### 2. `Sim2Real` (Simulation-to-Real Domain Shift)
- **Định nghĩa:** Huấn luyện trên dữ liệu tổng hợp/giả lập (Synthetic — ở đây là ảnh tạo bằng mô hình khuếch tán Diffusion) nhưng đem đi đánh giá trên ảnh thế giới thực (Real CCTV).
- **Trực giác:** Giống như học lái xe trong game 3D đồ họa đẹp rồi ra chạy ngoài đường mưa sương mù thật. Nếu model nhớ quá kỹ các đặc trưng chỉ có ở ảnh AI (ánh sáng studio, da mịn, nền sạch), nó sẽ bị **overfit miền ảo (domain overfitting)**.
- **Giải pháp của nhóm:** Đóng băng phần lớn trọng số gốc của SigLIP2 (vốn đã học hàng tỷ ảnh thật) + dùng **DoRA**, **WiSE-FT** và **KL Distillation** để "neo" kiến thức ảnh thật lại.

#### 3. `PAB Dataset` (`goal`, `wentwrong`, `full`)
- **Định nghĩa:** Bộ dữ liệu Pedestrian Anomaly Benchmark (`arXiv:2411.17776`, ICCV 2025). Trong bản Track 4 năm 2026 gồm 75 shard ảnh train (~1.016.175 dòng) chia làm 3 thư mục con:
  - `goal`: hành động bình thường mục tiêu (ví dụ: đang trượt ván).
  - `wentwrong`: khoảnh khắc xảy ra sự cố/bất thường (ví dụ: đang trượt ngã).
  - `full`: mô tả toàn cảnh hành động sự cố.
- **Phát hiện quan trọng từ `Exp 1/1B`:** Nhiều bài báo năm 2025 giả định dataset có sẵn cặp phản thực `(hard_i, hard_c)` (cùng 1 người, 2 hành động khác nhau). Nhưng khi kiểm tra JSONL thực tế của PAB2026, **không hề có cột `hard_i`/`hard_c`** — thậm chí các ảnh trùng số thứ tự giữa `goal` và `full` chỉ trùng bối cảnh (scene) đúng **3,69%**. Vì vậy nhóm phải tự đào cặp phản thực bằng embedding ảnh!

#### 4. `Recall@k (R@1, R@10, R@12)`, `mAP`, `MRR`
- **`R@k` (Recall at k):** Tỉ lệ phần trăm câu hỏi mà ảnh đáp án đúng lọt vào Top-$k$ ảnh hệ thống trả về.
  - `R@1`: Đáp án đúng đứng **hạng 1 luôn** (chỉ số gắt nhất).
  - `R@12`: Đáp án đúng có mặt trong Top-12 hay không — quyết định **trần tối đa** mà Vòng 2 (reranker) có thể cứu được! Ở `Exp 2A`, SigLIP2 zero-shot đã đạt `R@12 = 98,5%`, nghĩa là 93,3% lỗi Top-1 thực ra vẫn nằm sẵn trong Top-12 chờ được kéo lên.
- **`MRR` (Mean Reciprocal Rank):** Trung bình của $1/\text{rank}$. Nếu đáp án đứng hạng 1 được 1,0 điểm; hạng 2 được 0,5 điểm; hạng 4 được 0,25 điểm.
- **`mAP` (Mean Average Precision):** Thước đo chính của AI City Track 4. Khi mỗi câu truy vấn có đúng 1 ảnh đúng (như ở bài toán 1-to-1), `mAP` tương đương với `MRR`; khi có nhiều ảnh đúng, `mAP` đo trung bình độ chính xác tại mỗi vị trí xuất hiện ảnh đúng.

#### 5. `Streaming-Safe` vs `Batch / Injective Assignment`
- **Streaming-Safe (An toàn luồng trực tiếp):** Xử lý **từng câu hỏi độc lập** ngay khi người dùng gõ vào, không được "nhìn trộm" các câu hỏi khác trong tập test. Đây là điều kiện bắt buộc nếu triển khai ngoài đời thực.
- **Batch / Injective Assignment (Khớp đơn ánh theo lô):** Giả định biết trước toàn bộ 1.978 câu hỏi cùng lúc và biết quy luật thi đấu rằng mỗi câu hỏi thường khớp với một ảnh riêng biệt (1-1), từ đó giải bài toán ghép cặp toàn cục để tăng ~2% mAP.
- **Chiến lược của nhóm:** Công bố minh bạch **cả hai chế độ** (Streaming-Safe để chứng minh giá trị thực tiễn, và Batch-Injective để so sánh sòng phẳng với bảng xếp hạng).

#### 6. `Pareto Frontier` (Biên Pareto)
- **Định nghĩa:** Đường ranh giới gồm những phương pháp "không bị bất kỳ đối thủ nào vượt mặt ở cả hai tiêu chí cùng lúc" (ở đây là **độ chính xác mAP** vs **tài nguyên VRAM / GPU-giờ / độ trễ**).
- **Ý nghĩa cho Proposal:** Nhóm không cố đánh bại mô hình 29B trên A100-80GB bằng điểm tuyệt đối bằng mọi giá, mà tạo ra một điểm tối ưu mới trên biên Pareto: đạt ~94–97% mAP nhưng **tiết kiệm >10× VRAM và ~45–50× chi phí rerank**.

---

### Nhóm 2: Kiến trúc Tìm kiếm & Mô hình Nền

#### 7. `Dual-Encoder` (Bi-Encoder) vs `Cross-Encoder`
- **Dual-Encoder (như `SigLIP2`):** Có 2 nhánh độc lập — 1 nhánh mã hóa Ảnh thành 1 vector số, 1 nhánh mã hóa Văn bản thành 1 vector số.
  - *Ưu điểm:* Mã hóa trước toàn bộ 36.773 ảnh 1 lần duy nhất thành 1 file ma trận (`84,72 MB` FP16). Khi có câu hỏi mới, chỉ cần nhân ma trận (cosine similarity) mất **<1 ms/câu**!
  - *Nhược điểm:* Ảnh và chữ không "nhìn trực tiếp" vào từng chi tiết nhỏ của nhau khi mã hóa, nên dễ nhầm tư thế hành động tinh vi.
- **Cross-Encoder (như `Qwen3-VL-Reranker-2B`):** Ghép **cả ảnh và toàn bộ câu chữ vào chung một mạng Transformer** để từng từ trong câu hỏi "soi" trực tiếp từng vùng pixel trên ảnh (cross-attention).
  - *Ưu điểm:* Cực kỳ chính xác cho các chi tiết hành động và câu dài (`Exp 3`: sửa đúng 42/42 ca khó).
  - *Nhược điểm:* Rất chậm (`~740 ms` mỗi cặp ảnh–chữ trên M4). Nếu chạy trên toàn bộ $1.978 \times 36.773 \approx 72,7$ triệu cặp thì mất cả năm!
- **Kết hợp 2 tầng (Retrieve-then-Rerank):** Dùng Dual-Encoder lọc nhanh từ 36.773 xuống 12 ảnh, rồi chỉ đưa 12 ảnh đó cho Cross-Encoder chấm kỹ ở những ca khó.

#### 8. `SigLIP2` (`google/siglip2-so400m-patch14-384`)
- **Giải mã tên gọi:**
  - `SigLIP2`: Phiên bản thế hệ 2 của CLIP do Google phát triển, huấn luyện bằng **Sigmoid Loss** (thay vì Softmax) + captioning + self-distillation nên nắm bắt chi tiết cục bộ tốt hơn hẳn CLIP gốc.
  - `so400m`: Kiến trúc ViT "Shape-Optimized ~400 triệu tham số" cho nhánh ảnh (tổng cả ảnh + chữ ~0,88B tham số).
  - `patch14-384`: Ảnh đầu vào kích thước $384 \times 384$ pixel, cắt thành các ô vuông nhỏ $14 \times 14$ pixel (độ phân giải cao giúp nhìn rõ tay chân và tư thế ngã).
- **Lý do chọn:** Báo cáo của SMART Lab (`2610.31930`) chứng minh SigLIP2 đóng băng không cần train đã đạt **90,89% mAP / 98,60% R@10** trên PAB2026 với <4 GB VRAM — nền tảng mạnh nhất trong tầm giá phần cứng nhỏ.

#### 9. `64-Token Truncation Trap` (Cái bẫy cắt cụt ở 64 token)
- **Vấn đề:** Bộ mã hóa văn bản của `SigLIP2-SO400M-384` chỉ đọc tối đa **64 token** (~45–50 từ tiếng Anh). Mọi từ phía sau bị **cắt bỏ hoàn toàn**.
- **Thực nghiệm phát hiện (`Exp 1B` & `Exp 2A`):**
  - **31,95%** câu hỏi tập test thật (`632/1.978` câu, dài tối đa 127 token) và **33,38%** câu train vượt quá 64 token!
  - Đặc biệt trong văn phong mô tả người, câu hay kể áo quần ở đầu và **nhét hành động bất thường ở cuối câu** — nên cắt ở token 64 làm mất đúng từ khóa hành động!
  - Hậu quả đo được ở `Exp 2A`: Câu dài >64 token bị rớt **−12,49 điểm phần trăm R@1** (`81,70%` tụt xuống `69,21%`).

#### 10. `Long-Query Fusion` (`Sentence-Window Mean-Max` vs `Sliding Head-Tail` vs `Two-Chunk 50/50`)
Làm sao cho SigLIP2 đọc được câu >64 token mà **không cần train lại**? Nhóm đã thử 3 cách trong `Exp 2C` và `Exp 2B`:
- ❌ **`Two-Chunk 50/50` (`[0:64]` + `[64:128]` cộng trung bình 50/50):** Thất bại (**tụt thêm −5,19 pp R@1** trên câu dài, làm co biên độ margin trên tập test thật). *Lý do:* Mẩu đuôi `[64:128]` thường chỉ còn vài từ cụt lủn thiếu ngữ cảnh (ví dụ *"near the bench"*), khi cộng 50% trọng số nó làm loãng thông tin chính ở đoạn đầu!
- ✅ **`Sliding Head-Tail (75/25)`:** Lấy 64 token đầu (trọng số 0,75) ghép với **64 token cuối đầy đủ ngữ cảnh** (trọng số 0,25) thành 1 vector duy nhất. Tăng **+3,96 pp R@1** trên câu dài mà **không tốn thêm chút thời gian search nào**, đồng thời nới rộng margin trên tập test thật (`p50: 0,00653 → 0,00677`).
- ✅ **`Sentence-Window Score Mean-Max` (Mạnh nhất):** Tách câu dài thành các cửa sổ theo ranh giới câu ($\le 64$ token/cửa sổ), tính điểm tương đồng từng cửa sổ rồi gộp bằng $0{,}7 \times \text{mean} + 0{,}3 \times \max$. Tăng **+4,27 pp R@1** (`69,21% → 73,48%`) và nâng `R@12` lên **99,09%** mà tốn 0 giờ train!

---

### Nhóm 3: Tinh lọc Dữ liệu & Mẫu Phản thực

#### 11. `Prompt-Slot Redundancy` & `Class Skew` (Dư thừa ảnh sinh & Lệch nhãn)
- **Phát hiện ở `Exp 1B`:** Tuy 75 shard có hơn **1,016 triệu ảnh**, nhưng chúng chỉ sinh ra từ khoảng **18.295 khuôn mẫu prompt gốc** — tức mỗi kịch bản bị diffusion sinh đi sinh lại trung bình **~55,5 lần**!
- Đồng thời nhãn **`falling` (ngã)** chiếm tới **24,72% tổng toàn bộ dataset** và **39,34% số ảnh bất thường**, trong khi có hàng nghìn hành động hiếm chỉ xuất hiện 1–5 lần.

#### 12. `Action×Scene Stratified Core-Set` (Tập lõi phân tầng theo Hành động × Bối cảnh)
- **Định nghĩa:** Thay vì tải 100 GB (1 triệu ảnh) làm nghẽn ổ cứng Colab và tốn hàng ngày train toàn ảnh trùng lặp, ta chọn lọc ra một tập con nhỏ gọn (**Core-Set 150k–200k ảnh**) bằng cách chia giỏ theo từng cặp `(hành động, bối cảnh)`, giới hạn số ảnh tối đa của các lớp quá đông như `falling`, và **giữ lại 100% các lớp hiếm**.
- **Con số thực nghiệm (`Exp 2C`):** Giảm **80,32%** lượng dữ liệu (từ 1,016M xuống 200k) nhưng giữ nguyên **100,0%** số hành động độc nhất (`8.270`) và **100,0%** số tổ hợp `(hành động, bối cảnh)` (`24.288`), đồng thời kéo tỉ lệ `falling` từ `24,72%` xuống mức cân bằng `2,37%`.

#### 13. `Counterfactual Hard Negatives` & `Visual Embedding-Mined Counterfactuals`
- **Counterfactual (Mẫu phản thực / đối chứng khó):** Là bức ảnh có **ngoại hình/bối cảnh giống hệt hoặc gần giống** ảnh gốc, nhưng **hành động khác hẳn** (ví dụ: cùng người mặc áo xanh ở công viên, ảnh gốc đang *chạy*, ảnh phản thực đang *trượt ngã*).
- **Tại sao cực kỳ giá trị?** Mẫu dễ (khác cả người, khác cả cảnh) không dạy được model nhìn hành động. Chỉ khi ép model phân biệt 2 ảnh *rất giống về mặt thị giác nhưng khác hành động*, model mới học được "nhìn tư thế".
- **Visual Embedding-Mined Counterfactuals:** Vì PAB2026 không có sẵn nhãn cặp này (`Exp 1B`), nhóm dùng vector ảnh SigLIP2 đóng băng để tự tìm cho mỗi ảnh gốc một "hàng xóm gần nhất về mặt thị giác" (cosine $\ge 0{,}75$) nhưng có **nhãn hành động khác**. `Exp 2A` chứng minh **86,23%** số ảnh (`2.587/3.000`) đều tìm được cặp phản thực chất lượng cao (độ tương đồng trung bình `0,8199`).

---

### Nhóm 4: Trụ cột 1 — `WiSE-Ortho-DoRA` & Chống Hubness

#### 14. `PEFT`, `LoRA` và `DoRA` (Weight-Decomposed Low-Rank Adaptation)
- **Vấn đề khi Full Fine-tuning:** Cập nhật toàn bộ 880 triệu tham số vừa tốn quá nhiều VRAM (không vừa 24 GB) vừa dễ làm model **quên kiến thức ảnh thật** (catastrophic forgetting / Sim2Real overfitting).
- **LoRA (Low-Rank Adaptation):** Đóng băng ma trận trọng số gốc $W_0$, chỉ học thêm 2 ma trận mảnh $A, B$ có hạng thấp ($r=16$): $W = W_0 + BA$ (~1,5% tham số).
- **DoRA:** Cải tiến của LoRA, tách ma trận trọng số thành 2 thành phần: **Độ lớn (Magnitude $m$)** và **Hướng (Direction $V/\|V\|$)** rồi áp LoRA vào phần Hướng. DoRA bám sát chất lượng của full fine-tuning hơn LoRA nhưng vẫn giữ nguyên cấu trúc tri thức gốc (được đội hạng #1 Xiilab dùng với chỉ 1,7% tham số).

#### 15. `Gradient Conflict` (Xung đột đạo hàm giữa Ngoại hình và Hành động)
- **Trực giác:** Khi bạn đưa một cặp phản thực *(cùng người áo đỏ, 1 ảnh đứng, 1 ảnh ngã)* vào hàm loss contrastive thông thường:
  - Về mặt **hành động**, hàm loss ép kéo 2 ảnh ra **XA nhau**.
  - Về mặt **ngoại hình**, 2 ảnh là cùng 1 người nên lẽ ra phải ở **GẦN nhau**.
  - Kéo hai chiều ngược nhau trên cùng một không gian vector gọi là **xung đột đạo hàm (Gradient Conflict)** — làm hỏng đặc trưng nhận diện người.
- **Cách ORTHO-CAS hóa giải:** Tách làm 2 nhánh vector riêng:
  - Nhánh Ngoại hình ($z_{\text{app}}$) dùng hàm loss $\mathcal{L}_{\text{app}}$ **che (mask) bỏ cặp phản thực**, chỉ phân biệt người khác nhau.
  - Nhánh Hành động ($\tilde{z}_{\text{act}}$) dùng hàm loss $\mathcal{L}_{\text{act}}$ **chuyên biệt để đẩy cặp phản thực ra xa nhau**.

#### 16. `Gram-Schmidt Orthogonal Projection` (Chiếu trực giao Gram-Schmidt)
- **Công thức:**
  $$\tilde{z}_{\text{act}} = \operatorname{norm}\!\left(z_{\text{act}} - \frac{\langle z_{\text{act}}, z_{\text{app}} \rangle}{\|z_{\text{app}}\|_2^2 + \epsilon}\, z_{\text{app}}\right)$$
- **Trực giác hình học siêu dễ hiểu:** Hãy tưởng tượng $z_{\text{app}}$ là **trục ngang $Ox$** (đại diện toàn bộ thông tin áo quần, màu sắc, bối cảnh). Vector hành động thô $z_{\text{act}}$ ban đầu bị nghiêng — tức là nó vẫn bị "dính" bóng của ngoại hình lên trục $Ox$. Phép trừ Gram-Schmidt **cắt phăng hoàn toàn phần bóng chiếu lên trục $Ox$**, chỉ giữ lại thành phần **vuông góc 90° ($Oy$)** — đảm bảo 100% thông tin trong $\tilde{z}_{\text{act}}$ là thông tin hành động thuần túy, không bị ngoại hình lấn át!

#### 17. `WiSE-FT` (Weight-Space / Residual Prior Gating $\beta$) & `KL Distillation` ($\mathcal{L}_{\text{KL}}$)
- **WiSE-FT (Robust Fine-Tuning):** Kỹ thuật pha trộn giữa mô hình gốc đóng băng ($v_0$, mạnh ở ảnh thật ngoài đời) và phần học thêm (mạnh ở hành động PAB) bằng hệ số $\beta$:
  $$e = \left[\sqrt{1-\beta}\,v_0,\;\sqrt{\beta(1-\alpha)}\,z_{\text{app}},\;\sqrt{\beta\alpha}\,\tilde{z}_{\text{act}}\right]$$
  Nhờ viết dưới dạng ghép nối vector (concatenation), khi tìm kiếm ta **vẫn chỉ cần đúng 1 phép nhân ma trận FP16 duy nhất**!
- **$\mathcal{L}_{\text{KL}}$ (KL-Divergence Distillation):** Phạt model đang train nếu phân bố xác suất của nó lệch quá xa so với SigLIP2 gốc — giống như "dây bảo hiểm" chống overfit vào ảnh diffusion.

#### 18. `Hubness`, `Top-1 Collision` và `QB-Norm / Dual-Softmax`
- **Hubness (Hiện tượng "ảnh nam châm"):** Trong không gian vector chiều cao (1152 chiều), có một số bức ảnh "trung tính/nổi bật" đứng ở vị trí trung tâm nên cứ câu hỏi nào hơi chung chung là đều hút về ảnh đó.
- **Bằng chứng chấn động từ `Exp 2B` trên tập test thật:** Có **1.978 câu hỏi**, nhưng chỉ có **1.640 ảnh Top-1 khác nhau**! Tới **597 câu hỏi (30,18%)** bị đụng hàng đúng cùng 1 ảnh Top-1, và **951 câu (48,08%)** có ảnh Top-1 nằm trong Top-2 của câu khác.
- **`QB-Norm` (Querybank Normalization) & `Dual-Softmax`:** Thay vì chỉ hỏi *"Ảnh này có giống câu hỏi của tôi không?"*, ta hỏi thêm *"Ảnh này có hay bị giống với MỌI câu hỏi khác không?"* (chuẩn hóa theo cột ảnh bằng tập câu hỏi tham chiếu Querybank hoặc Softmax 2 chiều). Ảnh "nam châm" bị hạ điểm tự động, giúp các ảnh đúng thật sự trồi lên — đặc biệt `QB-Norm` chạy được cả ở chế độ **Streaming-Safe**!

---

### Nhóm 5: Trụ cột 2 — Định tuyến Bất định & Micro-VLM Reranking

#### 19. `Top-1 / Top-2 Margin` & `Real-Domain Margin Collapse`
- **Margin ($m_q = s_1 - s_2$):** Hiệu số điểm tương đồng giữa ảnh đứng hạng 1 và ảnh đứng hạng 2.
  - $m_q$ **lớn** $\rightarrow$ Ảnh hạng 1 bỏ xa phần còn lại $\rightarrow$ Model rất tự tin (ở `Exp 2A`, nhóm top 20% margin cao nhất đạt **99,5% R@1**!).
  - $m_q$ **nhỏ** $\rightarrow$ Hai ảnh sát nút nhau $\rightarrow$ Model đang phân vân (nhóm bottom 20% margin chỉ đạt **34,5% R@1**).
- **Real-Domain Margin Collapse (Sụp đổ biên độ margin trên ảnh thật — phát hiện mới từ `Exp 2B`):**
  - Trên ảnh ảo 3k (`Exp 2A`), trung vị margin `p50 = 0,03003`.
  - Trên ảnh thật 36,7k (`Exp 2B`), trung vị margin tụt xuống chỉ còn `p50 = 0,00653` — **hẹp hơn tới 4,6 lần** (do ảnh thật đông gấp 12 lần và nhiễu miền thực)!
  - **Hệ quả:** Nếu ai lấy ngưỡng cố định từ tập ảo (ví dụ `m < 0,018`) đem áp sang tập test thật thì gần như 80–90% câu hỏi sẽ bị kích hoạt rerank, vỡ ngân sách tính toán!

#### 20. `Batch-Quantile Uncertainty Routing` & `Subspace Disagreement`
- **Batch-Quantile Routing:** Thay vì dùng ngưỡng số tuyệt đối, ta định tuyến theo **phân vị (quantile)** — luôn chọn đúng **bottom 30–35%** câu có margin thấp nhất (ở `Exp 2A`, bottom 35% bắt trúng tới **81,7%** tổng số lỗi R@1). Cách này miễn nhiễm hoàn toàn với sự co giãn thang điểm Sim2Real!
- **Subspace Disagreement (Bất đồng giữa 2 không gian con — tín hiệu mới của nhóm):** Nếu nhánh Ngoại hình ($z_{\text{app}}$) chọn Top-5 là một nhóm ảnh, nhưng nhánh Hành động trực giao ($\tilde{z}_{\text{act}}$) lại chọn Top-5 là nhóm ảnh khác $\rightarrow$ dấu hiệu rõ ràng đang có xung đột ngoại hình vs hành động $\rightarrow$ gửi ngay lên Vòng 2!

#### 21. `Qwen3-VL-Reranker-2B` vs `Pairwise Visual Duel`
- **`Qwen3-VL-Reranker-2B`:** Mô hình đa phương thức (Vision-Language Model) cỡ nhỏ chỉ **2 tỷ tham số** (~5 GB VRAM ở BF16) được huấn luyện chuyên dụng cho tác vụ xếp hạng lại (reranking), đọc được cả ảnh lẫn câu truy vấn dài hàng trăm token (giải quyết triệt để lỗi cắt cụt 64 token).
  - *Kết quả `Exp 3`:* Trên 60 ca khó bị định tuyến, `Qwen3-VL-Reranker-2B` sửa đúng **42/42 ca sai mà không làm hỏng 1 ca đúng nào** (`R@1: 30,0% → 100,0%`, xóa sạch khoảng cách câu dài `34,48% → 100,0%`). *(Lưu ý trung thực: 100% là cận trên trên tập proxy 3k ảnh ảo, chưa phải điểm tập thật, nhưng chứng minh sức mạnh sửa lỗi hành động & câu dài cực tốt).*
- **`Pairwise Visual Duel` (Đấu tay đôi 2 ảnh cạnh nhau):** Ban đầu nhóm dự tính lấy Top-2 sau Reranker ghép 2 ảnh cạnh nhau rồi hỏi `Qwen3-VL-2B-Instruct` chọn `"A"` hay `"B"` (học theo ý tưởng ActPair dùng model 9B).
  - *Vì sao `Exp 3` quyết định BỎ chạy đại trà?* Ở cỡ nhỏ 2B, model Instruct yếu hơn model chuyên dụng Reranker-2B: chạy đấu tay đôi không điều kiện làm tụt điểm từ `100,0%` xuống `93,33%` mà còn tốn thêm ~2 giây/câu! Nhờ làm thí nghiệm sớm, nhóm đã loại bỏ bước thừa và làm kiến trúc gọn, nhanh, chính xác hơn.

---

### Nhóm 6: Trụ cột 3 — Hiệu chỉnh & Phân bổ Tối ưu (`CH-SIA`)

#### 22. `Distractor-Matched Synthetic Validation` (Tập kiểm định khớp tỉ lệ nhiễu 18,6:1)
- **Vấn đề:** Tập test thật có **36.773 ảnh / 1.978 câu = 18,6 ảnh trên mỗi câu hỏi** (cứ 1 ảnh đúng thì có ~17,6 ảnh nhiễu xung quanh). Nếu ta tạo tập validation nhỏ 1:1 hoặc 3:1 (như `Exp 2A`), margin và mức độ đụng hàng sẽ sai lệch rất lớn so với tập thật.
- **Giải pháp:** Tạo tập validation hoàn toàn từ dữ liệu tổng hợp (không rò rỉ dữ liệu test — zero leakage) nhưng giữ đúng tỉ lệ **18,6 ảnh / 1 câu hỏi** để tune trọng số và bộ hiệu chỉnh chính xác.

#### 23. `Calibration` & `Platt Scaling` (Hiệu chỉnh thang điểm)
- **Vấn đề:** Sau Vòng 2, 65% câu hỏi (không rerank) đang mang điểm **Cosine Similarity của SigLIP2** (ví dụ `0,14` – `0,21`), còn 35% câu hỏi (có rerank) lại mang **Logit của Qwen3-VL-Reranker-2B** (ví dụ `-2,5` đến `+4,8`). Hai đơn vị này giống như **độ C và độ F** — không thể đem đi so sánh trực tiếp trong bài toán ghép cặp toàn cục!
- **Platt Scaling:** Dùng hàm sigmoid hồi quy logistic $p = \sigma(a \cdot s + b)$ học riêng tham số $(a, b)$ cho từng nguồn điểm trên tập validation để quy đổi mọi điểm về chung một thang **xác suất đúng thực tế $p \in [0, 1]$**.

#### 24. `Shannon Entropy` ($\hat{H}(p_q)$) & `CH-SIA` (Calibrated Hierarchical Soft-Injective Assignment)
- **Min-Cost Flow (Luồng chi phí cực tiểu):** Bài toán tối ưu tổ hợp kinh điển để gán câu hỏi vào ảnh sao cho tổng xác suất đúng lớn nhất mà hạn chế 2 câu hỏi tranh nhau 1 ảnh.
- **Soft-Injective với phạt Slack động $\Delta_q = \Delta_0(1 - \hat{H}(p_q))$:**
  - Nếu ép cứng 100% không cho trùng ảnh (Hard Injective), một câu bị lỗi có thể gây "hiệu ứng domino" đẩy sai hàng loạt câu khác. Do đó ta cho phép trùng nếu cần, nhưng phải trả một mức "phí phạt" (slack penalty $\Delta_q$).
  - **Entropy chuẩn hóa $\hat{H}(p_q) \in [0, 1]$** đo độ "bối rối" của câu hỏi $q$ trên Top-12 ứng viên:
    - Câu rất chắc chắn ($\hat{H} \approx 0$) $\rightarrow$ phí phạt $\Delta_q \approx \Delta_0$ (rất đắt) $\rightarrow$ **ưu tiên giữ ảnh Top-1 cho câu này**.
    - Câu đang phân vân ($\hat{H} \approx 1$) $\rightarrow$ phí phạt $\Delta_q \approx 0$ (rất rẻ) $\rightarrow$ **sẵn sàng nhường ảnh đó và nhận ứng viên phù hợp tiếp theo**.
  - Toàn bộ bài toán chỉ có $1.978$ câu $\times$ Top-12 cạnh, giải trên **CPU Mac mini mất chưa tới 5 giây**!

---

### Nhóm 7: Thuật ngữ Phần cứng & Precision (Để bảo vệ tính khả thi)

| Thuật ngữ | Giải thích ngắn gọn | Ứng dụng thực tế của nhóm |
| :--- | :--- | :--- |
| **`VRAM`** | Bộ nhớ nằm trên card đồ họa (GPU). Nếu model + batch vượt VRAM sẽ bị lỗi `CUDA OOM` (Out of Memory). | Toàn bộ ORTHO-CAS thiết kế dưới **≤24 GB VRAM** (vừa Colab L4; inference/index vừa cả Colab Free T4 15 GB). |
| **`FP16` vs `BF16`** | Số thực 16-bit tiết kiệm 1/2 VRAM so với FP32. **FP16** (Tesla T4) có dải số nhỏ dễ tràn `NaN` khi train VLM; **BF16** (Colab L4, Apple M4) có dải số rộng như FP32 nên train ổn định, `0 NaN`. | Dùng **T4 FP16** cho encoding/inference SigLIP2 (`Exp 2B`: 0 NaN); dùng **L4 BF16** cho train `WiSE-Ortho-DoRA` và chạy `Qwen3-VL-Reranker-2B`. |
| **`INT4 / NF4`** | Lượng tử hóa trọng số xuống 4-bit để giảm ~4× dung lượng VRAM (ví dụ Qwen 2B chỉ còn ~3 GB). | Phương án dự phòng chạy Reranker-2B ngay cả trên GPU 15 GB T4. |
| **`Gradient Accumulation`** | Cộng dồn đạo hàm qua nhiều mini-batch nhỏ trước khi cập nhật trọng số 1 lần. | Trong contrastive learning cần batch lớn (ví dụ 128) để có nhiều mẫu âm; thay vì nhét 128 ảnh cùng lúc gây OOM, ta chạy micro-batch 16 × 8 bước tích lũy. |
| **`Swap` (RAM ảo)** | Khi máy tính (Mac mini 16 GB) hết RAM phải mượn ổ cứng SSD làm RAM, làm máy chậm đi 10–50 lần. | Mọi script chạy local đều giới hạn `bs=16` và giải phóng vision tower khi không dùng (`Exp 2C` đo được đỉnh chỉ `2,75 GB RAM`, **0 swap**). |

---

## Phần C — 5 Câu hỏi phản biện Giảng viên hay hỏi & Cách trả lời chuẩn

1. **Hỏi:** *"Tại sao nhóm chỉ train trên 200k ảnh (20% dữ liệu) mà không train trên toàn bộ 1 triệu ảnh?"*  
   **Đáp:** `Exp 1B` và `Exp 2C` chứng minh 1,016 triệu ảnh thực chất chỉ sinh đi sinh lại từ ~18.295 prompt gốc (~55,5 bản sao/prompt), và riêng nhãn `falling` chiếm tới 24,72%. Core-Set 200k phân tầng theo `Action×Scene` cắt giảm 80,32% dữ liệu nhưng **giữ nguyên 100% cả 8.270 hành động và 24.288 tổ hợp hành động×bối cảnh**, đồng thời giảm `falling` xuống 2,37% — vừa tránh overfit miền diffusion, vừa gọn khít đĩa NVMe và ngân sách GPU ≤24 GB.

2. **Hỏi:** *"Dữ liệu PAB2026 không có nhãn cặp phản thực `(hard_i, hard_c)`, vậy nhánh trực giao hành động học từ đâu?"*  
   **Đáp:** Nhóm phát hiện đúng lỗ hổng này ở `Exp 1B` (cặp trùng chỉ số `goal`↔`full` chỉ trùng cảnh 3,69%). Vì vậy nhóm chuyển sang **đào cặp phản thực trực tiếp trong không gian vector ảnh SigLIP2 đóng băng**: `Exp 2A` xác nhận 86,23% số ảnh đều có một ảnh "hàng xóm thị giác" (cosine $\ge 0{,}75$) nhưng khác hành động.

3. **Hỏi:** *"Đặt ngưỡng margin để định tuyến lên Vòng 2 có bị hỏng khi chuyển từ ảnh ảo sang ảnh thật không?"*  
   **Đáp:** Có — và nhóm đã đo chính xác hiện tượng này ở `Exp 2B`: margin trên 36.773 ảnh thật hẹp hơn **4,6 lần** so với ảnh ảo (`p50=0,00653` vs `0,03003`). Chính vì phát hiện đó, ORTHO-CAS **không dùng ngưỡng cố định** mà dùng **Batch-Quantile Routing** (chọn bottom 30–35% phân vị) kết hợp tín hiệu bất đồng 2 không gian con và cờ đụng hàng Top-1.

4. **Hỏi:** *"Tại sao nhóm dùng `Qwen3-VL-Reranker-2B` mà bỏ bước đấu tay đôi `Visual Duel` như bài báo ActPair?"*  
   **Đáp:** ActPair dùng model lớn `Qwen3.5-9B` (~40 GB VRAM). Ở quy mô 2B vừa với phần cứng ≤24 GB, `Exp 3` kiểm chứng trực tiếp rằng `Qwen3-VL-Reranker-2B` đạt 42/42 ca sửa đúng (0 ca làm hỏng), trong khi chạy thêm `Qwen3-VL-2B-Instruct` đấu tay đôi không điều kiện lại làm tụt từ 100% xuống 93,33% và tăng gấp đôi độ trễ. Loại bỏ bước thừa giúp kiến trúc tối ưu hơn về cả tốc độ lẫn độ chính xác.

5. **Hỏi:** *"Dùng giải thuật khớp toàn cục `CH-SIA` có phải đang gian lận trên tập test (không chạy được ngoài thực tế) không?"*  
   **Đáp:** Đây là hạn chế cố hữu của các đội Top 1–2 trên leaderboard. Để vừa công bằng khoa học vừa so sánh được với leaderboard, nhóm báo cáo **song song 2 giao thức (Dual-Protocol)**: chế độ **Streaming-Safe** (chỉ dùng QB-Norm + Reranker-2B, hoàn toàn độc lập từng câu hỏi cho triển khai thực tế) và chế độ **Batch-Injective** (`CH-SIA`, giải bài toán 30,18% đụng hàng trên tập test chuẩn).
