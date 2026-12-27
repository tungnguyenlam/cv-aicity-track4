# Ghi chú thiết kế: thuật toán, kiến trúc và kết quả theo từng branch

Bài toán: AI City Challenge 2026 Track 4. Cho một câu mô tả người, tìm đúng ảnh của người đó trong 36.773 ảnh camera. Dữ liệu train là ảnh tổng hợp, dữ liệu test là ảnh thật.

Cập nhật lần cuối: 2026-12-27. Mỗi con số đều có trong `WORKLOG.md`, `results/` của branch tương ứng, hoặc tính lại được bằng `thinking/evidence.py` ([mục 11](#11-nguồn-số-liệu-và-cách-cập-nhật-file-này)).

## 1. Bức tranh tổng thể

```mermaid
flowchart LR
  Q["Caption"] --> S1["Bước 1: Lấy danh sách ngắn, 50 ảnh"]
  G["36.773 ảnh"] --> S1
  S1 --> S2["Bước 2: Reranker chấm từng cặp caption và ảnh"]
  S2 --> S3["Bước 3: Trộn điểm"]
  S3 --> S4["Bước 4: Gán ảnh, mỗi ảnh cho tối đa một caption"]
  S4 --> R["10 ảnh đầu cho mỗi caption"]
```

**Sáu kết luận chính**

1. Bản tốt nhất là **M5, 96,17 mAP**, nằm ở branch `feat/m5-hybrid-8b-sinkhorn`. `main` hiện dừng ở 93,80.
2. Bài toán khó ở **các cặp ảnh cắt từ cùng một video**: cùng người, cùng cảnh, khác hành động. Mỗi caption có đúng một ảnh gây nhầm loại này ([mục 3](#3-vì-sao-m5-tốt-lập-luận-từ-dữ-liệu)).
3. M5 tốt vì mỗi bước trả lời một đặc điểm của dữ liệu. Rõ nhất là bước gán ảnh: hai caption của một cặp sửa lỗi cho nhau, tỉ lệ đúng tăng từ 90,6% lên 95,5% trên `ucc`.
4. Ba bước tăng nhiều nhất là fine-tune SigLIP2 (42,38 → 76,69), thêm reranker 2B (78,08 → 91,02), và chuyển sang M5 với các model 8B (93,80 → 96,17).
5. Tập kiểm chứng `ucc` đã đoán sai chiều hai lần. Một lý do có khả năng là số ảnh cùng video không giống PAB2026.
6. Ba hướng tiếp theo, theo thứ tự nên làm: cho reranker xem ảnh gốc, sửa tập kiểm chứng, so sánh trực tiếp hai ảnh ([mục 8](#8-ba-hướng-đề-xuất)).

### Bảng điểm trên server PAB2026

| Tên | Thay đổi so với dòng làm gốc | mAP | R@1 | R@5 | R@10 | Branch có code |
|---|---|---|---|---|---|---|
| B0 | SigLIP2 giữ nguyên | 42,38 | 30,84 | 57,79 | 66,73 | `main` |
| M1 | B0 + fine-tune bằng DoRA | 76,69 | 65,72 | 90,85 | 94,24 | `main` |
| M2 | M1 + hai đầu ngoại hình / hành động | 78,08 | 67,34 | 91,35 | 94,79 | `main` |
| M3 K20 | M2 + reranker 2B trên top-20 | 91,02 | 86,35 | 96,41 | 97,07 | `main` |
| M4 K20 | M3 + gán ảnh CH-SIA | 92,60 | 89,33 | 96,51 | 97,07 | `main` |
| M4 K50 | M4 K20, chấm top-50 thay vì top-20 | 93,01 | 89,48 | 97,37 | 97,98 | `main` |
| M4 zoom K50 | M4 K50 + chấm lại top-10 trên ảnh phóng to | 93,80 | 90,85 | 97,32 | 97,98 | `main` |
| M3 SFT K20 | M3 K20, thay bằng reranker 2B đã fine-tune | 89,61 | 84,23 | – | – | `main` |
| M4 SFT K20 | M4 K20, thay bằng reranker 2B đã fine-tune | 91,54 | 87,71 | – | – | `main` |
| M4 SFT K50 | M4 K50, thay bằng reranker 2B đã fine-tune | 92,08 | 88,22 | 96,61 | 97,62 | `main` |
| **M5** | Danh sách ngắn lai + reranker 8B + 2B + giá ảnh | **96,17** | **93,88** | 98,89 | 99,44 | `feat/m5-hybrid-8b-sinkhorn` |
| M6 | M5 + xem lại 40% caption khó, bỏ bước 2B | 96,02 | 93,23 | 99,39 | 99,49 | `feat/m5-hybrid-8b-sinkhorn` |

"–" nghĩa là nhật ký chỉ ghi "không đổi", không ghi con số.

### Bản đồ branch

```mermaid
flowchart LR
  A["docs/report-v1.3 (8c40eb4)"] --> B["Điểm rẽ (bec7349)"]
  B --> C["main và reranker-sft (18fc5b7)"]
  B --> D["feat/m5-hybrid-8b-sinkhorn (74aaad0)"]
  D --> E["feat/m5-zoom (749f8ed)"]
```

| Branch | Nội dung | Trạng thái |
|---|---|---|
| `main` | B0 → M4 zoom, các thử nghiệm reranker | Tốt nhất 93,80. Phần chấm sâu hơn (mục 4.7) chưa chạy |
| `reranker-sft` | Trùng hoàn toàn với `main` (cùng commit). Là nơi phát triển phần fine-tune, zoom, caption | Đã gộp vào `main` |
| `docs/report-v1.3` | Báo cáo tiến độ v1.3 | Đã gộp vào `main`, không có thuật toán riêng |
| `feat/m5-hybrid-8b-sinkhorn` | M5 và M6 | Tốt nhất 96,17. Chưa gộp vào `main` |
| `feat/m5-zoom` | M5 + ảnh phóng to cho mọi caption | Có code, **chưa chạy** trên dữ liệu thật |

## 2. Quy ước chung

| Ký hiệu | Nghĩa | Tên trong code |
|---|---|---|
| $i$, $j$ | caption thứ $i$, ảnh thứ $j$ | |
| $K$ | số ảnh trong danh sách ngắn | `k` |
| $z(\cdot)$ | chuẩn hoá về trung bình 0, độ lệch chuẩn 1, tính riêng cho từng caption | `_z` |
| $s_{ij}$ | điểm của cặp caption $i$, ảnh $j$ | |
| $r_{ij}$ | điểm reranker, bằng logit "yes" trừ logit "no" | `logit` |
| $w$ | trọng số của reranker khi trộn với điểm bước 1 | `w` |
| $\pi_j \ge 0$ | "giá" của ảnh $j$ (M5) | `lam` trong `price_rank.py` |
| $T$ | nhiệt độ ở bước gán ảnh, bằng 0,3 | `temp` |
| $\tau$ | nhiệt độ trong các hàm mất mát | `tau`, `temp` |
| $\mu$ | trọng số của ảnh thường khi trộn với ảnh phóng to | `lam` trong `person_zoom.py` |
| $\beta$, $\alpha_i$ | trọng số trộn trong M2 | `beta`, `alpha` |
| $m_1$, $m_2$ | độ chênh điểm giữa ảnh đúng và ảnh cùng video, của hai caption trong một cặp | `margin` trong `evidence.py` |

**Chỉ số.** Mỗi caption có đúng một ảnh đúng. Nếu ảnh đó đứng hạng $k$ thì điểm của caption là $1/k$, và mAP là trung bình của $1/k$. R@k là tỉ lệ caption có ảnh đúng trong $k$ hạng đầu.

**Các tập kiểm chứng**

| Tên | Là gì | Điểm yếu |
|---|---|---|
| `val_syn_18x` | 1.000 caption, 18.600 ảnh tổng hợp | Gần bão hoà từ M3 (trên 97 mAP) |
| `ucc` | Ảnh camera thật từ PAB2025. Thường dùng 1.500 caption đầu, chọn tham số trên nửa A, báo cáo trên nửa B | Mỗi video có 5 frame gần giống nhau; 72,0% ảnh có bản gần trùng, so với 1,6% ở PAB2026 |
| `ucc` mức video | Coi mọi frame của đúng video là đúng | Bỏ qua lỗi chọn nhầm frame |
| `ucc-1f` | Mỗi video chỉ giữ 1 frame, lặp cho cả 5 frame rồi lấy trung bình | Xếp đúng thứ tự M2 < M4 < M5, nhưng xếp sai M6 |
| `ucc-2f` | Mỗi video giữ 2 frame ít giống nhau nhất, làm hai lượt (mục 8.2) | Mới, chưa kiểm tra với M6 |
| `ucc@s` | 764 video mới, caption được viết lại theo nhiều văn phong | Xếp sai M6 |

Ký hiệu `[a, b]` là khoảng tin cậy 95%. Khoảng này chứa 0 nghĩa là mức thay đổi có thể chỉ là nhiễu.

## 3. Vì sao M5 tốt: lập luận từ dữ liệu

Một giải pháp tốt khi mỗi thành phần trả lời đúng một đặc điểm của dữ liệu. Mục này đi từ cách dữ liệu được tạo ra, suy ra bài toán khó ở đâu, rồi mới tới từng bước của M5.

Mục này tách ba loại phát biểu: **sự kiện** (đọc được từ bài báo hoặc đo được), **mô hình** (giả định toán học) và **giả thuyết** (chưa kiểm chứng).

### 3.1 Ảnh test được tạo ra như thế nào

Theo bài báo gốc của bộ dữ liệu (Yang và cộng sự, ICCV 2025):

1. Lấy video đời thường từ bộ OOPS!. Mỗi video có mốc thời gian lúc sự cố bắt đầu.
2. Cắt **một ảnh trước** mốc (bình thường) và **một ảnh sau** mốc (bất thường).
3. Bỏ các cặp quá giống nhau (cosine trên 0,95), kiểm tra thủ công, còn **989 cặp, tức 1.978 ảnh**.
4. Qwen2-VL viết caption, người sửa lại.

Bản 2026 thêm 34.795 ảnh gây nhiễu, và caption được viết lại theo 11 kiểu.

```text
video 17:   [đang trượt ván]  ----mốc sự cố---->  [ngã khỏi ván]
                  ^                                     ^
             caption A                             caption B
   Cùng người, cùng quần áo, cùng công viên. Chỉ khác hành động.
```

**Hệ quả quan trọng nhất:** mỗi caption có đúng một ảnh gây nhầm rất mạnh, tạm gọi là **ảnh cùng video**. Ảnh đó lại chính là đáp án của một caption khác.

Dấu vết này hiện rõ trong kết quả của M5 (đo không dùng nhãn, chỉ để chẩn đoán):

| Phép đo trên PAB2026 | Kết quả | Mức ngẫu nhiên |
|---|---|---|
| Ảnh hạng 2 là đáp án mà M5 chọn cho caption khác | 60,4% | 5,4% |
| Số cặp caption chọn chéo ảnh của nhau | 437 cặp | |
| Hai ảnh trong cặp đó có cùng kích thước khung hình | 97% | 22% |

### 3.2 Từ đặc điểm dữ liệu đến từng bước

| Đặc điểm dữ liệu | Hệ quả | Bước của M5 |
|---|---|---|
| 36.773 ảnh, chỉ 1 ảnh đúng | Không thể đọc kỹ mọi ảnh: 72,7 triệu cặp | Danh sách ngắn 50 ảnh: 98.900 cặp, tức 0,14% |
| Đa số ảnh nhiễu không giống ảnh đúng (1,6% có bản gần trùng) | Lọc thô là đủ, miễn đừng bỏ sót ảnh đúng | Trộn hai model để giảm bỏ sót |
| Caption dài (trung vị 47 từ), tả nhiều chi tiết | Nén ảnh thành một vector sẽ mất chi tiết | Reranker đọc caption và ảnh cùng lúc |
| Train là ảnh tổng hợp, test là ảnh thật | Học thêm trên ảnh tổng hợp dễ lệch | Dùng model 8B giữ nguyên |
| Mỗi caption có một ảnh cùng video | Hai ảnh giống nhau gần hết, điểm sát nhau | Cộng thêm reranker 2B để giảm nhiễu (lợi ích chưa chứng minh được) |
| Ảnh cùng video là đáp án của caption khác | Hai caption có thể sửa lỗi cho nhau | Gán mỗi ảnh cho tối đa một caption |

### 3.3 Danh sách ngắn: hai model hiếm khi cùng bỏ sót

Bước này chỉ có một nhiệm vụ: ảnh đúng phải lọt vào top-50. Thứ tự bên trong chưa quan trọng.

| `ucc`, 5.320 caption | Tỉ lệ bỏ sót ảnh đúng |
|---|---|
| M2 | 4,02% |
| Qwen3-VL-Embedding-8B | 3,40% |
| Cả hai cùng bỏ sót | 0,83% |
| Trộn 0,6 / 0,4 | 1,26% |

*Đọc bảng:* nếu lỗi của hai model độc lập, cả hai cùng sai chỉ 0,14%. Thực tế là 0,83%, nên lỗi có liên quan nhưng khác nhau đủ nhiều. M2 học từ dữ liệu của bài toán, Qwen học từ dữ liệu ảnh thật rất rộng.

### 3.4 Vì sao dùng model lớn giữ nguyên thay vì fine-tune

Fine-tune kéo model về phía dữ liệu train. Ở đây dữ liệu train là ảnh tổng hợp, còn test là ảnh thật. Ba kết quả đo trên **server** đều cùng chiều:

| Nguồn | Thử nghiệm | Thay đổi mAP |
|---|---|---|
| Team | Fine-tune reranker 2B (M4 K50) | −0,93 |
| SMART Lab (hạng 8) | LoRA cho reranker 8B, so với giữ nguyên | −0,23 |
| SMART Lab | Đào thêm mẫu âm khó cùng nhân vật, cho model embedding | −3,36 |

**Phản ví dụ:** đội hạng 1 (Xiilab) vẫn có lợi khi fine-tune, nhưng chỉ cho bản đó trọng số 0,2. M1 và M2 cũng tăng rất mạnh nhờ fine-tune, vì SigLIP2 gốc quá yếu ở bài toán này (42,38 mAP).

### 3.5 Vì sao gán ảnh hiệu quả: hai caption sửa lỗi cho nhau

Đây là phần khớp với dữ liệu nhất của M4 và M5.

**Trực giác.** Hai người đi nhận hai chiếc áo khoác gần giống nhau. Một người phân vân, người kia chắc chắn áo của mình là chiếc bên trái. Vậy người phân vân lấy chiếc còn lại. *Điểm khớp:* mỗi áo chỉ có một chủ. *Giới hạn:* cách này vô ích nếu cả hai cùng nhầm.

**Ví dụ số.** Caption 1 có đáp án $a$, caption 2 có đáp án $b$. Gọi độ chênh điểm giữa ảnh đúng và ảnh cùng video là:

$$m_1 = s_{1a} - s_{1b}, \qquad m_2 = s_{2b} - s_{2a}$$

Giả sử $m_1 = -0{,}3$ và $m_2 = +1{,}2$. Xếp hạng riêng thì caption 1 sai. Xét chung, cách ghép đúng có tổng điểm cao hơn cách ghép sai một lượng:

$$(s_{1a} + s_{2b}) - (s_{1b} + s_{2a}) = m_1 + m_2 = 0{,}9 > 0$$

Vậy cả hai cùng đúng.

**Mô hình.** Giả sử $m_1, m_2$ có phân phối chuẩn, cùng trung bình $\mu_m > 0$, cùng độ lệch chuẩn $\sigma_m$, tương quan $\rho$. Khi đó:

$$P_{\text{riêng}} = \Phi\left(\frac{\mu_m}{\sigma_m}\right), \qquad P_{\text{chung}} = \Phi\left(\frac{\mu_m}{\sigma_m}\sqrt{\frac{2}{1+\rho}}\right)$$

Lý do: tổng $m_1 + m_2$ có trung bình $2\mu_m$ và phương sai $2\sigma_m^2(1+\rho)$. $\Phi$ là hàm phân phối chuẩn tích luỹ.

*Kiểm tra:* nếu $\rho = 1$, hai caption luôn sai cùng lúc và gán ảnh không giúp gì. Nếu $\rho = 0$, tỉ số tín hiệu trên nhiễu tăng $\sqrt{2}$ lần.

**Đo trên `ucc`** (424 cặp ảnh cùng video, điểm reranker 8B): $\rho = 0{,}44$.

| | Đúng |
|---|---|
| Mỗi caption tự quyết | 90,6% |
| Hai caption quyết chung | **95,5%** |
| Mô hình dự đoán | 93,9% |

Lỗi giảm khoảng một nửa. Lợi ích này cũng lớn dần theo số ảnh cùng video, đúng như lập luận:

| Số ảnh cùng video của mỗi caption trong `ucc` | 0 | 1 (giống PAB) | 4 |
|---|---|---|---|
| Lợi ích của bước gán (mAP) | +0,55 [+0,22, +0,92] | +2,21 [+1,53, +2,95] | +4,20 [+3,23, +5,23] |

Trên server, bước này đưa M3 lên M4 thêm 1,58 mAP.

**Giới hạn**

- Cần có đủ cả hai caption cùng lúc. Trong hệ thống thật, truy vấn đến từng cái một.
- Lợi ích đến từ cấu trúc của tập test. Bộ dữ liệu không có cặp ảnh như vậy sẽ hưởng lợi ít hơn nhiều.
- Luật thi cấm điều chỉnh hậu xử lý dựa trên output của tập test. Cần hỏi ban tổ chức xem bước này có vi phạm không.

### 3.6 Ba chỗ M5 chưa khớp với dữ liệu

Đây là nguồn của các đề xuất ở [mục 8](#8-ba-hướng-đề-xuất).

**(a) Ảnh bị thu nhỏ đúng lúc cần nhìn kỹ.** Reranker Qwen được huấn luyện với tối đa 1.280 token ảnh. Chúng ta giới hạn cạnh dài ở 768 px.

| Nhóm ảnh PAB2026 | Cạnh dài (trung vị) | Bị thu nhỏ | Token ở 768 px | Token ở kích thước gốc |
|---|---|---|---|---|
| Cả gallery (mẫu 6.000) | 296 px | 13% | 50 | 50 |
| Hạng 1 của M5 | 1.003 px | **57%** | 336 | **693** |
| Hạng 2 của M5 | 720 px | 39% | 336 | 396 |

Phóng to ảnh nhỏ (zoom) không giải quyết được chỗ này. Nó làm điểm của ảnh nhỏ đổi 0,592 (trung vị), nhưng điểm của ảnh từ 768 px trở lên chỉ đổi 0,032.

> **Cảnh báo:** kích thước ảnh phân biệt được ảnh đúng với ảnh nhiễu. Đây là dấu vết của cách dựng tập test, không phải nội dung ảnh. **Không dùng kích thước làm đặc trưng**, vì như vậy là khai thác phân phối của tập test.

**(b) Tập kiểm chứng thiếu đúng loại khó nhất.**

| Tập | Ảnh cùng video mỗi caption | Kích thước ảnh |
|---|---|---|
| PAB2026 | 1, khác hành động | trung vị của ảnh hạng 1: 1.003 px |
| `ucc` | 4, phần lớn gần trùng | 320 × 240 |
| `ucc-1f` | **0** | 320 × 240 |

M6 được chọn trên `ucc-1f`, nơi không có ảnh cùng video. *Giả thuyết:* điểm `cap` cộng xác suất của mọi từ trong caption. Với hai ảnh cùng video, đa số từ (quần áo, bối cảnh) đúng cho cả hai, nên phần này chỉ thêm nhiễu.

Số liệu ủng hộ một phần. `cap` bất đồng với reranker 8B nhiều hơn khi hai ảnh đầu cùng cảnh: 30,8% so với 24,5% trên PAB2026, và 22,1% so với 12,4% trên `ucc@s`. Nhưng PAB2026 cao hơn ở **cả hai** nhóm, nên giả thuyết này chưa giải thích hết.

**(c) Chấm từng ảnh riêng, trong khi câu hỏi khó là so hai ảnh.** Reranker trả lời "ảnh này có khớp không". Với hai ảnh cùng video, cả hai đều khớp gần hết. Câu hỏi cần trả lời là "ảnh nào khớp hơn".

## 4. Branch `main` (và `reranker-sft`)

### 4.1 Dữ liệu train: 200.000 ảnh chọn lọc

- **Vấn đề.** Bộ train có 1.013.606 ảnh nhưng lặp nhiều. Trong 10 phần dữ liệu đầu, riêng hành động "falling" chiếm 24,7%.
- **Cách làm.** Chọn 200.000 ảnh theo từng cặp (hành động, cảnh), ưu tiên nhóm hiếm và giới hạn "falling" (`src/data/coreset.py`).
- **Kết quả.** Giữ đủ 13.899 hành động và 46.295 cặp (hành động, cảnh). "Falling" còn 4,0%.

**Ảnh song sinh (counterfactual twin)** là ảnh trông giống ảnh gốc nhưng có hành động khác. Có hai nguồn: ảnh tìm bằng SigLIP2 (cosine từ 0,75) và ảnh cho sẵn trong metadata PAB2025 train. Sau khi gộp, 99,16% ảnh có ít nhất một ảnh song sinh, trong đó 25,0% là loại cho sẵn.

### 4.2 Bước 1: M1 và M2 (SigLIP2 fine-tune)

**Vấn đề.** SigLIP2 giữ nguyên chỉ đạt 42,38 mAP. Trong kiểm tra ban đầu trên ảnh tổng hợp, 82,6% lỗi hạng 1 là chọn ảnh sai hành động.

**Kiến trúc**

```mermaid
flowchart LR
  X["Ảnh hoặc caption"] --> B["SigLIP2 SO400M, DoRA ở 6 lớp trên cùng"]
  B --> P["Đầu ngoại hình"]
  B --> C["Đầu hành động"]
  P --> O["Bỏ phần trùng với ngoại hình"]
  C --> O
  P --> S["Điểm M2"]
  O --> S
  B --> A["Cổng alpha, chỉ tính từ caption"]
  A --> S
```

- **M1** chỉ gồm SigLIP2 và DoRA (Liu và cộng sự, 2024), hạng 16.
- **M2** thêm hai đầu. Vector hành động được trừ đi phần nằm theo hướng ngoại hình (Gram–Schmidt):

$$\tilde{z}_{act} = \mathrm{norm}\left(z_{act} - \langle z_{act}, z_{app}\rangle\, z_{app}\right), \qquad \|z_{app}\| = 1$$

*Ví dụ 2 chiều:* $z_{app} = (1, 0)$ và $z_{act} = (0{,}8;\ 0{,}6)$. Phần trùng là $(0{,}8;\ 0)$. Phần còn lại là $(0;\ 0{,}6)$, chuẩn hoá thành $(0, 1)$. Hai vector giờ vuông góc, nên điểm hành động không lặp lại thông tin ngoại hình.

**Điểm khi suy luận**

$$s^{M2}_{ij} = (1-\beta)\langle t_0, v_0\rangle + \beta(1-\alpha_i)\langle t_{app}, v_{app}\rangle + \beta\alpha_i\langle \tilde{t}_{act}, \tilde{v}_{act}\rangle$$

Trong đó $t$ là vector caption, $v$ là vector ảnh, chỉ số 0 là SigLIP2 gốc.

**Hàm mất mát**

$$L = L_{app} + 0{,}5\, L_{act} + 0{,}5\, L_{KL}$$

- $L_{app}$: InfoNCE trên vector ngoại hình. Ảnh song sinh bị che đi, vì nó đúng về ngoại hình.
- $L_{act}$: InfoNCE ($\tau = 0{,}07$) cộng với phạt biên 0,25 trên vector hành động. Ảnh song sinh là mẫu âm.
- $L_{KL}$: giữ điểm của model gần với SigLIP2 gốc.

**Caption dài.** SigLIP2 chỉ đọc 64 token, trong khi 31,95% caption test dài hơn. Caption được chia theo câu thành các cửa sổ tối đa 64 token, rồi lấy $0{,}7 \times$ trung bình $+\ 0{,}3 \times$ lớn nhất của điểm các cửa sổ.

**Quyết định thiết kế**

| Quyết định | Phương án bị loại | Bằng chứng |
|---|---|---|
| Đổi caption sang chữ thường | Giữ nguyên chữ hoa | +3,0 mAP trên `val_syn_18x`, +1,8 trên `ucc` |
| Chia cửa sổ theo câu | Cắt thành hai đoạn 64 token rồi lấy trung bình | Cách bị loại làm R@1 của caption dài giảm 5,19 điểm |
| $\beta = 1$, bỏ hẳn SigLIP2 gốc | $\beta < 1$ | mAP tăng đều theo $\beta$ trên cả hai tập; $\beta = 0{,}5$ chỉ được 49,64 trên `ucc`, so với 57,83 |
| Ưu tiên ảnh song sinh cho sẵn | Chọn đều giữa mọi ảnh song sinh | Quyết định của team, **chưa có thí nghiệm so sánh** |

**Kết quả (mAP)**

| Model | `val_syn_18x` | `ucc`, 5.320 caption | Server |
|---|---|---|---|
| B0 (server) / SigLIP2 gốc + chữ thường + cửa sổ câu (hai tập kia) | 72,65 | 26,07 | 42,38 |
| M1 | 92,37 | 55,31 | 76,69 |
| M2 | 94,99 | 57,83 | 78,08 |

**Khác biệt giữa thiết kế và bản cài đặt**

- Ý tưởng trộn với model gốc đến từ WiSE-FT (Wortsman và cộng sự, 2022). Bài báo trộn **trọng số** của hai model. Code ở đây trộn **điểm** của hai model.
- `configs/hf_models.yaml` ghi M1 có học với ảnh song sinh. Theo `_compute_batch_loss` trong `src/models/train.py`, nhánh M1 chỉ dùng InfoNCE và KL, không dùng ảnh song sinh. Vì vậy mức +1,39 mAP từ M1 lên M2 gộp cả hai đầu mới lẫn ảnh song sinh, chưa tách được phần nào đóng góp.
- Cổng $\alpha_i$ chỉ nhận gradient từ $L_{KL}$. Nó được học để giống SigLIP2 gốc, không phải để xếp hạng tốt hơn.
- Cộng dồn gradient 4 lần không làm tăng số mẫu âm của InfoNCE. Mỗi lần vẫn chỉ so trong 32 caption.

**Điểm gãy.** M2 có R@10 là 94,79% nhưng R@1 chỉ 67,34%. Ảnh đúng thường đã ở trong top-10, vậy cần một model nhìn kỹ hơn để xếp lại.

### 4.3 Bước 2 và 3: M3 (reranker 2B)

**Ý tưởng.** Bước 1 mã hoá caption và ảnh riêng nhau. Reranker đọc cả hai cùng lúc nên so được từng chi tiết, nhưng chậm hơn nhiều. Vì vậy nó chỉ chấm $K$ ảnh đầu.

**Cài đặt.** `Qwen3-VL-Reranker-2B` giữ nguyên, trả lời "yes" hoặc "no":

$$r_{ij} = h_{ij}^\top (w_{yes} - w_{no}), \qquad s^{M3}_{ij} = w\, z(r_{ij}) + (1-w)\, z(s^{M2}_{ij})$$

Trong đó $h_{ij}$ là vector ẩn cuối cùng, còn $w_{yes}, w_{no}$ là hai hàng của lớp đầu ra. Cần $z(\cdot)$ vì hai loại điểm có thang đo khác nhau.

**Quyết định thiết kế**

| Quyết định | Phương án bị loại | Bằng chứng |
|---|---|---|
| Chấm **mọi** caption | Chỉ chấm 30–35% caption khó, như đề xuất ban đầu | `ucc` K10: 71,31 so với 65,36 ở mức 35%. Toàn bộ test chỉ mất khoảng 25 phút trên L4 (K10, 768 px) |
| $K = 50$ | $K = 20$ | `ucc` nửa B: 77,09 → 78,41. Server (M4): 92,60 → 93,01 |
| Ảnh tối đa 768 px | 384 px | +0,8 mAP trên 300 caption tổng hợp |
| Trộn bằng z-score | Hiệu chỉnh xác suất Platt, như đề xuất ban đầu | Đơn giản hơn. **Chưa so sánh trực tiếp** |

**Điểm gãy.** Các caption được xếp hạng độc lập, nên nhiều caption cùng chọn một ảnh làm hạng 1.

### 4.4 Bước 4: M4 (CH-SIA, gán ảnh)

**Vấn đề.** Trong PAB2026, mỗi ảnh là đáp án của tối đa một caption. M3 chỉ có 1.856 ảnh hạng 1 khác nhau cho 1.978 caption.

**Trực giác.** Giống xếp phòng thi: mỗi phòng một người, ai chắc chắn hơn được giữ chỗ. Điểm khớp là mỗi chỗ chỉ dành cho một người. Giới hạn là ở đây một caption được phép không nhường, nếu nhường khiến nó phải nhận ảnh quá kém.

**Công thức.** Cho mỗi caption chọn một ảnh trong top-10 sao cho tổng chi phí nhỏ nhất và không ảnh nào bị chọn hai lần:

$$c_{ij} = (1{,}5 - H_i)\left(\max_k s_{ik} - s_{ij}\right), \qquad \Delta_i = 3\,(1 - H_i)$$

- $H_i \in [0, 1]$ là entropy chuẩn hoá của softmax điểm trong top-10, với $T = 0{,}3$. $H_i$ gần 0 nghĩa là caption chắc chắn.
- $\Delta_i$ là chi phí để caption không tham gia và giữ hạng 1 cũ.

*Ví dụ:* hai caption cùng thích ảnh a.

| | Ảnh thứ nhất | Ảnh thứ hai | Ảnh thứ ba | $H_i$ |
|---|---|---|---|---|
| Caption 1 | a: 2,0 | b: 1,8 | c: −1,0 | 0,58 |
| Caption 2 | a: 2,0 | d: 0,5 | e: −1,0 | 0,04 |

Caption 1 nhường thì chỉ mất 0,2 điểm, caption 2 nhường thì mất 1,5. Lời giải: caption 1 lấy b, caption 2 giữ a.

**Kết quả.** Server: 91,02 → 92,60. Mức tăng này đi kèm đổi $w$ từ 0,85 sang 0,7; trên tập kiểm chứng, riêng $w = 0{,}7$ làm M3 kém đi, nên team quy phần tăng cho CH-SIA. Trọng số entropy chỉ thêm 0,06–0,22 mAP; phần lớn lợi ích đến từ ràng buộc "mỗi ảnh một caption".

**Giới hạn**

- Phải có toàn bộ caption cùng lúc, nên không dùng được cho truy vấn đến từng cái một.
- Có thể bị coi là "hậu xử lý" mà luật cấm. **Cần hỏi ban tổ chức.** Câu hỏi này áp dụng cho cả M4, M5 và M6.

### 4.5 Các hướng đã thử và không giữ lại

| Hướng | Ý tưởng | Kết quả | Vì sao không giữ |
|---|---|---|---|
| Tách khía cạnh | Chấm riêng ngoại hình và hành động | Mọi trọng số khác 0 đều làm giảm mAP trên nửa A | Không thêm thông tin so với caption đầy đủ |
| So nhiều ảnh một lúc | Đưa 5 ảnh vào một prompt | 76,59 so với M3 77,09 (`ucc` nửa B); dùng riêng chỉ 60,23 | Model 2B so nhiều ảnh kém hơn chấm từng ảnh |
| Đổi câu lệnh | 5 câu lệnh khác nhau | 78,21 so với 78,41 ở K50 | Chênh lệch nhỏ hơn nhiễu |
| Sinh caption cho ảnh | So caption với caption | Bước 1 tăng 3,59, nhưng kết quả cuối chỉ +0,22 [−0,68, +1,18] | Reranker đã nhìn thấy phần lớn thông tin đó |
| Cắt quanh người | Phóng to vùng có người | +0,57 [−0,61, +1,66]; trọng số cao thì giảm 2–10 điểm | Mất bối cảnh mà caption có nhắc tới |
| Ops-ColQwen3-4B | Model khác cho bước 1 | **Chưa chạy** | Team muốn ưu tiên phương pháp riêng |

### 4.6 Fine-tune reranker 2B (`m3ft_r16`)

**Ý tưởng.** Cho model xem 1 ảnh đúng và 7 ảnh sai dễ nhầm, rồi buộc ảnh đúng có điểm cao nhất. Cách làm gần với Gao, Dai và Callan (2021).

$$L_{\text{nhóm}} = -\log \frac{e^{r_0/\tau}}{\sum_{j=0}^{7} e^{r_j/\tau}}, \qquad \tau = 1$$

Ở đây $r_0$ là điểm của ảnh đúng. Bảy ảnh sai gồm 1 ảnh song sinh (xác suất 0,5), 1 ảnh ngẫu nhiên, còn lại lấy từ top-32 của SigLIP2 gốc.

**Cài đặt.** LoRA (Hu và cộng sự, 2021) hạng 16, chỉ ở phần ngôn ngữ. 60.000 caption, 3.750 bước, ảnh 384 px, 3,79 giờ H100.

| Phép đo (mAP) | Gốc | Fine-tune |
|---|---|---|
| `val_syn_18x`, nửa B | 97,50 | 98,25 |
| `ucc` K50, nửa B | 78,28 | 80,90 (+2,62 [+1,19, +4,04]) |
| **Server**, M4 K20 | **92,60** | 91,54 |
| **Server**, M4 K50 | **93,01** | 92,08 |

**Nguyên nhân có khả năng, chưa kiểm chứng**

- Huấn luyện ở 384 px nhưng chạy ở 768 px.
- Caption train là tổng hợp, văn phong khác PAB2026.
- Model gốc đã đúng 94,8% nhóm kiểm tra ngay từ đầu, nên bài tập quá dễ.
- Điểm bị kéo giãn: ảnh sai từ khoảng −0,5 xuống −27,5. Khi model sai thì sai rất nặng.

**Quyết định.** Không dùng `m3ft_r16`. Bản thiết kế lại nằm ở [mục 9](#9-để-dành-fine-tune-lại-reranker-2b).

### 4.7 Ảnh phóng to và chấm sâu hơn

**Ảnh phóng to (M4 zoom).** Bước chuẩn bị ảnh chỉ thu nhỏ, không phóng to. Ảnh PAB2026 lại nhỏ: trung vị khoảng 304 × 214 px, tương đương khoảng 70 token hình ảnh. Mỗi ảnh trong top-10 được chấm thêm một lần sau khi phóng cạnh dài lên 768 px:

$$r_{ij} = \mu\, r^{\text{thường}}_{ij} + (1-\mu)\, r^{\text{phóng to}}_{ij}, \qquad \mu = 0{,}5$$

- `ucc` nửa B: 81,97 → 83,73 (+1,76 [+0,50, +2,97]). Mức video: +0,42 [−0,24, +1,12].
- Server: 93,01 → **93,80** (+0,79).
- Tác dụng chủ yếu ở ảnh nhỏ: điểm của ảnh từ 768 px trở lên gần như không đổi (mục 3.6). Nó giúp loại ảnh nhiễu hơn là phân biệt hai ảnh cùng video.
- Giới hạn: phóng to không tạo thêm chi tiết mới. Một phần lợi ích có thể chỉ đến từ việc lấy trung bình hai lần chấm.

**Chấm sâu hơn cho caption khó (`deep_rerank.py`).** Chỉ các caption có điểm reranker cao nhất vẫn thấp mới được chấm thêm hạng 51–100. Trên `ucc`, dấu hiệu này phát hiện caption có ảnh đúng nằm ngoài top-50 với AUROC 0,86. Code đã có, **chưa chạy trên dữ liệu thật**.

## 5. Branch `docs/report-v1.3`

Branch này chỉ chứa báo cáo tiến độ `docs/drafts/v1.3/` và đã nằm trong `main`. Hai quyết định đáng nhớ:

- Báo cáo không dùng tên nội bộ (B0, M1, "Gate 3"). Mỗi phương pháp được gọi bằng mô tả.
- Báo cáo liệt kê các thay đổi so với đề xuất ban đầu ORTHO-CAS:

| Đề xuất ban đầu | Bản thực tế |
|---|---|
| Chỉ rerank 30–35% caption | Rerank 100% caption |
| Hiệu chỉnh Platt | Trộn z-score |
| Giữ một phần SigLIP2 gốc | $\beta = 1$, bỏ hẳn |
| Giảm trùng lặp bằng QB-Norm | Không dùng |
| Đánh giá trên PAB2025 test | Dùng `ucc`, vì nhãn PAB2025 test trùng với PAB2026 |

## 6. Branch `feat/m5-hybrid-8b-sinkhorn`

### 6.1 M5: 96,17 mAP

**Vấn đề.** M4 K50 còn hai chỗ hỏng: khoảng 2% caption có ảnh đúng nằm ngoài top-10, và khoảng 7,9% có ảnh đúng ở hạng 2–5.

```mermaid
flowchart LR
  A["M2"] --> P["Danh sách ngắn, 50 ảnh"]
  B["Qwen3-VL-Embedding-8B"] --> P
  P --> C["Reranker 8B chấm 50 ảnh"]
  C --> D["Reranker 2B chấm lại 10 ảnh đầu"]
  D --> E["Tính giá ảnh"]
  E --> F["CH-SIA chọn hạng 1"]
```

**Bốn bước**

1. Danh sách ngắn: $p_{ij} = 0{,}6\, z(s^{M2}_{ij}) + 0{,}4\, z(s^{Qwen}_{ij})$, lấy 50 ảnh. Riêng bước này, $z$ tính trên toàn bộ ảnh.
2. Reranker 8B ở 768 px: $f_{ij} = 0{,}9\, z(r^{8B}_{ij}) + 0{,}1\, z(p_{ij})$.
3. Reranker 2B chấm lại 10 ảnh đầu: $g_{ij} = f_{ij} + 0{,}5\, z(r^{2B}_{ij})$.
4. Trừ giá ảnh, rồi dùng CH-SIA để chọn hạng 1.

**Giá ảnh (`src/assignment/price_rank.py`).** CH-SIA chỉ sửa hạng 1. Giá ảnh áp dụng cùng ràng buộc cho toàn danh sách:

$$g'_{ij} = g_{ij} - T\,\pi_j, \qquad \pi_j \ge 0$$

$\pi_j$ là biến đối ngẫu của ràng buộc "tổng xác suất mà các caption dành cho ảnh $j$ không quá 1" trong bài toán ghép cặp có entropy. Dạng bài toán này quen thuộc từ Cuturi (2013). Khác biệt là ở đây cột có ràng buộc "không quá 1", và mỗi caption có thêm lựa chọn "không ghép". Code lặp:

$$\pi_j \leftarrow \max\left(0,\ \pi_j + \log \sum_i P_{ij}\right)$$

*Kiểm tra dấu:* ảnh được nhiều caption chọn có tổng lớn hơn 1, log dương, giá tăng. Ảnh không ai tranh có giá bằng 0, điểm giữ nguyên.

*Ví dụ:* dùng lại hai caption ở mục 4.4. Code trả về $T\pi_a = 0{,}744$, các ảnh khác có giá 0. Điểm của a giảm từ 2,0 xuống 1,256 cho cả hai. Caption 1 chuyển sang b (1,8). Caption 2 vẫn giữ a, vì d chỉ có 0,5.

**Đóng góp của từng bước (`ucc` nửa B)**

| Các bước | mAP | R@1 | Tăng so với dòng trên |
|---|---|---|---|
| M4 K20, để so sánh | 79,40 | 71,87 | |
| 1 | 70,64 | 56,40 | |
| 1 + 2 | 83,78 | 74,67 | +13,14 [+10,75, +15,56] |
| 1 + 2 + 3 | 85,15 | 76,93 | +1,38 [+0,35, +2,45] |
| 1 + 2 + 3 + CH-SIA | 88,75 | 83,20 | +3,60 [+2,23, +5,06] |
| 1 + 2 + 3 + giá ảnh + CH-SIA = **M5** | **88,97** | 83,07 | +0,22 [−0,13, +0,56] |

**Quyết định thiết kế**

| Quyết định | Bằng chứng | Mức chắc chắn |
|---|---|---|
| Trộn hai model ở bước 1 | Ảnh đúng nằm trong top-50: M2 95,98%, Qwen 96,60%, cả hai 98,70% (5.320 caption, trọng số bằng nhau) | Rõ ràng |
| Dùng reranker 8B | +13,14 trên `ucc` | Rõ ràng |
| Giữ bước 2B | +1,38 trên `ucc`, nhưng trên `ucc-1f` bỏ đi cũng không kém (+0,05 [−0,32, +0,45]) | Chưa rõ có ích trên PAB2026 |
| Thêm giá ảnh | +0,22, khoảng tin cậy chứa 0 | **Chưa chứng minh được** |
| Giữ $K = 50$ | Trên `ucc-1f`, top-20 / 50 / 100 chứa ảnh đúng ở 99,47 / 99,87 / 100% caption | Rõ ràng |
| Bỏ lượt 8B thứ hai với câu lệnh khác | Không tăng qua 20 lần chia ngẫu nhiên | Rõ ràng |

**Lỗi từng gặp.** Model embedding từng được nạp với trọng số ngẫu nhiên mà không báo lỗi (0 trên 749 tên trọng số khớp). Giờ thiếu trọng số thì chương trình dừng ngay.

**Phần sai còn lại**

| Hạng của ảnh đúng | 1 | 2–5 | 6–10 | Ngoài 10 |
|---|---|---|---|---|
| Số caption (trên 1.978) | 1.857 | 99 | 11 | 11 |

Khoảng 73% số mAP bị mất nằm ở nhóm hạng 2–5. Cải thiện danh sách ngắn chỉ có thể thêm tối đa khoảng 0,6.

### 6.2 M6: kết quả âm, 96,02 mAP

**Ý tưởng.** M5 tự cho biết lúc nào nó phân vân: hai điểm cao nhất rất gần nhau. Lấy 40% caption phân vân nhất và chấm lại top-10 bằng hai cách:

- `up`: reranker 8B xem ảnh phóng to lên 768 px.
- `cap`: Qwen3-VL-8B-Instruct nhìn ảnh, rồi tính xác suất nó viết ra đúng caption đó, tức $\log p(\text{caption} \mid \text{ảnh})$.

| mAP | `ucc-1f` | `ucc@s` | Server |
|---|---|---|---|
| M5 (trên `ucc@s`: không có bước 2B) | 96,61 | 97,28 | **96,17** |
| + `up` | 96,90 (+0,29 [−0,01, +0,62]) | 97,99 (+0,72 [+0,13, +1,31]) | chưa nộp |
| + `up` + `cap`, bỏ 2B = M6 | 98,03 (+1,42 [+0,85, +2,06]) | 98,28 (+1,00 [+0,33, +1,75]) | 96,02 |

**Vì sao không kết luận được nguyên nhân.** M6 đổi hai thứ cùng lúc: thêm hai điểm mới và bỏ bước 2B. Riêng việc bỏ 2B đã đổi 77 ảnh hạng 1; cả M6 đổi 157 ảnh.

**Nghi vấn chính.** `cap` bất đồng với reranker 8B ở 37,8% caption phân vân của PAB2026, nhưng chỉ 16–22% trên hai tập kiểm chứng. `up` thì ổn định ở 12–15%.

**Giải thích bổ sung (giả thuyết).** `ucc-1f` không có ảnh cùng video, nên nó không đo được loại quyết định khó nhất của PAB2026. Số liệu chỉ ủng hộ một phần, xem mục 3.6.

**Quyết định.** Dừng ở M5. Hai file đã tạo nhưng chưa nộp: `sub_m6_m5first` và `sub_m6_up`.

## 7. Branch `feat/m5-zoom`

**Ý tưởng.** Ghép M5 với phần ảnh phóng to đã giúp M4 tăng 0,79. Chỉ đổi **một thứ** so với M5: top-10 của **mọi** caption được chấm thêm trên ảnh phóng to, bằng cả reranker 8B và 2B.

| | M6 | M5 + zoom |
|---|---|---|
| Caption được chấm lại | 40% phân vân nhất | Tất cả |
| Điểm thêm vào | `up` (8B) và `cap` | Ảnh phóng to với 8B và 2B |
| Bước 2B của M5 | Bỏ | Giữ nguyên |

**Trạng thái.** Có code (`scripts/runpod_m5_zoom.sh`, tuỳ chọn `--pool` và `--rr2` trong `scripts/second_look.py`). **Chưa chạy, chưa có kết quả.**

**Bằng chứng gần nhất hiện có.** `up` của M6 là phép thử tương tự trên 40% caption. Nó tăng 0,29 trên `ucc-1f` và 0,72 trên `ucc@s`, và đổi 74 ảnh hạng 1 trên PAB2026. Hai tập này đều từng đoán sai M6, nên chưa thể suy ra mức tăng trên server.

**Dự đoán từ mục 3.6.** Zoom chỉ thay đổi điểm của ảnh nhỏ. Vì vậy nó có thể giúp loại ảnh nhiễu, nhưng gần như không giúp phân biệt hai ảnh cùng video.

## 8. Ba hướng đề xuất

> **Trạng thái:** cả ba chưa chạy trên GPU. Phần "bằng chứng" ghi rõ cái gì đã đo, cái gì là suy luận.

Ba hướng này sửa ba chỗ chưa khớp ở mục 3.6. Chúng được xếp theo thứ tự nên làm: rẻ và ít giả định trước.

| Thứ tự | Hướng | Thay đổi | GPU | Huấn luyện | Bằng chứng hiện có |
|---|---|---|---|---|---|
| 1 | Cho reranker xem ảnh gốc | 1 tham số | 3.507 cặp mỗi reranker | Không | Cơ chế rõ, chưa đo mức tăng |
| 2 | Sửa tập kiểm chứng | 1 script (đã có) | Khoảng 24.000 cặp | Không | Đã đo một phần trên CPU |
| 3 | So sánh trực tiếp hai ảnh | 1 prompt và 1 bước nhỏ | Khoảng 1.200 lượt so sánh trên PAB2026 | Không | Có trong bài báo, trên cùng tập test |

Để so sánh: lượt chấm 8B của M5 là 98.900 cặp.

### 8.1 Hướng 1: cho reranker xem ảnh ở kích thước gốc

**Vấn đề.** 57% ảnh hạng 1 của M5 bị thu nhỏ trước khi chấm. Hai ảnh cùng video chỉ khác ở chi tiết nhỏ như tư thế tay chân. Thu nhỏ làm mất đúng phần đó.

**Ý tưởng.** Bỏ giới hạn 768 px, dùng 1.280 px. Lựa chọn này dựa trên mặc định của model, không dò trên tập test: code chính thức của Qwen cho tối đa 1.280 token, và ở 1.280 px không ảnh nào trong danh sách ngắn vượt mức này (lớn nhất 1.000 token).

**Ví dụ.** Ảnh 1.280 × 720:

| | Kích thước đưa vào | Số token ($32 \times 32$ px mỗi token) |
|---|---|---|
| Hiện tại | 768 × 448 | $24 \times 14 = 336$ |
| Đề xuất | 1.280 × 704 | $40 \times 22 = 880$ |

Một người cao 180 px trong ảnh gốc hiện chỉ còn khoảng 108 px, tức hơn 3 hàng token. Ở ảnh gốc là gần 6 hàng.

**Cách làm**

1. Trong top-10 của M5, chấm lại các cặp có ảnh dài hơn 768 px bằng reranker 8B và 2B ở 1.280 px. `scripts/m5_gpu.py score` đã nhận tham số kích thước; chỉ cần thêm bước lọc cặp.
2. **Thay** điểm cũ bằng điểm mới. Ảnh nhỏ hơn 768 px giữ nguyên, vì đầu vào của chúng không đổi.
3. Không thêm trọng số nào. Các bước còn lại của M5 giữ nguyên.

**Bằng chứng**

- Touvron và cộng sự (2019) cho thấy độ chính xác giảm khi kích thước vật thể lúc test lệch với lúc train.
- Báo cáo của Qwen3-VL-Embedding: nhiều token ảnh hơn thì tốt hơn, nhưng lợi ích giảm dần và **giảm nhẹ ở mức cao nhất**.
- Team đo 384 → 768 px trên 300 caption tổng hợp: +0,8 mAP.
- `ucc` **không đo được** hướng này, vì ảnh gốc chỉ 320 × 240.

**Chi phí.** 3.507 cặp cho mỗi reranker. Riêng 8B tốn khoảng 18% số token ảnh của lượt chấm đầu tiên.

**Điều kiện dừng.** Đo trước trên tập ảnh tổng hợp có cặp cùng nhân vật (cách của SMART Lab, 2026). Nếu mAP giảm rõ rệt thì không nộp. Cần kiểm tra ảnh tổng hợp có dài hơn 768 px không; nếu không, tập này cũng không đo được và chỉ còn cách nộp một lần.

**Rủi ro.** Chỉ 60% caption có ảnh lớn trong hai hạng đầu, nên phần còn lại không đổi. Trong top-10 có cả điểm chấm ở 768 px lẫn 1.280 px, thang điểm có thể lệch nhẹ.

**Khác gì `feat/m5-zoom`?** Zoom phóng to ảnh **nhỏ**, giúp loại ảnh nhiễu. Hướng này giữ nguyên ảnh **lớn**, giúp phân biệt hai ảnh cùng video. Hai hướng bổ sung nhau, nhưng nên nộp riêng từng cái để biết phần nào có ích.

### 8.2 Hướng 2: tập kiểm chứng có đúng một ảnh cùng video

**Vấn đề.** `ucc` đã đoán sai chiều hai lần. Theo Gulrajani và Lopez-Paz (2021), cách chọn model là một phần của phương pháp khi train và test khác nhau, không phải chi tiết phụ.

**Ý tưởng.** Tập kiểm chứng phải giống tập test ở **loại quyết định khó**, không chỉ ở vẻ ngoài. Bài báo của bộ dữ liệu đã công bố cấu trúc: mỗi caption có đúng một ảnh cùng video, khác nội dung, và là đáp án của caption khác. Ta dựng lại cấu trúc đó từ `ucc`.

**Cách làm (`ucc-2f`)**

```text
với mỗi video của ucc (5 frame):
    chọn cặp frame ít giống nhau nhất      -> cặp 1
    trong 3 frame còn lại, làm lại         -> cặp 2
hai lượt đánh giá: gallery chỉ gồm các cặp 1, rồi chỉ gồm các cặp 2
mỗi lượt: chạy lại toàn bộ M5, kể cả bước gán ảnh; gộp thứ hạng của 1.200 caption
```

**Đã đo trên CPU** (`python thinking/evidence.py rivals far`):

| mAP | `ucc-1f` (0 ảnh) | `ucc-2f` (1 ảnh) | Server |
|---|---|---|---|
| M2 | 84,38 | 75,16 | 78,08 |
| M5 | 96,79 | 94,86 | 96,17 |
| Lợi ích của bước gán | +0,55 | +2,21 | +1,58 (M3 → M4) |

*Đọc bảng:*

- `ucc-2f` phản ánh lợi ích của bước gán tốt hơn `ucc-1f`.
- Điểm tuyệt đối **không** gần server hơn một cách rõ ràng: M2 gần hơn, M5 xa hơn.
- Số ở cột `ucc-1f` hơi khác mục 6, vì script này chỉ dùng 50 ảnh trong danh sách ngắn và chọn lại 10 ảnh cho bước 2B.

Còn 95 trên 1.200 caption sai ở hạng 1, trong đó 34 là chọn nhầm ảnh cùng video. Nếu chọn cặp frame **giống nhau nhất** thì con số là 76 trên 135. Vậy cách chọn cặp ảnh hưởng nhiều, và phải cố định trước khi dùng.

**Phép thử quyết định.** Chấm `up` và `cap` của M6 trên `ucc-2f`: 1.200 caption × 10 ảnh × 2 cách chấm, tức 24.000 cặp.

| Kết quả | Hành động |
|---|---|
| `ucc-2f` xếp M6 **dưới** M5, giống server | Dùng nó để duyệt mọi thay đổi sau này |
| `ucc-2f` vẫn xếp M6 trên M5 | Bác bỏ. Cấu trúc cặp không phải nguyên nhân chính |

**Rủi ro**

- Phép thử này so với một kết quả server đã biết, và chỉ có một điểm so sánh. Nó có thể khớp do may mắn.
- Ảnh `ucc` nhỏ, nên không dùng để đánh giá Hướng 1.
- Bản tốt hơn là dựng lại từ video OOPS! đúng quy trình bài báo. Trang tải OOPS! trả về lỗi 404 ngày 2026-12-27, và phải loại các video đã nằm trong tập test.

### 8.3 Hướng 3: so sánh trực tiếp hai ảnh cho caption phân vân

**Vấn đề.** Hai ảnh cùng video có chung quần áo và bối cảnh. Khi chấm riêng, phần chung chiếm phần lớn điểm, phần khác biệt bị chìm trong nhiễu.

**Trực giác.** Hai bức "tìm điểm khác nhau" dễ hơn nhiều khi đặt cạnh nhau. *Điểm khớp:* phần giống nhau tự triệt tiêu. *Giới hạn:* model có thể thiên vị ảnh đứng trước, điều mà người ít mắc.

**Cách làm**

1. Lấy 30% caption có độ chênh giữa hai điểm đầu nhỏ nhất. Trên `ucc-2f`, nhóm này chứa 79% số lỗi hạng 1.
2. Đưa ảnh hạng 1 và hạng 2 vào **cùng một prompt** của Qwen3-VL-8B-Instruct, kèm caption: "Ảnh nào khớp mô tả hơn, A hay B?".
3. Hỏi hai lần, đổi chỗ hai ảnh, rồi lấy trung bình.
4. **Cộng** kết quả vào điểm cũ, không thay thế. Sau đó mới gán ảnh.

**Vì sao phải đổi chỗ.** Gọi $u$ là mức ảnh hạng 1 tốt hơn ảnh hạng 2, $\delta$ là thiên vị cho ảnh đứng trước:

$$d_1 = u + \delta, \qquad d_2 = u - \delta, \qquad \frac{d_1 + d_2}{2} = u$$

*Ví dụ:* $u = 0{,}5$ và $\delta = 0{,}8$. Lần một cho $1{,}3$, nghiêng về ảnh hạng 1. Lần hai cho $-0{,}3$, nghiêng về ảnh hạng 2. Hỏi một lần có thể sai chỉ vì thứ tự. Trung bình là $0{,}5$, đúng chiều.

Điểm mới của hai ảnh, với $\kappa$ là trọng số duy nhất phải chọn trên `ucc-2f`:

$$g'_{i1} = g_{i1} + \frac{\kappa}{2} u, \qquad g'_{i2} = g_{i2} - \frac{\kappa}{2} u$$

**Bằng chứng ủng hộ**

- ActPair (Nguyen và cộng sự, 2026) so hai cách trên **cùng tập test này**, cùng model 9B: chấm từng ảnh đạt R@1 80,13, so từng cặp đạt **84,88** (+4,75 [+3,08, +6,42]). mAP từ 87,70 lên 90,14.
- SCOUT (Traoré và cộng sự, 2026): tín hiệu khác biệt được **cộng thêm** thì tăng trên server. Dùng nó để **thay** điểm cũ thì giảm 4,28 mAP.

**Bằng chứng ngược lại**

- Team từng thử với model 2B và đều kém hơn: so hai ảnh trên tập tổng hợp (100% → 93,3%), và so năm ảnh trên `ucc` (77,09 → 76,59). Cả hai tập đều không có cấu trúc cặp như PAB2026.
- LamRA (Liu và cộng sự, 2025): sau khi huấn luyện, chấm từng ảnh và chấm cả danh sách cho kết quả ngang nhau.
- `cap` của M6 dùng cùng model 8B-Instruct và đã thất bại trên server.

**Mức tăng có thể có.** Trên `ucc-2f`, sửa hết lỗi chọn nhầm ảnh cùng video sẽ đưa mAP từ 94,86 lên 96,30. Đó là **trần +1,4**, không phải dự đoán.

**Điều kiện dừng.** Chỉ làm sau khi Hướng 2 qua phép thử quyết định. Cần khoảng tin cậy 95% trên `ucc-2f` nằm trên 0.

**Ưu điểm về luật.** Bước này chỉ dùng một caption mỗi lần, nên không vướng câu hỏi "gán ảnh trên toàn tập test".

### 8.4 Những hướng đã cân nhắc và loại

| Hướng | Vì sao loại |
|---|---|
| Fine-tune thêm trên ảnh tổng hợp | Ba kết quả server ở mục 3.4 đều giảm. Để dành ở mục 9 |
| Reranker lớn hơn nữa | SMART Lab: model 30B kém bản 8B 0,32 mAP |
| Viết lại caption thành câu chuẩn trước khi chấm | SMART Lab: dùng kèm câu gốc chỉ tăng 0,64, và đó là ở bước 1, nơi M5 đã gần bão hoà |
| Xếp lại bằng ảnh láng giềng (k-reciprocal; Zhong và cộng sự, 2017) | Cần nhiều ảnh của cùng một người. Ở đây chỉ 1,6% ảnh có bản gần trùng |
| Tự thích nghi trên caption test | Luật cấm dùng tập test để điều chỉnh model |

## 9. Để dành: fine-tune lại reranker 2B

> **Trạng thái: chỉ là thiết kế.** Chưa cài đặt, chưa chạy, chưa có số đo. Mọi tham số dưới đây là giá trị khởi đầu.

**Cập nhật 2026-12-27, sau khi đọc tài liệu.** Hướng này lùi xuống sau ba hướng ở mục 8, vì ba lý do:

1. **Bằng chứng trên server không ủng hộ.** SMART Lab fine-tune reranker 8B bằng LoRA và cũng giảm 0,23 mAP. Đào thêm mẫu âm cùng nhân vật cho model embedding làm giảm 3,36.
2. **Viết lại caption có rủi ro.** SMART Lab giảm 7,21 mAP khi train model embedding với caption viết lại. Ngoài ra, luật cấm đưa phân phối của tập test vào quá trình train. Vì vậy **không được** bắt chước tỉ lệ văn phong của PAB2026 khi train; nếu viết lại thì chỉ dùng các mẫu câu chung.
3. **Phần có thể tăng khá nhỏ.** Trên `ucc-2f`, bước 2B hiện chỉ đóng góp +0,23 [−0,37, +0,87].

**Việc nên thử trước khi huấn luyện mới.** Team đã có bản fine-tune `m3ft_r16`. Wortsman và cộng sự (2022) trộn trọng số của model gốc và model fine-tune, và khuyên dùng hệ số 0,5 khi không có thông tin khác. Với LoRA, chỉ cần nhân phần cập nhật với $\gamma$:

$$W_\gamma = W + \gamma\,\frac{\alpha_{LoRA}}{r} BA, \qquad \gamma = 0{,}5$$

$\gamma = 0$ là model gốc, $\gamma = 1$ là bản đã làm giảm điểm trên server. Cách này không tốn chi phí huấn luyện. Bài báo thử trên phân loại ảnh, nên với reranker đây vẫn là suy luận.

### 9.1 Động cơ

Khoảng 73% phần mAP còn mất của M5 là do chọn nhầm trong top-5. Muốn sửa, model phải phân biệt được các ảnh rất giống nhau. Lần fine-tune trước (mục 4.6) chưa dạy được điều này. Bản mới sửa từng nguyên nhân nghi ngờ:

| Vấn đề của lần trước | Cách sửa |
|---|---|
| Tập kiểm chứng đoán sai server | Dựng tập kiểm chứng trước. Không đạt thì không huấn luyện |
| Ảnh sai quá dễ | Lấy ảnh mà M5 thật sự nhầm trong top-5 trên dữ liệu train |
| Chỉ học chọn ảnh cho caption | Học thêm chiều ngược: chọn caption cho ảnh |
| Lệch kích thước ảnh | Huấn luyện ở 768 px, có phóng to |
| Lệch văn phong | Viết lại caption theo các mẫu câu chung, không theo tỉ lệ của tập test |
| Điểm bị kéo giãn | Phạt khi lệch xa model gốc, và dừng sớm |
| Thay hẳn model cũ | Chỉ thay reranker 2B ở bước 3 của M5, giữ nguyên 8B |

### 9.2 Quy trình

```mermaid
flowchart TD
  A["Dựng tập kiểm chứng"] --> B{"Xếp đúng thứ tự đã biết?"}
  B -- "Không" --> X["Dừng, không thuê GPU"]
  B -- "Có" --> C["Chạy M5 trên caption train, lấy ảnh bị nhầm"]
  C --> D["Huấn luyện ngắn, lưu nhiều checkpoint"]
  D --> E{"M5 với 2B mới tốt hơn M5, khoảng tin cậy trên 0?"}
  E -- "Không" --> X
  E -- "Có" --> F["Nộp một lần, chỉ đổi reranker 2B"]
```

**Tạo một nhóm học cho caption $c_i$**

```text
đầu vào: caption c_i, ảnh đúng v_i, các ảnh song sinh của v_i, thứ hạng của M5 trên tập train
1. c_i  <- giữ nguyên, hoặc viết lại theo một mẫu câu chung
2. nhom <- [v_i]
3. thêm tối đa 3 ảnh sai nằm trong top-5 của M5
4. thêm 1 ảnh song sinh v_k cùng caption c_k của nó (bỏ qua nhóm nếu không có)
5. thêm 1 ảnh ngẫu nhiên
6. điền cho đủ 8 ảnh bằng top-32 của SigLIP2
7. loại ảnh sai có caption giống c_i từ 0,9 hoặc ảnh giống v_i từ 0,97 (cosine), rồi điền lại
8. phóng to hoặc thu nhỏ mọi ảnh về cạnh dài 768 px; làm xấu ảnh với xác suất 0,5
```

Ở bước 7, ngưỡng caption không áp dụng cho ảnh song sinh cho sẵn. Caption của chúng có thể rất giống nhau nhưng hành động vẫn khác.

### 9.3 Hàm mất mát

Ký hiệu $r(c, v)$ là điểm reranker của caption $c$ và ảnh $v$.

$$L = L_{\text{nhóm}} + \eta_1\, L_{\text{hai chiều}} + \eta_2\, L_{\text{giữ gốc}}$$

**(a) $L_{\text{nhóm}}$** giữ nguyên như mục 4.6.

**(b) Hai chiều**, tính trên cặp song sinh $(c_i, v_i)$ và $(c_k, v_k)$:

$$L_{\text{hai chiều}} = \frac{1}{2}\left[-\log\frac{e^{r(c_i,v_i)}}{e^{r(c_i,v_i)}+e^{r(c_i,v_k)}} - \log\frac{e^{r(c_i,v_i)}}{e^{r(c_i,v_i)}+e^{r(c_k,v_i)}}\right]$$

Vế đầu buộc chọn đúng ảnh cho caption. Vế sau buộc chọn đúng caption cho ảnh. Hai ảnh có bối cảnh gần như nhau, nên model phải nhìn vào hành động mới giảm được loss.

*Ví dụ:* $r(c_i,v_i) = 2{,}0$, $r(c_i,v_k) = 1{,}8$, $r(c_k,v_i) = 2{,}3$. Vế đầu là 0,598, vế sau là 0,854, trung bình 0,726. Vế sau lớn hơn $\ln 2 = 0{,}693$ vì model đang chọn sai caption. Loss chỉ dùng chiều ảnh sẽ không thấy lỗi này.

**(c) Giữ gốc**, với $p^{\text{gốc}}$ và $p$ là softmax trong nhóm của model gốc và model đang học:

$$L_{\text{giữ gốc}} = \sum_{j=0}^{7} p^{\text{gốc}}_j \log\frac{p^{\text{gốc}}_j}{p_j}$$

*Ví dụ với 4 ảnh:* model gốc cho điểm (2,0; 1,8; 0,5; −1,0).

| Điểm của model đang học | Mức phạt |
|---|---|
| (3,0; 1,6; 0,3; −1,2): tách nhẹ | 0,17 |
| (9,5; −20; −25; −27,5): giãn mạnh như lần trước | 15,06 |

*Kiểm tra:* hai model cho điểm giống nhau thì mức phạt bằng 0. *Đánh đổi:* nếu model gốc xếp sai, phần phạt này cũng kéo model về phía sai, nên $\eta_2$ phải nhỏ.

### 9.4 Cấu hình khởi đầu

| Tham số | Lần trước | Đề xuất | Lý do |
|---|---|---|---|
| Số caption | 60.000 | 10.000 | Đội hạng 1 (Xiilab) chọn bản sau 7.000 mẫu |
| Ảnh | tối đa 384 px | 768 px, có phóng to | Giống lúc chạy test |
| $\eta_1$, $\eta_2$ | không có | 0,5 và 0,1 | Chọn lại trên tập kiểm chứng |
| LoRA, learning rate | hạng 16, $10^{-4}$ | giữ nguyên | Tránh đổi thêm biến số |
| Lưu checkpoint | mỗi 250 bước | mỗi 100 bước, tổng 625 bước | Để dừng sớm |
| Cách dùng | thay reranker chính | trọng số 0,5 ở bước 3 của M5 | Nếu model mới kém, 8B vẫn quyết định phần lớn |

**Chi phí ước tính.** Mỗi nhóm có 9 cặp (8 ảnh, thêm 1 cặp cho chiều ngược), tức 90.000 cặp. Lần trước đạt khoảng 53 cặp mỗi giây ở 384 px. Nếu 768 px chậm đúng 4 lần thì cần khoảng **1,9 giờ H100**. Con số này chưa gồm việc chạy M5 trên tập train và tính điểm model gốc. Ngân sách còn lại của đợt trước là 1,95 USD, nên nhiều khả năng không đủ.

### 9.5 Điều kiện đi tiếp

1. **Trước khi huấn luyện:** tập kiểm chứng phải xếp đúng M5 > M6 > M4 K50 > M4 SFT K50. `ucc-1f` và `ucc@s` hiện đều xếp sai M6. `ucc-2f` (mục 8.2) là ứng viên thay thế.
2. **Trước khi nộp:** M5 với 2B mới phải hơn M5 trên nửa B, khoảng tin cậy 95% nằm trên 0.
3. **Khi nộp:** chỉ đổi một thứ là reranker 2B.

### 9.6 Giới hạn và rủi ro

- **Có thể có rất ít lỗi để học.** Trên ảnh tổng hợp, pipeline đã gần bão hoà. Khi đó phần lớn tín hiệu sẽ đến từ ảnh song sinh.
- **Mức tăng tối đa ở bước 3 có hạn.** Trên `ucc-1f` và `ucc-2f`, bước 2B hiện tại gần như không đóng góp gì.
- **Điều kiện 1 dùng điểm server.** Đây là một dạng chọn lựa gián tiếp dựa trên test. Cần ghi rõ trong báo cáo, và chỉ dựa trên 4 phép so sánh nên dễ khớp ngẫu nhiên.
- **Luật thi.** Ảnh song sinh cho sẵn lấy từ metadata PAB2025 train. Cần hỏi ban tổ chức có được dùng không. Nếu không, chỉ dùng loại tìm bằng SigLIP2.

## 10. Bài học và câu hỏi còn mở

**Bài học**

1. Mỗi lần nộp chỉ đổi một thứ. M6 đổi hai thứ nên không biết vì sao giảm.
2. Khoảng tin cậy chỉ nói về nhiễu do chọn mẫu. Nó không nói `ucc` khác PAB2026 bao nhiêu.
3. Tăng ở bước 1 thường biến mất sau rerank. Ví dụ: sinh caption cho ảnh tăng 3,59 ở bước 1, nhưng chỉ còn 0,22 ở cuối.
4. Trộn thêm model có sẵn không còn cho mức tăng lớn. Cần thay đổi về phương pháp mới đáng tốn GPU và lượt nộp.
5. Tập kiểm chứng phải giống tập test ở loại quyết định khó nhất, không chỉ ở vẻ ngoài.
6. Trước khi thêm model, kiểm tra xem model hiện có đã nhận đủ thông tin chưa. Ảnh bị thu nhỏ là một ví dụ.
7. Không dùng nhãn PAB2025 test. Toàn bộ 1.978 ảnh test đó nằm nguyên trong gallery PAB2026.

**Câu hỏi còn mở**

| Câu hỏi | Ai trả lời |
|---|---|
| Gán ảnh trên toàn bộ caption test (M4, M5, M6) có bị coi là hậu xử lý bị cấm không? | Ban tổ chức |
| Có được dùng metadata PAB2025 train không? | Ban tổ chức |
| Mức tăng từ M1 lên M2 đến từ hai đầu mới hay từ ảnh song sinh? | Thí nghiệm tách từng phần |
| Vì sao `cap` bất đồng nhiều hơn hẳn trên PAB2026? | Chưa biết. Đã loại trừ văn phong và độ khó |

**Tự kiểm tra**

1. Vì sao phải lấy z-score trước khi trộn điểm reranker với điểm bước 1?
2. Trong ví dụ mục 4.4, nếu điểm của b giảm từ 1,8 xuống 0,2 thì caption nào nhường ảnh a?
3. Vì sao cộng cùng một hằng số vào mọi điểm trong nhóm không làm đổi $L_{\text{nhóm}}$?
4. Vì sao CH-SIA có thể tăng R@1 mà hầu như không đổi R@10?
5. Trong ví dụ mục 3.5, nếu $m_2 = +0{,}2$ thì kết quả của hai caption thay đổi thế nào?
6. Vì sao `ucc-1f` không thể cho biết bước gán ảnh có ích hay không?
7. Vì sao phóng to ảnh nhỏ và giữ nguyên ảnh lớn là hai thay đổi khác nhau?

## 11. Nguồn số liệu và cách cập nhật file này

| Phần | Nguồn |
|---|---|
| Mục 4 | `WORKLOG.md`, `docs/method.md`, `results/*.md` trên `main` (18fc5b7) |
| Mục 5 | `docs/drafts/v1.3/`, `WORKLOG.md` ngày 2026-12-21 |
| Mục 6 | `WORKLOG.md` trên `feat/m5-hybrid-8b-sinkhorn`; báo cáo trong `runs/m5/` (không có trên git) |
| Mục 7 | `WORKLOG.md` trên `feat/m5-zoom` (749f8ed) |
| Mục 3 và 8 | `thinking/evidence.py` (chạy trên CPU, khoảng 30 giây mỗi lệnh); bài báo: `thinking/lit-review/README.md`, nằm ở branch `docs/conventions-lit-review` |
| Ví dụ số ở mục 4.4 và 6.1 | Chạy bằng `src/assignment/chsia.py` và `src/assignment/price_rank.py` |

Khi có kết quả mới:

1. Thêm dòng vào bảng điểm ở mục 1.
2. Sửa trạng thái của branch.
3. Ghi quyết định và bằng chứng vào mục của branch đó.
4. Giữ lại kết quả âm, và ghi rõ phần nào chưa kiểm chứng.
