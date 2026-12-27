# Review tài liệu: tìm ảnh người theo mô tả, từ ảnh tổng hợp sang ảnh thật

Ngày review: 2026-12-27. Kết luận được dùng trong [design_notes_vi.md](../design_notes_vi.md), mục 3 và mục 8.

## Cách chọn 30 bài

1. Tìm trên arXiv theo 15 truy vấn, thêm các tìm kiếm web. Đã thu 145 bài.
2. Đọc abstract của khoảng 40 bài ứng viên.
3. Giữ 30 bài, theo hai tiêu chí:
   - Làm trên **đúng bộ dữ liệu này** (8 bài), kể cả bài mới và ít trích dẫn.
   - Hoặc là bài nền tảng, được trích dẫn nhiều, cho đúng một quyết định trong pipeline.

**Mức độ đọc:** ● đọc phần phương pháp và bảng kết quả trong mã nguồn; ○ đọc abstract và các đoạn liên quan. Không bài nào được chạy lại. Số trích dẫn lấy từ Semantic Scholar ngày 2026-12-27.

**Tải mã nguồn:** `python thinking/lit-review/fetch_sources.py` (134 MB, cần Python 3.12, hoặc bản cũ hơn đã có `tarfile.data_filter`). Mã nguồn thuộc bản quyền tác giả nên thư mục `sources/` không đưa lên git.

## A. Cùng bộ dữ liệu (8 bài)

| Bài | Nơi đăng | Trích dẫn | Điểm chính | Ý nghĩa với chúng ta |
|---|---|---|---|---|
| ● [PAB / CMP](https://arxiv.org/abs/2411.17776), Yang và cộng sự | ICCV 2025 | 21 | Ảnh test là 989 cặp cắt trước và sau sự cố trong cùng video OOPS! | Giải thích vì sao gán ảnh hiệu quả và lỗi còn lại nằm ở đâu |
| ○ [AI City lần thứ 10](https://arxiv.org/abs/2608.17044), Tang và cộng sự | ECCVW 2026 | 14 | Tổng kết: đội tốt kết hợp embedding mạnh, rerank theo hành động và mẫu âm khó | Bối cảnh bảng xếp hạng |
| ● [FaLCon](https://arxiv.org/abs/2608.09474), Pham và cộng sự | ECCVW 2026 | 1 | Ba bộ chấm khác loại: 90,5–91,3 mAP khi dùng riêng, 95,41 khi kết hợp | Tín hiệu khác loại bổ sung nhau; bộ chấm "điền từ" tập trung vào động từ |
| ● [SMART Lab](https://arxiv.org/abs/2610.31930), Denteh và cộng sự | arXiv 2026 | 1 | LoRA cho reranker 8B giảm 0,23; model 30B giảm 0,32; train với caption viết lại giảm 7,21 | Bằng chứng mạnh nhất chống lại việc fine-tune thêm |
| ● [ActPair](https://arxiv.org/abs/2608.23503), Nguyen và cộng sự | ECCVW 2026 | 1 | Cùng model 9B: so từng cặp ảnh hơn chấm từng ảnh 4,75 điểm R@1 | Cơ sở của Hướng 3 |
| ● [SCOUT](https://arxiv.org/abs/2609.19483), Traoré và cộng sự | ECCVW 2026 | 1 | Kết quả nội bộ có khi sai chiều so với server; tín hiệu khác biệt nên cộng, không nên thay | Quy tắc "cộng, không thay" ở Hướng 3 |
| ○ [SSDC](https://arxiv.org/abs/2604.23282), Xie và cộng sự | ACL 2026 | 6 | Tư thế giống nhau có thể là hành động khác nhau | Loại lỗi cần sửa là hành động, không phải quần áo |
| ○ [AnomalyLMM](https://arxiv.org/abs/2509.04376), Ju và cộng sự | arXiv 2025 | 5 | Che động từ và màu sắc rồi yêu cầu model điền lại từ ảnh | Phương án thay cho `cap`: chỉ chấm các từ phân biệt được |

## B. Tìm người theo mô tả (4 bài)

| Bài | Nơi đăng | Trích dẫn | Điểm chính | Ý nghĩa với chúng ta |
|---|---|---|---|---|
| ○ [IRRA](https://arxiv.org/abs/2303.12501), Jiang và Ye | CVPR 2023 | 434 | Học quan hệ giữa từ và vùng ảnh bằng bài toán che từ | Baseline chuẩn; thiết kế cho ngoại hình, chưa nhắm tới hành động |
| ○ [APTM](https://arxiv.org/abs/2306.02898), Yang và cộng sự | ACM MM 2023 | 230 | 1,5 triệu cặp ảnh tổng hợp giúp huấn luyện trước | Ảnh tổng hợp có ích ở bước 1, nơi model gốc còn yếu |
| ○ [MLLM cho ReID](https://arxiv.org/abs/2405.04940), Tan và cộng sự | CVPR 2024 | 112 | Caption do model sinh có mẫu câu lặp, làm model học tủ mẫu câu | Nếu viết lại caption thì dùng nhiều mẫu câu chung |
| ○ [CRST](https://arxiv.org/abs/2606.30458), Qian và cộng sự | ACM MM 2026 | 0 | Gallery lẫn nhiều độ phân giải làm thứ hạng mất ổn định | Cùng hiện tượng với gallery PAB2026 |

## C. Model nền và cách thích nghi (4 bài)

| Bài | Nơi đăng | Trích dẫn | Điểm chính | Ý nghĩa với chúng ta |
|---|---|---|---|---|
| ○ [SigLIP 2](https://arxiv.org/abs/2502.14786), Tschannen và cộng sự | arXiv 2025 | 1.922 | Model ảnh–chữ dùng cho bước 1 | Nền của M1 và M2 |
| ● [Qwen3-VL-Embedding và Reranker](https://arxiv.org/abs/2601.04720), Li và cộng sự | arXiv 2026 | 436 | Tối đa 1.280 token mỗi ảnh; thêm token thì tốt hơn, giảm nhẹ ở mức cao nhất | Cơ sở của Hướng 1 |
| ○ [LoRA](https://arxiv.org/abs/2106.09685), Hu và cộng sự | ICLR 2022 | 28.897 | Chỉ học phần cập nhật hạng thấp | Cho phép nhân phần cập nhật với một hệ số |
| ● [WiSE-FT](https://arxiv.org/abs/2109.01903), Wortsman và cộng sự | CVPR 2022 | 1.246 | Trộn trọng số gốc và fine-tune, khuyên dùng hệ số 0,5 | Phép thử rẻ cho `m3ft_r16` trước khi train mới |

## D. Rerank và mẫu âm khó (7 bài)

| Bài | Nơi đăng | Trích dẫn | Điểm chính | Ý nghĩa với chúng ta |
|---|---|---|---|---|
| ○ [LCE](https://arxiv.org/abs/2101.08751), Gao, Dai và Callan | ECIR 2021 | 208 | Lấy mẫu âm từ chính bộ truy hồi đang dùng | Mẫu âm của `m3ft_r16` lấy từ SigLIP2 gốc, không phải từ pipeline thật |
| ○ [UniME-V2](https://arxiv.org/abs/2510.13515), Gu và cộng sự | AAAI 2026 | 60 | Model lớn chấm điểm mềm để lọc mẫu âm sai | Cách tránh gán nhầm ảnh đúng thành ảnh sai |
| ○ [LamRA](https://arxiv.org/abs/2412.01720), Liu và cộng sự | CVPR 2025 | 158 | Sau khi train, chấm từng ảnh và chấm cả danh sách ngang nhau | Bằng chứng ngược với Hướng 3 |
| ○ [Chưng cất hay tương phản](https://arxiv.org/abs/2507.08336), Xu và cộng sự | AACL Findings 2025 | 19 | Học từ model lớn hơn thường tốt hơn học từ nhãn, kể cả ngoài miền | Nếu train lại 2B, nên học theo điểm của 8B |
| ○ [Bag-of-words](https://arxiv.org/abs/2210.01936), Yuksekgonul và cộng sự | ICLR 2023 | 908 | Model ảnh–chữ kém về quan hệ và thứ tự từ | Vì sao bước 1 dễ nhầm "ai làm gì" |
| ○ [VQAScore](https://arxiv.org/abs/2404.01291), Lin và cộng sự | ECCV 2024 | 720 | Xác suất trả lời "Yes" đo độ khớp tốt hơn CLIPScore | Cơ sở của điểm "yes trừ no" |
| ○ [Thiên kiến ngôn ngữ](https://arxiv.org/abs/2306.01879), Lin và cộng sự | ICML 2024 | 67 | Xác suất sinh caption bị lệch bởi độ phổ biến của câu | Với tìm ảnh theo caption, phần lệch này triệt tiêu; không giải thích được lỗi của M6 |

## E. Ghép cặp một–một (3 bài)

| Bài | Nơi đăng | Trích dẫn | Điểm chính | Ý nghĩa với chúng ta |
|---|---|---|---|---|
| ○ [Sinkhorn](https://arxiv.org/abs/1306.0895), Cuturi | NeurIPS 2013 | 6.560 | Ghép cặp có entropy, giải nhanh bằng lặp | Nền của bước tính giá ảnh |
| ○ [QB-Norm](https://arxiv.org/abs/2112.12777), Bogolin và cộng sự | CVPR 2022 | 176 | Ràng buộc trên toàn bộ caption test là không thực tế; có thể dùng một ngân hàng caption riêng | Đường lui nếu ban tổ chức cấm gán ảnh |
| ○ [NCL](https://arxiv.org/abs/2212.11790), Park và cộng sự | EMNLP 2022 | 15 | Khi dữ liệu là một–một, tổng xác suất mỗi ảnh nên bằng 1 | Cùng lập luận với mục 3.5 |

## F. Khi train và test khác nhau (4 bài)

| Bài | Nơi đăng | Trích dẫn | Điểm chính | Ý nghĩa với chúng ta |
|---|---|---|---|---|
| ○ [FixRes](https://arxiv.org/abs/1906.06423), Touvron và cộng sự | NeurIPS 2019 | 519 | Kích thước vật thể lúc train và test lệch nhau làm giảm độ chính xác | Cơ sở của Hướng 1 |
| ○ [Agreement-on-the-line](https://arxiv.org/abs/2206.13089), Baek và cộng sự | NeurIPS 2022 | 142 | Mức đồng thuận giữa các model dự báo được độ chính xác ngoài miền | Không dùng được ở đây: cần output trên tập test, luật cấm |
| ○ [DomainBed](https://arxiv.org/abs/2007.01434), Gulrajani và Lopez-Paz | ICLR 2021 | 1.798 | Cách chọn model là một phần của phương pháp | Cơ sở của Hướng 2 |
| ○ [Hiệu chỉnh xác suất](https://arxiv.org/abs/1706.04599), Guo và cộng sự | ICML 2017 | 13.141 | Mạng hiện đại thường quá tự tin | Điểm giãn mạnh của `m3ft_r16` là một ví dụ |

## Các bài mâu thuẫn nhau ở đâu

| Câu hỏi | Ủng hộ | Phản đối | Cách hiểu của chúng tôi |
|---|---|---|---|
| Có nên fine-tune trên ảnh tổng hợp? | APTM, M1 và M2 của team | SMART Lab, `m3ft_r16` của team | Có ích khi model gốc còn yếu, có hại khi model gốc đã mạnh |
| So nhiều ảnh cùng lúc có tốt hơn? | ActPair (không train) | LamRA (đã train), thử nghiệm 2B của team | Có thể chỉ có ích với model đủ lớn và cặp ảnh rất giống nhau. Chưa kiểm chứng |
| Tập kiểm chứng nội bộ có đáng tin? | SMART Lab chọn mọi tham số trên ảnh tổng hợp | SCOUT, `ucc` của team | Dùng để biết chiều, không dùng để đoán độ lớn |
