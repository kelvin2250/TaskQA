# Đánh Giá SOTA Từ Các Bài Toán Tương Đồng & Khung Chiến Lược Bài Báo (BLP-2027 Subtask 2B + Main Conference)

> **Truy xuất học thuật & Tuân thủ bản quyền (`AGENTS.md` Gate 3)**:
> Toàn bộ 47 công trình trong tài liệu này được truy xuất và kiểm chứng chéo qua `literature-search-arxiv`, `literature-search-openalex` và `huggingface-papers`. Vui lòng tham khảo điều khoản sử dụng API của arXiv (`https://info.arxiv.org/help/api/index.html`), điều khoản của OpenAlex (`https://help.openalex.org/`) và giấy phép riêng của từng bài báo/bộ dữ liệu/mô hình (`CC BY-NC-SA 4.0` cho `MultiNativQA`, `Apache 2.0` cho `Qwen2.5`/`Qwen3`/`Qwen3.5`, `Gemma Terms of Use` cho `Gemma`). Mỗi trích dẫn đều gắn nhãn `[Full-text verified]` hoặc `[Abstract-only]` kèm đường dẫn gốc ở Mục 4.

---

## 1. Năm Phát Hiện Cốt Lõi Khi Đối Chiếu SOTA Bên Ngoài Với Thực Nghiệm Nội Bộ (`51.66 -> 57.92`, Oracle `61.52`)

### 1.1. Tương tác ẩn giữa ChatML `<|im_end|>` và Phạt Lặp (`Engine v2.1` vs `Engine v2.3` trên cùng trọng số `c4_s1337_neft`)
- Kiểm định cặp trực tiếp trên cùng bộ trọng số `c4_s1337_neft.safetensors` (loại trừ 17 câu skip ranh giới trên `hi` và 1 câu trên `bn` ở `v2.1`):
  - **`bn` (`n=1,882`)**: `v2.1 = 55.46` (`26.3w`) $\to$ `v2.3 = 56.38` (`19.8w`) | **`Δ = +0.92`**
  - **`en` (`n=1,820`)**: `v2.1 = 60.54` (`35.3w`) $\to$ `v2.3 = 61.16` (`31.6w`) | **`Δ = +0.63`**
  - **`hi` (`n=1,269`)**: `v2.1 = 56.04` (`28.5w`) $\to$ `v2.3 = 56.28` (`22.6w`) | **`Δ = +0.24`**
  - **`as` (`n=157`, 0 skip ở cả hai bản)**: `v2.1 = 58.36` (`26.5w`, `BS-R = 57.36`) $\to$ `v2.3 = 57.88` (`21.2w`, `BS-R = 55.84`) | **`Δ = -0.49`**
- **Cơ chế chính xác**: Trong khung ChatML của `Qwen3`, token kết thúc lượt `<|im_end|>` (`151645`) xuất hiện sẵn **2 lần trong mọi prompt** (`system<|im_end|>` và `user<|im_end|>`). `RepetitionPenalty(1.08)` mặc định của HuggingFace ở `v2.1` phạt toàn bộ `input_ids`, dẫn tới hai hiệu ứng ngược chiều: **(a)** làm giảm logit các thực thể văn hóa nằm trong câu hỏi/exemplar khiến `bn` mất `-0.92`, `en` mất `-0.63`, `hi` mất `-0.24`, nhưng **(b)** vô tình chia logit dương của `<|im_end|>` cho `1.08` ngay từ câu đầu tiên, giữ cho `as_in` viết đủ 2 câu (`26.5w` thay vì dừng sớm ở `21.2w`)!
- **Can thiệp chuẩn xác (`EOSMinLengthLogitsProcessor`)**: Giữ nguyên `PromptSafeRepetitionPenalty` (không bao giờ phạt từ nội dung trong prompt), đồng thời **chỉ phạt nhẹ duy nhất token `END_ID` trước ngưỡng độ dài tối thiểu trên `as_in` (và câu giải thích dài `hi_in`)**. Không cần train lại mô hình nào, thu hồi ngay phần hụt `-0.49` F1 trên `as_in`.

### 1.2. Hình Học Phổ 280 Lớp LoRA (`Grassmann = 2.27%`): Vì Sao Cả `Linear`/`SLERP` Lẫn `Iso-C` Đều Hỏng, Còn `KnOTS-TIES` / `CT-Merging` Thắng
- Đo trực tiếp trên toàn bộ **280 lớp `lora.safetensors`** của `C1` (`s42`), `C4` (`s1337`) và `W3-T3` (`s2027`):
  - Góc cosine ma trận $\cos(\Delta W_{C1}, \Delta W_{C4}) = \mathbf{0.0123}$; độ chồng lấp không gian con Grassmann bên trái $\text{col}(B) = \mathbf{2.27\%}$, bên phải $\text{row}(A) = \mathbf{0.50\%}$ (gần như trực giao hoàn toàn do khởi tạo ngẫu nhiên Kaiming của $A_k$).
  - Ngoài ra, `W2-C1` (`Engine v2.0`) từng chạy với `MAX_NEW_TOKENS=192` và `MAX_TARGET_TOKENS=None` (nhiễm cắt cụt câu Indic), nên `Linear+NormPres` (`57.34`) và `SLERP` (`57.34`) kéo biên độ `C4` xuống `0.896×` và bơm nhiễu cắt cụt `C1` lên `0.422×` (`-0.58` Macro F1).
  - **Cảnh báo quan trọng chống bẫy SOTA (`Iso-C` / `Iso-CTS`, Marczak et al., 2025, `arXiv:2502.04959`)**: `Iso-C` được thiết kế để gộp **8 tác vụ rời rạc** (MNIST, EuroSAT, Cars...). Khi áp `Iso-C + NormPres` lên các LoRA **cùng tác vụ (`homologous`)** có phổ kỳ dị phân rã mạnh ($\sigma_1 \gg \sigma_{32}$), phép làm phẳng đẳng hướng trên $r_{\text{eff}} = 64..128$ **đè bẹp trị kỳ dị chính $\sigma_1$ xuống còn `0.394×` (`-60.6%`)** và thổi phồng nhiễu đuôi SGD (`sigma_32..64`) lên `1.568×`! Điều này khớp hoàn toàn với kết quả độc lập trong **`CT-Merging` (Ryum & Kang, 2026, `arXiv:2607.20561`, Bảng 1)**: `Iso-CTS` làm tụt điểm tác vụ tệ nhất xuống `44.07` (thấp hơn `KnOTS-TIES` `47.95`), trong khi chiếu đồng thuận `CT-Merging` kéo vọt lên `59.31` (`+15.24` điểm!).
  - **Hướng đi chuẩn cho cả Điểm Số & Bài Báo**:
    1. Với các checkpoint đã train (`Wave 4`): Khử nhiễu đuôi SVD nội bộ từng adapter (`r_keep = 20..24 / 32`, theo `OSRM` `arXiv:2505.22934`) rồi gộp các nhánh sạch (`C4 + S1 + T4`, hạ trọng số `C1` `v2.0`) bằng **`KnOTS-TIES` (`arXiv:2410.19735`)**, **`DELLA` (`arXiv:2406.11617`)** và **`CT-Merging` (`arXiv:2607.20561`)**.
    2. Với nhánh thực nghiệm đóng góp học thuật cho Paper: Khởi tạo **`PiSSA` (`arXiv:2404.02948`)** hoặc cố định ma trận $A$ chung **`LoRI` (`arXiv:2504.07448`)** để triệt tiêu độ lệch hệ quy chiếu (`gauge orthogonality`) ngay từ trước khi train!

### 1.3. Giải Mã Tối Ưu Thước Đo: `RankAvg-MBR` (`2411.03524`) + `CBMBR` (`2402.11197`) + `BM25-Gated Multi-View MBR`
- Theo **Kovacs, Deutsch, & Freitag (Google Research, 2024, `arXiv:2411.03524`)** và **FinNuE (`arXiv:2511.09997`)**, MBR đơn thước đo dễ overfit vào điểm mù của encoder (ví dụ BERTScore không nhạy sai lệch con số hoặc thiên vị câu trung bình chung chung); lấy **trung bình thứ hạng (`RankAvg`)** giữa thước đo ngữ nghĩa chính (`0.88 * Rank(Layer-9 BS-F_beta)`) và thước đo thực thể/từ vựng (`0.12 * Rank(Unicode ROUGE-L + Subject Overlap)`) vừa **tốn 0 giây GPU** vừa thắng có ý nghĩa thống kê ($p < 0.001$).
- Kết hợp thêm **Multi-View MBR (`MV-MBR`) có cổng BM25**: chỉ tách đa góc nhìn (`k=2` xuôi + `k=2` đảo thứ tự + `k=0` trọng số thấp) trên **100% tập `as_in` (`702` câu toàn bộ `dev+dev_test`, tốn `<6 phút` GPU nhưng quyết định `25%` điểm Macro!)** và các câu nhiễu truy xuất thấp (`raw_bm25 < 13.0`), tuyệt đối không pha `k=0` vào các câu `BM25 >= 16` nơi exemplar giữ thực thể địa phương chính xác.

### 1.4. Truy Xuất Hình Thái Học & Quy Luật "NhiễmTừ Vựng Họ Hàng Gần" (`bn_in` vs `hi_in -> as_in`)
- Kiểm tra trực tiếp tệp `as_bridge_train.jsonl` (`1,303` cặp câu hỏi–đáp tiếng Assam tổng hợp từ `W3-P0`) phát hiện một quy luật ngôn ngữ học cực kỳ đắt giá cho bài báo:
  - Nguồn gốc **`hi_in` (chữ Devanagari khác hệ chữ, `685` mẫu)** chỉ bị lẫn từ hư tiếng Bangla ở mức **`0.15%` (`1/685`) — đạt `99.85%` tiếng Assam thuần khiết** (tương đương tập gốc `train/as.jsonl` = `0.09%`).
  - Nguồn gốc **`bn_in` (cùng hệ chữ Bengali–Assamese, `618` mẫu)** bị rò rỉ từ hư tiếng Bangla tới **`4.21%` (`26/618` — cao gấp 28 lần!)**, trong đó phép thế cơ học `র -> ৰ` biến từ thuần Bangla `রয়েছে` thành từ giả-Assam `ৰয়েছে` lọt qua bộ lọc chữ viết thông thường!
  - Bổ sung bộ lọc từ hư đặc trưng Bangla (`STRICT_BANGLA_LEX_BANS`) làm sạch triệt để tập cầu nối, đồng thời cung cấp một phát hiện thực nghiệm sắc sảo (*Orthographic-Neighbor Lexical Bleed in Cross-Lingual Cultural Synthesis*).
- Với truy xuất exemplar cho tiếng Assam (ngôn ngữ chắp dính hậu tố `অসমৰ`/`অসমত`/`অসমলৈ` khiến `65%` câu hỏi có `BM25 < 11`), kết hợp **`Word BM25 + Character 3–5-gram BM25 RRF`** (0 MB cần stage thêm) hoặc tận dụng ngay encoder `IndicBERTv2` / `BanglaBERT` đã có sẵn offline trong `blp27-scorers` (theo hướng `Simorgh`, SemEval-2026 Task 7 `arXiv:2605.27636`).

### 1.5. Vì Sao Nhiều Phương Pháp SOTA Ở Shared Task Khác KHÔNG Phù Hợp Cho BLP-2027 Subtask 2B
- **`SemEval-2026 Task 7` (`BLEnD` SAQ, `arXiv:2605.02601`)**: Đòi đáp án thực thể ngắn `1–3 từ`, cấm fine-tune/few-shot và chấm Exact Match. Áp nguyên xi chiến lược trả lời ngắn hoặc RAG mở không kiểm soát của họ vào `MultiNativQA` (đáp án đoạn văn `25–40 từ` kiểu Google PAA, chấm Layer-9 BERTScore) làm sập `BS-R` (đã chứng minh thực nghiệm ở `W3-smoke-qwen3-14b-rag = 40.32`).
- **Steering Vector đa ngôn ngữ trên `FLORES` (`DFKI-MLT`, `arXiv:2605.23069`), `DoLa` (`arXiv:2309.03883`), và Dịch-khi-suy-luận (`Translate-Test`)**: `CulTrace` (`arXiv:2508.08879`) và `Dual-Evaluation` (`ACL 2025, arXiv:2505.24635`) chứng minh tri thức văn hóa địa phương được kích hoạt mạnh nhất khi **ngôn ngữ truy vấn khớp bản địa (`Cultural-Linguistic Synergy`)** và hội tụ ở các lớp cuối; can thiệp tầng sớm hoặc dịch sang tiếng Anh làm gãy văn phong PAA bản địa và rơi điểm chữ viết (`Script`).
- **Chọn nhãn `MBR-KD` trực tiếp bằng `BS-F1` với nhãn gốc ngắn trên `train`**: Vì `26.8%` câu `hi_in` trong `train` dài `<=10 từ` (`14.6%` chỉ `1–4 từ`), chọn ứng viên theo `argmax BS-F1(y_k, y*)` sẽ chấm điểm `~0.90` cho mảnh câu cụt 3 từ và phạt câu đầy đủ 35 từ xuống `~0.44`! Nếu làm sạch nhãn ngắn (`Refurbishment`), bắt buộc chỉ ràng buộc **`BS-R(y_refurb, y*) >= 0.88` (Recall-only)** kèm kiểm chứng bảo toàn số liệu.

---

## 2. Bảng Phán Quyết Của Orchestrator: Phân Hạng Thực Thi (`Go / Conditional / Kill`)

| Hạng | Phương pháp | Quyết định của Orchestrator | Tác động kỳ vọng (`ΔBS-F1`) | Giá trị cho Bài Báo (Paper Value) |
| :---: | :--- | :---: | :---: | :--- |
| **Tier 1A** | **Hiệu chỉnh ngưỡng dừng mềm `EOSMinLength` riêng cho `as_in` (chỉ trên `END_ID`, giữ nguyên `PromptSafeRepetitionPenalty`)** | **GO NGAY (0h train, gộp vào `W4-G1/G2`)** | **`+0.12` đến `+0.25`** Macro (`+0.45+` trên `as_in`) | Phát hiện kỹ thuật-cơ chế rất thú vị về tương tác giữa special token của ChatML và bộ phạt lặp trong sinh văn bản đa ngôn ngữ. |
| **Tier 1B** | **`RankAvg + Centroid CULTURA-MBR` (`2411.03524` + `2402.11197`) tinh chỉnh offline trên `dev_mbr_cands.jsonl` + `MV-MBR` cho `as_in`** | **GO NGAY (`<10s` CPU tune + `<6m` GPU cho `as_in`)** | **`+0.45` đến `+0.85`** | Đóng góp phương pháp suy luận đơn mô hình có cơ sở lý thuyết chặt chẽ (khử thiên lệch đơn thước đo + khử nhiễu sao chép thực thể từ few-shot). |
| **Tier 1C** | **Gộp phổ khử nhiễu đuôi SVD (`Top-r_keep` + `KnOTS-TIES` / `CT-Merging` `2607.20561`) trên các quỹ đạo sạch (`C4 + S1 + T4`)** | **GO NGAY trong `W4-G1`** *(loại `W3-T3` nếu `W4-G0` bị lệch tag prompt; hạ `C1` `v2.0`)* | **`+0.25` đến `+0.55`** | **Trụ cột đóng góp khoa học số 1 của bài báo**: phân tích phổ 280 lớp (`Grassmann = 2.27%`) giải thích trọn vẹn vì sao cả `Linear`/`SLERP` lẫn `Iso-C` thất bại và cách khắc phục. |
| **Tier 1D** | **Đối chứng Đa Kiến Trúc LLM Độc Lập (`Qwen2.5` vs `Qwen3` vs `Gemma-4-31B` vs `Qwen3.5-27B` vs `Sarvam-30B`) trên cùng công thức `Engine v2.3`** | **ĐANG TRIỂN KHAI (`W4-X3/X4/X5`)** | Tiềm năng vượt `58.0+` đơn mô hình (đặc biệt `Gemma-4-31B` & `Sarvam-30B` 262k vocab Indic) | Chứng minh phương pháp tổng quát hóa xuyên 4 họ kiến trúc (Dense Transformer, Hybrid Gated-DeltaNet, Indic MoE, Multimodal-stripped LM) — điều kiện vàng cho bài hội nghị lớn. |
| **Tier 2A** | **`Word + Char 3–5-gram BM25 RRF` + lọc sạch từ hư Bangla (`STRICT_BANGLA_LEX_BANS`) cho cầu nối tiếng Assam** | **CONDITIONAL GO** (chạy probe `TRAIN=False` 20 phút trên `dev` trước để kiểm tra lệch phân phối train/test) | **`+0.15` đến `+0.45`** (`+1.0+` trên `as_in`) | Đóng góp ngôn ngữ học rõ nét cho nhóm ngôn ngữ Ấn-Arya ít tài nguyên (chắp dính hậu tố Assam + quy luật rò rỉ từ vựng chữ viết láng giềng `4.21%` vs `0.15%`). |
| **Tier 2B** | **Thí nghiệm kiểm chứng `LoRI` (cố định $A$ chung, `2504.07448`) hoặc `PiSSA` (`2404.02948`) cho bài báo chính** | **DÀNH CHO BẢNG ABLATION BÀI BÁO (nếu dư slot sau Wave 4)** | **`+0.20` đến `+0.40`** khi gộp đa seed | Khép kín vòng lặp lý thuyết cho Paper: chứng minh cố định hệ quy chiếu không gian con từ đầu giúp phép gộp tuyến tính không còn bị triệt tiêu! |
| **KILL** | **`Iso-C` làm phẳng trị kỳ dị, `Translate-Test`, `FLORES` Activation Steering, `DoLa`, RAG Wikipedia không cổng chặn, `MBR-KD` bám nhãn gốc ngắn** | **LOẠI BỎ TUYỆT ĐỐI** | **`-0.50` đến `-17.0` điểm** | Đưa vào mục *Negative Results & Diagnostic Analysis* của bài báo với số liệu thực chứng rõ ràng. |

---

## 3. Chiến Lược Xuất Bản Kép Đúng Quy Chế Lưu Trữ ACL Anthology (`Dual-Track Publication Blueprint`)

> **Lưu ý quan trọng về quy chế ACL / ARR**: Theo `external/blp27_task2/README.md`, bài System Paper của BLP-2027 @ NAACL 2027 **có lưu trữ chính thức (archival) trên ACL Anthology** (Hạn nộp: **15/02/2027**; Thông báo: **26/03/2027**; Camera-ready: **16/04/2027**). Do đó **tuyệt đối không nộp song song trùng lặp** cùng lúc sang ARR, mà triển khai theo **lộ trình 2 chặng nối tiếp hợp lệ 100%**:

### Chặng 1 — Bài System Paper 4 Trang (Mục tiêu *Best System Paper* tại BLP-2027 @ NAACL 2027)
- **Câu chuyện xuyên suốt (không liệt kê mẹo rời rạc)**: *"Giải quyết nghịch lý Recall văn hóa dưới ràng buộc Một Mô Hình Đa Ngôn Ngữ Duy Nhất (`Single-Model Constraint`) thông qua Đồng bộ Phân phối Độ dài–Vùng miền, Hợp nhất LoRA Khử nhiễu Không gian con và Giải mã MBR Hiệu chỉnh Thước đo."*
- **4 bảng biểu cốt lõi đã/đang khóa số liệu thực tế**:
  1. **Bảng 1 (Forensics)**: Độ lệch độ dài `train -> dev` (`hi_in` `23w -> 36w`), rò rỉ từ vựng `bn_in` (`4.21%`) vs `hi_in` (`0.15%`) khi tổng hợp `as_in`, và hiệu ứng `<|im_end|>` trong ChatML.
  2. **Bảng 2 (Ablation Ladder có 95% Paired Bootstrap CI)**: Từ `51.66` (`E1`) $\to$ `55.32` (`BM25 Exemplars`) $\to$ `55.68` (`Assamese Upsampling`) $\to$ `57.26` (`Qwen3-14B + CLEAN_TRAIN`) $\to$ `57.92` (`NEFTune + Skip-Free Prompt-Safe Engine v2.3`) $\to$ **`58.5+` (`Denoised KnOTS/CT-Merge + RankAvg CULTURA-MBR`)**.
  3. **Bảng 3 (Cross-Architecture Generalization)**: So sánh công bằng cùng một công thức huấn luyện trên `Qwen2.5-7B/14B`, `Qwen3-14B/32B`, `Gemma-4-31B-IT`, `Qwen3.5-27B` và `Sarvam-30B`.
  4. **Bảng 4 (Subspace Merging & Negative Results)**: Đối chứng `Linear` (`57.34`), `SLERP` (`57.34`), `Norm-KnOTS` (`57.91`, `as=58.64`), `3-way/4-way CT-KnOTS`, cùng phân tích thất bại của RAG mở (`40.32`) và `Engine v2.2` (`55.21`).

### Chặng 2 — Bài Hội Nghị Chính 8 Trang Qua ARR (EMNLP 2027 / ACL 2028 — Nộp Sau Tháng 3/2027, Trích Dẫn Chặng 1 & Mở Rộng `>=50%` Nội Dung Mới)
- **Định hướng đề tài mạnh nhất**:
  > *"Subspace Gauge Alignment and Multi-View Metric-Calibrated Decoding for Single-Model Multilingual Cultural Generation"*
- **Phần mở rộng mới (`>=50%`) vượt hẳn khuôn khổ cuộc thi**:
  1. Chứng minh lý thuyết & đo đạc phổ kỳ dị 280 lớp giải thích hiện tượng trực giao không gian con (`Grassmann < 2.5%`) của LoRA Kaiming trên mô hình sinh đa ngôn ngữ, đối chiếu trực tiếp với khởi tạo căn chỉnh hệ quy chiếu (`LoRI` / `PiSSA`) và phép gộp khử nhiễu chiếu đồng thuận (`CT-KnOTS`).
  2. Mở rộng thực nghiệm sang **3 bộ chuẩn văn hóa đa ngôn ngữ bên ngoài** (`CaLMQA` `arXiv:2406.17761`, `XLQA` `EMNLP 2025 arXiv:2508.16139`, `BLEnD` `NeurIPS 2024 arXiv:2406.09948`) và chấm song song bằng cả `BERTScore` lẫn thước đo tất định đa chiều `OmniScore` (`Alam et al., 2026, arXiv:2604.05083`).

---

## 4. Danh Mục 47 Bài Báo Đã Kiểm Chứng Nguồn (`arXiv` / `OpenAlex` / `ACL Anthology`)

1. Ousidhoum et al. (2026) `[Full-text verified]` — *SemEval-2026 Task 7: Everyday Knowledge Across Diverse Languages and Cultures*: https://arxiv.org/abs/2605.02601 | https://openalex.org/W7166839344
2. Al Ghussin et al. (2026) `[Full-text verified]` — *DFKI-MLT at SemEval-2026 Task 7: Steering Multilingual Models Towards Cultural Knowledge*: https://arxiv.org/abs/2605.23069
3. Tekanlou, Bakhtiyarzadeh, & Razmara (2026) `[Full-text verified]` — *Simorgh at SemEval-2026 Task 7: Region-Aware Hybrid Retrieval for Low-Resource Cultural Reasoning*: https://arxiv.org/abs/2605.27636
4. Bogdanova et al. (2026) `[Full-text verified]` — *FLANS at SemEval-2026 Task 7: RAG with Open-Sourced Smaller LLMs*: https://arxiv.org/abs/2603.01910
5. Alam, Bhatia, Laskar, & Chowdhury (2026) `[Full-text verified]` — *Beyond LLM-as-a-Judge: Deterministic Metrics for Multilingual Generative Text Evaluation (OmniScore)*: https://arxiv.org/abs/2604.05083
6. Hasan et al. (2025) `[Full-text verified]` — *NativQA: Multilingual Culturally-Aligned Natural Query for LLMs* (Findings of ACL 2025): https://arxiv.org/abs/2407.09823 | https://aclanthology.org/2025.findings-acl.770/
7. Alam, Hasan, Laskar, et al. (2025) `[Full-text verified]` — *NativQA Framework: Enabling LLMs and VLMs with Native, Local, and Everyday Knowledge*: https://arxiv.org/abs/2504.05995 | https://openalex.org/W4416530240
8. Ryum & Kang (2026) `[Full-text verified]` — *CT-Merging: Consensus Directions and Task-Specific Scaling for LoRA Adapter Merging*: https://arxiv.org/abs/2607.20561
9. Zhang & Zhou (2025) `[Full-text verified]` — *Unraveling LoRA Interference: Orthogonal Subspaces for Robust Model Merging (OSRM)*: https://arxiv.org/abs/2505.22934
10. Stoica et al. (2025) `[Full-text verified]` — *Model Merging with SVD to Tie the Knots (KnOTS)* (ICLR 2025): https://arxiv.org/abs/2410.19735
11. Marczak et al. (2025) `[Full-text verified]` — *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces (Iso-C / Iso-CTS)*: https://arxiv.org/abs/2502.04959
12. Gargiulo et al. (2025) `[Full-text verified]` — *Task Singular Vectors: Reducing Task Interference in Model Merging (TSV-Merge)* (CVPR 2025): https://arxiv.org/abs/2412.00081
13. Deep, Bhardwaj, & Poria (2024) `[Full-text verified]` — *DELLA-Merging: Magnitude-Based Sampling*: https://arxiv.org/abs/2406.11617
14. Yu et al. (2024) `[Full-text verified]` — *Language Models are Super Mario (DARE)* (ICML 2024): https://arxiv.org/abs/2311.03099
15. Yadav et al. (2023) `[Full-text verified]` — *TIES-Merging: Resolving Interference When Merging Models* (NeurIPS 2023): https://arxiv.org/abs/2306.01708
16. Jang, Yun, & Han (2024) `[Full-text verified]` — *Model Stock: All we need is just a few fine-tuned models* (ECCV 2024): https://arxiv.org/abs/2403.19522
17. Prabhakar et al. (2025) `[Full-text verified]` — *LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks (Learnable CAT)* (COLING 2025): https://arxiv.org/abs/2410.13025
18. Tian et al. (2024) `[Full-text verified]` — *HydraLoRA: An Asymmetric LoRA Architecture for Efficient Fine-Tuning* (NeurIPS 2024): https://arxiv.org/abs/2404.19245
19. Zhang, You, Panda, & Goldstein (2025) `[Full-text verified]` — *LoRI: Reducing Cross-Task Interference in Multi-Task Low-Rank Adaptation* (COLM 2025): https://arxiv.org/abs/2504.07448
20. Meng, Wang, & Zhang (2024) `[Full-text verified]` — *PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models* (NeurIPS 2024): https://arxiv.org/abs/2404.02948
21. Huang et al. (2024) `[Abstract-only]` — *EMR-Merging: Tuning-Free High-Performance Model Merging* (NeurIPS 2024): https://arxiv.org/abs/2405.17461
22. Lu et al. (2024) `[Abstract-only]` — *Twin-Merging: Dynamic Integration of Modular Expertise in Model Merging* (NeurIPS 2024): https://arxiv.org/abs/2406.15479
23. Kovacs, Deutsch, & Freitag (2024) `[Full-text verified]` — *Mitigating Metric Bias in Minimum Bayes Risk Decoding*: https://arxiv.org/abs/2411.03524
24. Deguchi et al. (2024) `[Full-text verified]` — *Centroid-Based Efficient Minimum Bayes Risk Decoding (CBMBR)* (Findings of ACL 2024): https://arxiv.org/abs/2402.11197
25. Finkelstein et al. (2024) `[Full-text verified]` — *MBR and QE Finetuning: Training-time Distillation of the Best and Most Expensive Decoding Methods* (ICLR 2024): https://arxiv.org/abs/2309.10966
26. Sessa et al. (2024) `[Full-text verified]` — *BOND: Aligning LLMs with Best-of-N Distillation* (NeurIPS 2024): https://arxiv.org/abs/2407.14622
27. Wu et al. (2024) `[Full-text verified]` — *Self-Play Preference Optimization for Language Model Alignment (SPPO)* (NeurIPS 2024): https://arxiv.org/abs/2405.00675
28. Meng, Xia, & Chen (2024) `[Full-text verified]` — *SimPO: Simple Preference Optimization with a Reference-Free Reward* (NeurIPS 2024): https://arxiv.org/abs/2405.14734
29. Xu et al. (2024) `[Full-text verified]` — *Contrastive Preference Optimization (CPO)* (ICML 2024): https://arxiv.org/abs/2401.08417
30. Guo et al. (2025) `[Full-text verified]` — *CARE: Multilingual Human Preference Learning for Cultural Awareness* (EMNLP 2025): https://arxiv.org/abs/2504.05154
31. Jauregi Unanue, Parnell, & Piccardi (2021) `[Abstract-only]` — *BERTTune: Fine-Tuning Neural Machine Translation with BERTScore* (ACL 2021): https://arxiv.org/abs/2106.02208
32. Huang, Lee, & Chou (2025) `[Abstract-only]` — *FinNuE: Exposing the Risks of Using BERTScore for Numerical Semantic Evaluation*: https://arxiv.org/abs/2511.09997
33. Arora et al. (2024) `[Full-text verified]` — *CaLMQA: Exploring Culturally Specific Long-Form Question Answering across 23 Languages*: https://arxiv.org/abs/2406.17761
34. Singh et al. (2024) `[Abstract-only]` — *IndicGenBench: A Multilingual Benchmark to Evaluate Generation Capabilities of LLMs on Indic Languages* (ACL 2024): https://arxiv.org/abs/2404.16816
35. Myung et al. (2024) `[Full-text verified]` — *BLEnD: A Benchmark for LLMs on Everyday Knowledge in Diverse Cultures and Languages* (NeurIPS 2024): https://arxiv.org/abs/2406.09948
36. Chen et al. (2024) `[Full-text verified]` — *M3-Embedding (BGE-M3)*: https://arxiv.org/abs/2402.03216
37. Lin et al. (2024) `[Full-text verified]` — *RA-DIT: Retrieval-Augmented Dual Instruction Tuning* (ICLR 2024): https://arxiv.org/abs/2310.01352
38. Zhang et al. (2024) `[Full-text verified]` — *RAFT: Adapting Language Model to Domain Specific RAG* (COLM 2024): https://arxiv.org/abs/2403.10131
39. Shi et al. (2024) `[Full-text verified]` — *Trusting Your Evidence: Context-Aware Decoding (CAD)* (NAACL 2024): https://arxiv.org/abs/2305.14739
40. Chuang et al. (2024) `[Full-text verified]` — *DoLa: Decoding by Contrasting Layers Improves Factuality in LLMs* (ICLR 2024): https://arxiv.org/abs/2309.03883
41. Wendler et al. (2024) `[Full-text verified]` — *Do Llamas Work in English? On the Latent Language of Multilingual Transformers* (ACL 2024): https://arxiv.org/abs/2402.10588
42. Yu et al. (2025) `[Full-text verified]` — *CulTrace: Tracing Internal Cultural Reasoning in Large Language Models*: https://arxiv.org/abs/2508.08879
43. Zhang, Liao, & Feng (2025) `[Full-text verified]` — *Cross-Lingual Transfer of Cultural Knowledge: An Asymmetric Phenomenon* (ACL 2025): https://arxiv.org/abs/2506.01675
44. Ying et al. (2025) `[Full-text verified]` — *Disentangling Language and Culture for Evaluating Multilingual LLMs* (ACL 2025): https://arxiv.org/abs/2505.24635 | https://aclanthology.org/2025.acl-long.1082/
45. Mor-Lan, Goldman, Eyal, & Bar (2026) `[Full-text verified]` — *Location Not Found: Exposing Implicit Local and Global Biases in Multilingual LLMs* (ACL 2026): https://arxiv.org/abs/2604.19292
46. Roh, Ju, & Lee (2025) `[Full-text verified]` — *XLQA: A Benchmark for Locale-Aware Multilingual Open-Domain Question Answering* (EMNLP 2025): https://arxiv.org/abs/2508.16139
47. Xu, Leng, Yu, & Xiong (2025) `[Full-text verified]` — *Self-Pluralising Culture Alignment for Large Language Models (CultureSPA)* (NAACL 2025): https://arxiv.org/abs/2410.12971 *(cùng các bài bổ trợ: `CultureLLM` https://arxiv.org/abs/2402.10946, `CultureBank` https://arxiv.org/abs/2404.15238 `[Abstract-only]`, `CultureSynth` https://arxiv.org/abs/2509.10886, `Dang & Masud 2026` https://arxiv.org/abs/2605.26365, `Pawar et al. 2025` https://doi.org/10.1162/coli.a.14 `[Abstract-only]`).*
