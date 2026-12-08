# Kế Hoạch Nghiên Cứu & Thực Nghiệm Chuyên Biệt Cho Ràng Buộc Single-Model `<= 14.0B` (BLP-2027 Subtask 2B)

- **Trạng thái**: **CHỜ PHÊ DUYỆT (`PENDING USER APPROVAL` — chưa sửa mã nguồn, chưa đẩy job GPU Kaggle)**
- **Mục tiêu kép**:
  1. **Đánh bại sâu Top 1 EvalAI (`Learners ((mix_v7)) = 0.5634` / `56.34`)** và **vượt qua cả kỷ lục nội bộ `30.7B` (`W4-X8 = 60.24` `dev` / `0.5769` `dev_test`)** bằng **1 mô hình đa ngôn ngữ duy nhất `<= 14.0B` tham số vật lý** (`bn`, `en`, `as`, `hi`).
  2. **Đóng góp khoa học xuất bản bài báo hội nghị (`NAACL 2027 BLP` & `ACL/EMNLP` qua `ARR`)**: Chứng minh một hệ thống đơn mô hình `<= 14.0B` tối ưu hóa từ dữ liệu, truy xuất tri thức văn hóa có cổng, hợp nhất không gian con trực giao `Rank-128 Iso-C`, học tăng cường đồng thuận `HC-Dr. GRPO` và tổng hợp đồng thuận có cổng thước đo `Pareto-Safe GenMBR` đánh bại các mô hình `24B–33B`.
- **Ngân sách hạ tầng hiện có**: **`137.5 giờ` `NVIDIA RTX PRO 6000` (96GB VRAM, `--profile rtx`)** trên 7 tài khoản Kaggle (`default: 22.9h`, `acc6: 23.0h`, `acc4: 22.1h`, `acc5: 22.1h`, `acc2: 20.4h`, `acc7: 19.6h`, `acc3: 7.4h`).
- **Kỷ luật dữ liệu (`AGENTS.md`)**: `0%` rò rỉ `dev_test`; giữ nguyên khóa cứng `2/2` tại `runs/kaggle/unseal_audit.jsonl` (không chạm `tools/unseal_dev_test.py` hay `sealed_dev_test/`).

---

## 1. Hiện Trạng Thực Nghiệm Phân Khúc `<= 14B` & Bốn Nút Thắt Pháp Y Đã Bóc Tách

### 1.1. Bảng Điểm Chuẩn Hiện Có (`dev`, `n = 5,146` QA)

| Mô hình Đơn Đa Ngôn Ngữ (`Subtask 2B`) | Tham số Thực (`BF16 Text VRAM`) | Ranh giới `<=14.0B` | Từ vựng & Fertility (`as`) | Greedy `dev` BS-F1 | `CULTURA-MBR` `dev` BS-F1 | `as` / `bn` / `en` / `hi` (Bản tốt nhất) | Thời gian (`Greedy / MBR` `15.5k` QA) | Vị thế & Dư địa Khai thác |
|---|---:|---|---|---:|---:|---|---:|---|
| **EvalAI Public Top 1 (`Learners mix_v7`)** | — | Mốc cần vượt | — | — | *`56.34` (`dev_test`)* | `BS-P=58.67 / BS-R=55.34` | — | Mốc mục tiêu công khai trên EvalAI |
| *Đối chứng `23.6B` (`W4-X9` `Sarvam-M-24B`)* | `23.6B` | `>14B` | `131k` Tekken (`4.92`) | `58.69` | `59.58` (**`56.73` `dev_test`**) | `60.91 / 57.01 / 61.80 / 58.60` | `1.14h / 5.8h` | Đã chứng minh `59.58 dev` vượt Top 1 trên `dev_test` |
| *Đối chứng `30.7B` (`W4-X8` `Gemma-4-31B-IT`)* | `30.7B` (`55.5 GB`) | `>14B` (Anchor) | `262k` SP (`2.93`) | `59.34` | **`60.24`** (**`57.69` `dev_test`**) | `61.28 / 57.95 / 62.05 / 59.68` | `1.71h / 8.97h` | Kỷ lục hiện tại toàn chiến dịch |
| **`Ministral-3-14B-Instruct-2512`** (`W5-X2` / `W5-M2`) | **`13.51B` text (`25.16 GB`, `14.0B` tổng)** | **ĐẠT `<=14.0B`** | `131k` Tekken (`4.92`) | `58.68` | **`59.81`** (`P=61.81 / R=58.86`) | **`62.32`** / `56.99` / `61.40` / `58.54` | **`0.96h / 4.4h`** | **95% CI vs `31B` `[-0.07, +0.91]` cắt `0`! `PoolOracle = 64.20`!** |
| **`Ola Krutrim-2-12B-Instruct`** (`W5-X3`) | **`12.25B` text (`22.81 GB`)** | **ĐẠT `<=14.0B`** | `131k` Tekken (`4.92`) | **`58.96`** | *(Chưa chạy Stage B MBR)* | `60.23 / 57.06 / 61.03 / 57.50` *(Greedy)* | **`0.81h`** / *(~4.0h dự kiến)* | `#1` Greedy `<=14B`; thắng `Qwen3-32B` (`p=0.0120`) |
| **`Google Gemma-4-12B-IT`** (`W5-X1` / `W5-M1`) | **`11.91B` text (`22.18 GB`)** | **ĐẠT `<=14.0B`** | `262k` SP (`2.93`) | `58.43` | **`59.21`** (`P=61.16 / R=58.34`) | `59.17` / **`57.28`** / **`61.45`** / **`58.95`** | **`0.66h / 2.96h`** | `#1` `hi (58.95)` & `bn (57.28)` trong nhóm `<=14B` |
| `Qwen3-14B` `Rank-96 Iso-C` (`W4-G1` / `W4-G2`) | `14.77B` (`14.8B`) | *Vượt nhẹ `14.0B`* | `152k` BBPE (`7.50`) | `58.71` (`57.92` 1-seed) | `59.13` | `59.76 / 56.97 / 61.56 / 58.23` | `1.93h / 8.9h` | Chứng minh `Rank-96 Iso-C` tăng `+0.79` Greedy (`p=0.0005`) |

### 1.2. Bốn Nút Thắt Gốc Rễ Trong Mã Nguồn & Dữ Liệu Đã Phát Hiện

1. **Lệch phân phối độ dài theo ý định câu hỏi (`bn_bd` & `hi_in`)**:
   - Trong `tools/make_llm_notebook.py` (`L3201`), bước sinh `greedy_raw` đang chạy **có bật `EOS_MIN_WORDS`**, nên trên `202` câu `bn_bd` đáp án ngắn (`gold <= 12w`), `Soft EOS + MBR` kéo độ dài từ `14.92w` (`W5-X2`, `F1 = 62.18`) lên `17.97w` (`W5-M2`, `F1 = 60.59`, mất `-2.94` Precision).
   - Đồng thời, `FILTER_EXEMPLARS=True` (`L724–L726`) đang loại bỏ mọi exemplar `< 10` từ (xóa mất các câu đơn sự kiện hoàn chỉnh `5–9` từ có dấu `।`/`.`), còn `_FACTOID_CUES["hi"]` (`L935`) thiếu các biến thể `"कौन सा"`, `"कौन सी"`, `"किसका"`, `"किसने"`, `"कहाँ है"`. Đây là nguyên nhân trực tiếp khiến `hi` bị lệch độ dài giữa `dev` (`med = 36w`) và `dev_test` (`hi = 51.76`).
2. **Khoảng trống lớn giữa `CULTURA-MBR` hiện tại (`59.81`) và `PoolOracle` (`64.20`)**:
   - Đo trực tiếp trên `dev_mbr_cands.jsonl` của `W5-M2` (`Ministral-3-14B`) cho thấy trần ứng viên đạt **`64.20` Macro BS-F1** (`as = 66.97`, `en = 65.33`, `hi = 62.58`, `bn = 61.93`) — dư địa **`+4.39` điểm** nằm ở việc dịch chuyển phân phối xác suất của mô hình (`HC-Dr. GRPO`) và hợp nhất dữ kiện xuyên góc nhìn (`Pareto-Safe GenMBR`).
3. **Nhiễu từ hư Bangla (`14.24%`) trong cầu nối `bn_in -> as_in` cũ & Bẫy trùng địa danh trong `StaticCorpusBM25`**:
   - Kiểm toán `as_bridge_train.jsonl` (`W3-P0`) chỉ ra nhánh `bn_in -> as_in` nhiễm `14.24%` (`88/618`) từ hư Bangla, trong khi `hi_in -> as_in` chỉ nhiễm `0.58%` (`4/685`, sạch `99.42%`).
   - Trong `StaticCorpusBM25` (`L846`), việc nhân 3 tiêu đề `(title + " ") * 3` khiến ngưỡng `BM25 >= 16` khớp nhầm tên quốc gia/thành phố (ví dụ câu hỏi món ăn `"machboos in Doha"` khớp bài tòa nhà `"Doha Tower"` với điểm `18.335`), đòi hỏi bộ lọc ngữ nghĩa `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` và cơ chế cô lập RAG vào 1 góc nhìn riêng của `MV-MBR`.
4. **Cả hai nhà vô địch `<= 14.0B` (`Krutrim-2-12B = 58.96` Greedy & `Ministral-3-14B = 59.81` MBR) mới chỉ dùng 1 hạt giống LoRA đơn (`r=32`)**:
   - Chưa hề được hưởng lợi ích `+0.79` điểm không tốn chi phí suy luận từ phép hợp nhất làm trắng cực không gian con trực giao `Iso-C` (`W4-G1/G3`).

---

## 2. Bảng Kế Hoạch Tổng Thể 8 Phương Pháp (`Master Table Plan` — `100%` Single Model `<= 14.0B`)

| Mã | Phương Pháp Đề Xuất (`100%` Single Multilingual Model `<=14.0B`) | Cơ Sở Lý Thuyết & Bài Báo Đã Kiểm Chứng | Nút Thắt Giải Quyết Trực Tiếp | Mô Hình Đích (`<=14.0B`) | Kỳ Vọng `ΔBS-F1` (`dev`) | Thời Gian GPU (`RTX 6000` 96GB) | Tiêu Chí Khai Tử (`Kill Criterion` — Gate 2 & 3) | Ưu Tiên |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **`M1`** | **`CULTURA-MBR v2`: Pilot Unconstrained Greedy + Intent-Dynamic Horizon + 4-Lang Multi-View MBR** *(Zero-Retrain)*:<br>(1) Tách `cands[0]` chạy **Pilot Greedy không ép `EOS_MIN_WORDS`**; tự tắt `EOS_MIN_WORDS=0` cho `cands[1..K-1]` và đặt `beta=0.85` khi `min(len(cands[0]), ex_med_w) <= 16` hoặc khớp `_is_narrow_factoid_v2`;<br>(2) Bật `Soft EOS` vừa phải cho câu giải thích (`as_in=24, hi_in=24, bn_bd=20, en_qa=26, bn_in=0`);<br>(3) Mở rộng `3-view MV-MBR` ra **cả 4 ngôn ngữ** `K={as:19, hi:9, bn:9, en:7}` | Suzgun et al. (ACL 2023, `arXiv:2211.07634`); Nguyen et al. (ICLR 2025 Oral `Min-p`, `arXiv:2407.01082`); Freitag et al. (EMNLP 2023, `arXiv:2305.09860`); Wu et al. (ICLR 2025 Spotlight, `arXiv:2410.02902`) | Khai mở Stage B cho `W5-X3` (`58.96` `#1` Greedy `<=14B`); khôi phục `-1.59` điểm câu ngắn `bn_bd` và chống phình câu ngắn `hi_in`; mở rộng `MV-MBR` toàn 4 ngôn ngữ nhờ tốc độ nhanh `3x` của `<=14B` | `Krutrim-2-12B` (`12.25B`) & `Ministral-3-14B` (`13.51B` text) | **`+1.15` đến `+1.50`** vs Greedy (`~60.05–60.35` `dev`, thách thức trực diện `31B` `60.24` với `0h` train!) | `0h` train + `~5.4h` suy luận (`dev + dev_test`) | Đối chứng trực tuyến với `E14`: hủy nhánh `Dynamic Horizon` nếu không thắng `bn_bd` nhóm `gold<=15w` `>= +0.50` điểm hoặc làm giảm `hi_in` `BS-P`; bắt buộc `95% CI > 0` vs Greedy và `Script >= 99.95%`. | **P0** |
| **`M2`** | **Khôi Phục Exemplar Câu Ngắn + Tân Trang Đúng Mảnh Cụt Thực Sự (`Intent-Preserving Stub Refurbishment`, Quỹ Đạo 2 `s2027`)**:<br>(1) Sửa `FILTER_EXEMPLARS` (`L724`) giữ câu đơn hoàn chỉnh `5–9` từ kết thúc bằng `।`/`.` làm mỏ neo cho câu hỏi sự kiện hẹp;<br>(2) Chỉ dùng model `<=14B` tân trang các mảnh cụt thực sự thiếu vị ngữ/dấu câu trên câu hỏi giải thích (`why/how/procedure`) với chốt `Layer-9 BS-R >= 0.90` + giữ `100%` số/thực thể + bật `EXEMPLAR_HYBRID_RRF=True` | Maini et al. (ACL 2024, `arXiv:2401.16380`); Hasan et al. (ACL 2025 `NativQA`, `arXiv:2407.09823`); Arora et al. (COLM 2024 `CaLMQA`, `arXiv:2406.17761`); Chung et al. (ICLR 2023 `UniMax`, `arXiv:2304.09151`) | Giải quyết tận gốc lệch phân phối độ dài `hi_in` giữa `dev` và `dev_test` (giữ gọn câu factoid `5–12w`, nâng `BS-R` cho câu giải thích dài) + tạo quỹ đạo SFT trực giao #2 (`s2027`) | `Krutrim-2-12B` & `Ministral-3-14B` | **`+0.30` đến `+0.55`** Greedy (ổn định đồng thời `BS-P` & `BS-R` trên `hi_in`, `bn_bd`) | `~0.4h` lọc/refurb + `~2.0h` SFT | Hủy tập refurbish nếu `< 90%` mẫu giữ nguyên thực thể số hoặc làm tụt nhóm `gold <= 12w` trên `dev` `hi_in`/`bn_bd` quá `-0.30` điểm. | **P0** |
| **`M3`** | **Cầu Nối Văn Hóa Bất Đối Xứng Sạch + `LoRI` Trực Giao (`Clean Asymmetric Cultural Bridge + LoRI`, Quỹ Đạo 3 `s3407`)**:<br>(1) Tổng hợp `~1,100` cặp `hi_in -> as_in` bằng `Ministral-3-14B`/`Krutrim-2-12B` (**loại bỏ 100% nguồn `bn_in`** nhiễm từ hư Bangla) + `~1,100` cặp `en_bd -> bn_bd` văn hóa Dhaka;<br>(2) Huấn luyện với **ma trận chiếu ngẫu nhiên trực giao $A$ đóng băng (`LoRI`)** giảm giao thoa gradient xuyên hệ chữ | Zhang, Liao, & Feng (ACL 2025, `arXiv:2506.01675`); Zhang et al. (COLM 2025 `LoRI`, `arXiv:2504.07448`); Myung et al. (NeurIPS 2024 `BLEnD`, `arXiv:2406.09948`); Shaham et al. (ACL 2024, `arXiv:2401.01854`) | Bơm tri thức văn hóa sạch sang `as` (`25%` trọng số Macro) và nâng ngôn ngữ thấp nhất `bn` (`56.99`), đồng thời tạo không gian con trực giao cực sạch cho phép gộp `Iso-C` | `Krutrim-2-12B` & `Ministral-3-14B` | **`+0.30` đến `+0.60`** Greedy (`bn` & `as` cùng tăng, `0%` nhiễm từ hư Bangla) | `~0.6h` synth + `~1.9h` SFT | Khai tử tập cầu nối nếu `STRICT_BANGLA_LEX_BANS > 0.2%`; hủy nhánh `LoRI` nếu kém `rsLoRA` quá `0.25` điểm và không tạo cộng hưởng dương trong `M5`. | **P1** |
| **`M4`** | **`BGE-M3` + `Reranker-v2-M3` Gated Cultural RAG & Cross-Lingual Memory (Quỹ Đạo 4 `s4099` + `MV-MBR View 4`)**:<br>(1) Dùng `BAAI/bge-m3` + `bge-reranker-v2-m3` (đã có preset trong `stage_llm_kaggle.py`) truy xuất exemplar ngữ nghĩa + lọc chéo `wiki_cultural_4lang.jsonl` (`77,333` đoạn, khử trùng địa danh);<br>(2) Huấn luyện `SA-RetRobust` (`20%` mẫu gắn đoạn khớp cao / nhiễu khó `50:50`);<br>(3) Lúc suy luận, **chỉ cấp đoạn RAG có `rerank_score >= 0.68` vào riêng `View 4` của `MV-MBR`** khi `Train-BM25 < median` | Chen et al. (ACL Findings 2024 `BGE-M3`, `arXiv:2402.03216`); Yoran et al. (ICLR 2024 `SA-RetRobust`, `arXiv:2310.01558`); Mallen et al. (ACL 2023, `arXiv:2212.10511`); Zhang et al. (COLM 2024 `RAFT`, `arXiv:2403.10131`) | Lấp khoảng hụt tri thức thực thể hiếm ở `Q1_low_BM25` giữa `<=14B` và `31B` (`en -1.57`, `hi -1.25`, `bn -0.84`) mà chặn 100% nhiễu kiểu `"Doha Tower"` nhờ đồng thuận đa góc nhìn | `Krutrim-2-12B` & `Ministral-3-14B` | **`+0.35` đến `+0.65`** (tập trung ở tứ phân vị `Q1/Q2` BM25 thấp) | `~0.3h` stage/encode + `~2.2h` SFT | Khai tử cổng RAG trên bất kỳ ngôn ngữ nào nếu làm giảm `BS-P > 0.15` điểm trên `dev`; bắt buộc thắng đối chứng không RAG trên `Q1_low_BM25` (`p < 0.05`). | **P1** |
| **`M5`** | **Hợp Nhất Làm Trắng Cực Đẳng Hướng `Rank-128 Iso-C` 4 Quỹ Đạo (`norm_preserve=False`)**:<br>Gộp 4 adapter trực giao cùng kiến trúc (`s1337 Base` + `s2027 Intent-Stub/RRF` + `s3407 Clean-Bridge/LoRI` + `s4099 BGE-M3-RetRobust`, hạng đại số $4r = 128$) bằng $\Delta W = \bar{s}\, U_{128} V_{128}^\top$ (`norm_preserve=False`), quét `Greedy Soup` trong 1 kernel và gập vào `nn.Linear` thành **1 checkpoint `<=14.0B` tĩnh duy nhất** | Marczak et al. (2025 `Iso-C`, `arXiv:2502.04959`); Stoica et al. (ICLR 2025 `KnOTS`, `arXiv:2410.19735`); Wortsman et al. (ICML 2022 `Greedy Soup`, `arXiv:2203.05482`); Định lý Phân đôi Phổ `W4-G1/G3` | Mở rộng gấp 4 lần hạng biểu diễn văn hóa (`r=32 -> 128`), dập thiên lệch sao chép $\sigma_1$ và nâng đều thực thể đuôi dài với **`0` giây** chi phí suy luận | `Krutrim-2-12B` (`12.25B`) & `Ministral-3-14B` (`13.51B` text) | **`+0.60` đến `+0.90`** Greedy so với 1-seed (`Greedy đạt ~59.55–59.85`) | `~1.8h` quét 6 cấu hình trên `dev` trong 1 kernel | Kiểm tra điều kiện biên `Grassmann < 15%` cho mọi cặp trước khi đưa vào `Iso-C`; chỉ giữ tổ hợp thắng từng quỹ đạo đơn lẻ với `Paired Bootstrap 95% CI > 0`. | **P0** |
| **`M6`** | **Hậu Huấn Luyện Học Tăng Cường Đồng Thuận Lai Bán Trực Tuyến (`2-Stage Semi-Online HC-Dr. GRPO`)**:<br>Từ checkpoint `M5`, gắn LoRA (`r=16, lr=5e-6`), chạy `2` chặng × `1,400` câu × $G=8$ mẫu (tạm gập `nn.Linear` khi sinh mẫu `BS=96`). Thưởng lai kết hợp `Layer-9 BS-F1/BS-R` + **đồng thuận nội nhóm `C-Dr. GRPO`** (bỏ chia `1/|y|` và `1/std(R)` chống thiên lệch câu dài) + neo KL $\beta_{\text{KL}}=0.04$, rồi quét nội suy tuyến tính cùng basin `[1.0 M5, 0.75 M5 + 0.25 M6, 1.0 M6]` | Ichihara et al. (2026 `C-GRPO / C-Dr. GRPO`, `arXiv:2602.03102`); Liu et al. (2025 `Dr. GRPO`, `arXiv:2503.20783`); Ahmadian et al. (ACL 2024 `RLOO`, `arXiv:2402.14740`); Shao et al. (2024 `GRPO`, `arXiv:2402.03300`) | Dịch chuyển policy `<=14B` về phía trần `PoolOracle = 64.20` mà tránh hoàn toàn bẫy kéo dài câu mất Precision của `SimPO` (`W3-S1`) | Checkpoint gộp `M5` tốt nhất | **`+0.30` đến `+0.65`** bổ sung trên `M5` (nâng `BS-R`, giữ `BS-P >= 61.8`) | `~2.5h–2.8h` | Dừng sớm nếu `KL > 0.18` hoặc `pred_words_mean > 1.12 * M5_words_mean`; chỉ nhận nếu thắng `M5` với `Paired Bootstrap 95% CI > 0`. | **P1** |
| **`M7`** | **Tổng Hợp Đồng Thuận Đơn Mô Hình Có Cổng Thước Đo (`Pareto-Safe CULTURA-GenMBR` = `Single-Model Self-MoA` $\times$ `Layer-9 MBR`)**:<br>Trên **1 mô hình đơn `<=14.0B` duy nhất**, từ $K$ ứng viên đa góc nhìn (Views 1–3 + View 4 Gated RAG), chọn Top-3 bản nháp đồng thuận cao nhưng khác góc nhìn (`Jaccard < 0.80`), dùng **chính mô hình đơn đó** tổng hợp `2` câu trả lời hợp nhất $y_{\text{syn}}$ (`T=0.3` & `T=0.55`), rồi đưa vào bể `{c_0..c_K, y_syn1, y_syn2}` để ma trận Layer-9 $F_\beta^{1.65}$ quyết định | Li et al. (2025 `Self-MoA`, `arXiv:2502.00674`); Faria & Smith (2025 `QAlign`, `arXiv:2504.03790`); Vamvas & Sennrich (ACL 2024, `arXiv:2402.04251`); Deguchi et al. (ACL 2024 `CBMBR`, `arXiv:2402.11197`) | Phá trần trích xuất rời rạc của MBR cổ điển: hợp nhất Dữ kiện A (View 1) + Dữ kiện B (View 2/RAG) với chốt toán học **Pareto-safe** (chỉ chọn $y_{\text{syn}}$ khi kỳ vọng Layer-9 vượt mọi $c_i$) | Mô hình đơn finalist `<=14.0B` từ Pha 2 | **`+0.25` đến `+0.50`** vượt trên `CULTURA-MBR v2` (**đưa tổng điểm `dev` lên `~60.60–61.15+`, vượt `31B` `60.24`!**) | `+1.3h` cộng thêm vào job MBR (`tổng ~6.7h < 12h`) | Đối chứng cặp trực tiếp trên cùng bể $K$ ứng viên với `CULTURA-MBR v2`; hủy bước tổng hợp nếu tỷ lệ $y_{\text{syn}}$ được chọn `< 15%` hoặc `95% CI <= 0`. | **P1** |
| **`M8`** | **Đối Chứng Định Luật Tỷ Lệ Phân Khúc `9B–12B` (`Gemma-4-12B Iso-C` & `Qwen3.5-9B` Sau Khi Vá `_has_deltanet`)**:<br>(1) Áp dụng `M1 + 2-seed Iso-C` cho `Gemma-4-12B-IT` (`11.91B`, `#1` về `hi=58.95` & `bn=57.28` trong nhóm `<=14B`);<br>(2) Vá nhánh `_has_deltanet` cho `<19.5 GB` VRAM (`L1508`), stage `Qwen/Qwen3.5-9B` (`9.0B` text, `248k` vocab) kiểm định giả thuyết `9B (248k) >= 14.8B (152k)` | Ministral 3 (`arXiv:2601.08584`); Gemma 3 (`arXiv:2503.19786`); Qwen3 (`arXiv:2505.09388`); DoRA (ICML 2024, `arXiv:2402.09353`) | Hoàn thiện bảng định luật tỷ lệ trên 4 họ kiến trúc `9B–14B` (`Qwen3.5`, `Gemma-4`, `Mistral-3`, `Krutrim-2`) cho bài báo ACL/EMNLP | `Gemma-4-12B-IT` (`11.91B`) & `Qwen3.5-9B` (`9.0B` text) | `Gemma-4-12B`: `59.21 -> ~60.0+`; kiểm định định luật từ vựng `9B` | `~3.2h` (`Gemma-4-12B`) + `~2.6h` (`Qwen3.5-9B`) | Khai tử `Qwen3.5-9B` ở Smoke Gate nếu dự phóng vượt `4.5h` hoặc `Script < 99%`. | **P2** |

*(Tùy chọn mở rộng `M3b` — **Cross-Scale Consensus Distillation** [`Track B`]: Nếu ưu tiên tối đa hóa điểm Leaderboard thay vì giữ mô hình tự thân `100% <=14B` lúc train, có thể chưng cất đáp án đồng thuận MBR của `W4-X8` [`Gemma-4-31B`] **chỉ trên tập `train`** vào 1 quỹ đạo SFT của `12.2B`/`14.0B` theo Finkelstein et al. ICLR 2024 `MBR-FT`, `arXiv:2309.10966` & Agarwal et al. ICLR 2024 `GKD`, `arXiv:2306.13649` — hoàn toàn hợp lệ luật Single-Model Subtask 2B lúc suy luận.)*

---

## 3. Lộ Trình Điều Phối 3 Pha Trên 7 Tài Khoản `RTX PRO 6000` (`~44h / 137.5h` Sẵn Có)

1. **Chuẩn bị CPU Staging (`0h` GPU)**: Đóng gói dataset `blp27-w5-adapters` chứa `w5x2_ministral3_14b.safetensors` + `w5x3_krutrim2_12b.safetensors`; chạy preset `bge-m3` & `bge-reranker-v2-m3` trong `tools/stage_llm_kaggle.py`.
2. **Pha 1 (`~5.4h` thời gian thực, 6 GPU song song)**:
   - `default` & `acc7`: Chạy Smoke Gate + **`M1` (`CULTURA-MBR v2`)** song song trên **`Krutrim-2-12B`** (`58.96` Greedy) và **`Ministral-3-14B`** (`58.68` Greedy / `59.81` MBR v1) -> đo trực tiếp `PoolOracle` của `Krutrim-2-12B` và vượt ngưỡng `60.05–60.35` ngay không cần train lại.
   - `acc6`, `acc4`, `acc5`, `acc2`: Huấn luyện song song 3 quỹ đạo trực giao **`M2` (`s2027`)**, **`M3` (`s3407` + `LoRI`)**, **`M4` (`s4099` + `BGE-M3`)** (+ đối chứng `M8` trên `Gemma-4-12B`).
3. **Pha 2 (`~4.5h` thời gian thực)**: Quét gộp **`M5` (`Rank-128 Iso-C`, `norm_preserve=False`)** trong 1 kernel (`Greedy ~59.60–59.85`), tiếp nối bởi **`M6` (`2-Stage Semi-Online HC-Dr. GRPO`)** + quét nội suy cùng basin.
4. **Pha 3 (`~6.7h` thời gian thực)**: Suy luận chốt hạ trên **1 checkpoint `<= 14.0B` duy nhất** với tổ hợp **`M1 + M4 (View 4 RAG) + M7 (Pareto-Safe CULTURA-GenMBR)`**, kiểm định `Stratified Paired Bootstrap 95% CI > 0` so với cả `W5-M2` (`59.81`) và `30.7B` `W4-X8` (`60.24`), kiểm tra `format_checker` và xuất gói nộp.

---

## 4. Danh Mục Tài Liệu Học Thuật Đã Xác Thực (`[Abstract/API-verified]`)

1. **Ichihara, Jinnai, Ariu, & Uchibe (2026)** — *Consensus Group Relative Policy Optimization for Text Generation (`C-GRPO` / `C-Dr. GRPO`)*: https://arxiv.org/abs/2602.03102
2. **Li, Lin, Xia, & Jin (2025)** — *Rethinking Mixture-of-Agents: Is Mixing Different Large Language Models Beneficial? (`Self-MoA`)*: https://arxiv.org/abs/2502.00674
3. **Liu, Khandelwal, Subramanian, Jouault et al. / Mistral AI (2026)** — *Ministral 3 (`Cascade Distillation` 3B/8B/14B)*: https://arxiv.org/abs/2601.08584
4. **Wu, Fernandes, Bertsch, Kim, Pakazad, & Neubig (ICLR 2025 Spotlight)** — *Better Instruction-Following Through Minimum Bayes Risk*: https://arxiv.org/abs/2410.02902
5. **Faria & Smith (2025)** — *Sample, Don't Search: Rethinking Test-Time Alignment for Language Models (`QAlign`)*: https://arxiv.org/abs/2504.03790
6. **Liu et al. (2025)** — *Understanding R1-Zero-Like Training: A Critical Perspective (`Dr. GRPO`)*: https://arxiv.org/abs/2503.20783
7. **Shao et al. (2024)** — *DeepSeekMath (`GRPO`)*: https://arxiv.org/abs/2402.03300
8. **Ahmadian, Cremer, Gallé, & Fadaee (ACL 2024)** — *Back to Basics (`RLOO`)*: https://arxiv.org/abs/2402.14740
9. **Marczak, Magistri et al. (2025)** — *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces (`Iso-C`)*: https://arxiv.org/abs/2502.04959
10. **Stoica, Ramesh et al. (ICLR 2025)** — *Model Merging with SVD to Tie the Knots (`KnOTS`)*: https://arxiv.org/abs/2410.19735
11. **Zhang, You, Panda, & Goldstein (COLM 2025)** — *LoRI: Reducing Cross-Task Interference in Multi-Task Low-Rank Adaptation*: https://arxiv.org/abs/2504.07448
12. **Liu et al. (ICML 2024 Oral)** — *DoRA: Weight-Decomposed Low-Rank Adaptation*: https://arxiv.org/abs/2402.09353
13. **Wortsman et al. (ICML 2022)** — *Model Soups (`Greedy Soup`)*: https://arxiv.org/abs/2203.05482
14. **Chen, Xiao, Zhang, Luo et al. (ACL Findings 2024)** — *BGE M3-Embedding (`BGE-M3`)*: https://arxiv.org/abs/2402.03216
15. **Yoran, Wolfson, Ram, & Berant (ICLR 2024)** — *Making Retrieval-Augmented Language Models Robust to Irrelevant Context (`SA-RetRobust`)*: https://arxiv.org/abs/2310.01558
16. **Mallen et al. (ACL 2023)** — *When Not to Trust Language Models*: https://arxiv.org/abs/2212.10511
17. **Zhang et al. (COLM 2024)** — *RAFT: Adapting Language Model to Domain Specific RAG*: https://arxiv.org/abs/2403.10131
18. **Agarwal et al. (ICLR 2024)** — *On-Policy Distillation of Language Models (`GKD`)*: https://arxiv.org/abs/2306.13649
19. **Finkelstein et al. (ICLR 2024)** — *MBR and QE Finetuning (`MBR-FT`)*: https://arxiv.org/abs/2309.10966
20. **Maini et al. (ACL 2024)** — *Rephrasing the Web*: https://arxiv.org/abs/2401.16380
21. **Nguyen et al. (ICLR 2025 Oral)** — *Turning Up the Heat: Min-p Sampling*: https://arxiv.org/abs/2407.01082
22. **Suzgun, Melas-Kyriazi, & Jurafsky (ACL Findings 2023)** — *Minimum Bayes Risk Decoding*: https://arxiv.org/abs/2211.07634
23. **Freitag, Ghorbani, & Fernandes (EMNLP 2023)** — *Epsilon Sampling for MBR*: https://arxiv.org/abs/2305.09860
24. **Vamvas & Sennrich (ACL 2024)** — *Linear-time MBR with Reference Aggregation*: https://arxiv.org/abs/2402.04251
25. **Deguchi et al. (ACL 2024)** — *Centroid-Based Efficient MBR (`CBMBR`)*: https://arxiv.org/abs/2402.11197
26. **Zhang, Liao, & Feng (ACL 2025)** — *Cross-Lingual Transfer of Cultural Knowledge: An Asymmetric Phenomenon*: https://arxiv.org/abs/2506.01675
27. **Hasan et al. (ACL Findings 2025)** — *NativQA / MultiNativQA*: https://arxiv.org/abs/2407.09823
28. **Arora et al. (COLM 2024)** — *CaLMQA*: https://arxiv.org/abs/2406.17761
29. **Myung et al. (NeurIPS 2024)** — *BLEnD*: https://arxiv.org/abs/2406.09948
30. **Chung et al. (ICLR 2023)** — *UniMax*: https://arxiv.org/abs/2304.09151


---

## 11. Wave 6 Implementation, Staging & Quota Forensic Status (2026-12-07)

- **Codebase & Test Verification (`Engine v2.5` — 100% Complete, 37/37 CUDA Unit Tests Passing)**:
  - Implemented all 9 approved methods (`M1`..`M8` + `Track B` `M3b`) in `tools/make_llm_notebook.py` (`E18_cultura_mbr_v2`..`E26_m7_pareto_genmbr`) and regenerated `taskqa_llm.ipynb`, including bit-exact Phase-3 `INIT_MERGE_SPEC + LOAD_ADAPTER (LOAD_ADAPTER_ALPHA=32)` `M5+M6` reconstruction, full 6-spec `M5` Greedy-Soup/`Iso-C` sweep, and in-kernel Gate-2 Paired Bootstrap guards across `M5`, `M6`, and `M7`.
  - Calibrated `M1` (`DYNAMIC_SHORT_WORD_THR=12`, `MBR_DYNAMIC_SHORT_BETA=0.95`) on `2 × 5,146` real `dev` candidate pools (`W5-M2 Ministral-3-14B` & `W5-M1 Gemma-4-12B`) after discovering `thr=16, beta=0.85` fired on `47.1%` of `dev` and traded `-0.12..-0.19` Recall for Precision.
  - Added `qwen35-9b-p1/p2` to `tools/stage_llm_kaggle.py`, fixed cross-account dataset title collision in `tools/stage_adapters_dataset.py`, added automatic multi-account fallback + upstream kernel-owner affinity to `tools/scheduler.py`, synced `tools/eval_offline_mbr.py` with Leave-One-Out `n_orig_cands`, and passed `tests/test_engine_v25_sub14b.py` (`13/13`), `tests/test_engine_v24.py` (`5/5`), `tests/test_engine_v23.py` (`7/7`), and `tests/test_multi_arch_compatibility.py` (`12/12`).
- **Kaggle CPU Model & Dataset Staging (100% `complete` across all 7 accounts, `0h` GPU used)**:
  - `stage-krutrim2-12b-p1/p2`: `complete` on `default, acc2, acc4, acc5, acc6, acc7`.
  - `stage-ministral3-14b-p1/p2`: `complete` on `default, acc2, acc4, acc5, acc6, acc7`.
  - `stage-qwen35-9b-p1/p2`: `complete` on `acc3, acc5`.
  - `stage-bge-m3` & `stage-bge-reranker-v2-m3` & `blp27-wiki-cultural-4lang`: `complete` / `ready` across all 7 accounts.
  - `blp27-w5-adapters`: downloaded locally (`w5x1_gemma4_12b`, `w5x2_ministral3_14b`, `w5x3_krutrim2_12b`) and staged `ready` on `default, acc3, acc5`.
- **Kaggle Weekly GPU Quota Root-Cause Bug Fixed in `tools/kaggle_run.py`**:
  - `kagglesdk`'s `r.to_json()` serialized `datetime.timedelta(days=1, seconds=25502)` using `.seconds` (`"25502.367.0s"` = `7.08h`) instead of `.total_seconds()` (`111,902s` = `31.08h`), silently dropping `days=1` (`24.0h`) and causing `quota --all` to falsely report `137.5h` remaining when all 7 accounts (`default, acc2..acc7`) had actually used **`31.0h..46.6h / 30.0h` (`0.0h` remaining; Kaggle server returns `Maximum weekly GPU quota of 30.00 hours reached.` until `2026-12-12T00:00:00Z`)**.
  - Fixed `QUOTA_SNIPPET` in `tools/kaggle_run.py` to use `timedelta.total_seconds()` and refreshed `runs/kaggle/accounts_inventory.json`.
- **Turn-Key Wave 6 Execution (`31/31` jobs registered & `--dry-run` verified in `kaggle/queue.json`)**:
  - As soon as fresh accounts (`acc8..acc14` in `.env`, supported natively) are added — or upon the `2026-12-12T00:00:00Z` weekly quota reset — simply run:
    1. `python tools/scheduler.py` (automatically executes all 8 Wave 6S `RTX PRO 6000` Smoke Gates + 15 Wave 6A Phase 1 jobs).
    2. Stage Phase 1 adapters into `blp27-w6-kru12b-adapters` / `blp27-w6-min14b-adapters` via `tools/stage_adapters_dataset.py`, flip `"enabled": true` on `W6B-*` and `W6C-*` in `kaggle/queue.json`, and run `python tools/scheduler.py` for Phase 2 (`M5` + `M6`) and Phase 3 (`M7` Track A & Track B).

---

## 12. Wave 6 Level-3 Execution Results & System Paper Status (2026-12-09)

- **Hard Budget Compliance**: Executed on fresh RTX PRO 6000 accounts (`acc8`–`acc14`) strictly under the `60.0h` new-GPU-hour cap (`tools/check_level3_budget.py`).
- **Phase 0 (`10/10` Smokes + `M3b` Teacher Export)**: Exported `train_distill_31b.jsonl` (`1,496/6,200` Layer-9 verified train targets, `0%` holdout overlap).
- **Phase 1A Dual-Lead Shootout**: `W6-M1a` (`Krutrim-2-12B-IT` `12.25B` + `CULTURA-MBR v2`) reached **`60.01`** `dev` (`P 62.64 / R 58.56`, `as 61.67, bn 58.13, en 61.61, hi 58.63`), sweeping `W6-M1b` (`Ministral-3-14B`, `59.84`) on 4/4 languages.
- **Phase 1B Multi-Trajectory `Krutrim-2-12B` Pool (`4/4` Orthogonal Trajectories, max 280L Grassmann = `2.74% << 15%`)**:
  - `W6-M2a` (`s2027` Stub Refurb): `58.45` | `W6-M3a` (`s3407` Clean Bridge + LoRI `F=13.52=2.12x`): `58.59` | `W6-M3b-S1` (`s5150` Track B 31B Train-Distill): `58.61` | `W6-M4a` (`s4099` BGE-M3 + Reranker + SA-RetRobust): `58.77`.
- **Engine v2.5.1 Fixes & Phase 2A (`W6B-M5a`, 11-Spec Merge Sweep)**:
  - Fixed RRF category-boost eviction (`rrf_cb = min(1.015, category_boost)`, `-98.1%` top-2 evictions), synced exact `Tiiiger/bert_score` `[CLS]`/`[SEP]` aggregation (`hi` MAE `0.7641 -> 0.000026`), and fixed `E25`/`E26` region rewards & dynamic horizon (`34/34` unit tests passing).
  - `W6B-M5a` lifted `12.25B` Greedy to **`59.50`** (`+0.55`, CI `[+0.21, +0.94]`, `p=0.0000` PASS Gate 2, edging `30.7B` Greedy `59.34`), with `np=False` `Rank-128` (`59.30`, `R=58.00`) and `Rank-160` (`59.23`, `bn=57.57/en=61.79`) cleanly outperforming `np=1.0x` (`58.34`) and `Linear` (`57.96`).
- **Phase 2B (`W6B-M6a` & `W6B-M6b`, 2-Stage Semi-Online HC-Dr. GRPO)**:
  - Ultra-stable `k3` KL (`0.0093` / `0.0132 << 0.18`). Monotonically lifted Precision (`+1.43 -> 63.62` on `M6a`; `+1.17 -> 63.17` on `M6b`) while shortening answers (`-4.0w`), trading Recall (`-0.65 / -1.04`); `M6a` reached `59.50` (`bn 58.10`, `p=0.060`) at `alpha=1.0`, conservatively held at `alpha*=0.0` by the in-kernel Gate-2 Bootstrap guard.
- **Phase 3 (`W6C-M7` Retrieval-Augmented Layer-9 MBR v2 + LOO GenMBR Kill-Guard)**:
  - **`W6C-M7-s1337-norgpo-dev` (`12.25B` SINGLE MODEL CHAMPION)**: **`60.38`** `dev` (`P 63.02 / R 58.87`, `as 62.61, bn 58.15, en 61.98, hi 58.77`) — **PASS Gate 2 vs `W6-M1a` (`+0.37`, CI `[+0.02, +0.76]`, `p=0.0170`)**, **PASS Gate 2 vs `W6B-M5a` (`+0.88`, `p=0.0000`)**, **PASS Gate 2 vs `W5-X3` (`+1.42`, `p=0.0000`)**, and **surpasses `30.7B` `Gemma-4-31B-IT W4-X8` (`60.24`) by `+0.14` (`12.25B` = `2.5x` smaller!)**.
  - **`W6C-M7-r160-norgpo-dev` (`12.25B` Track B 5-way Rank-160 Iso-C)**: **`60.28`** `dev` (`P 62.41 / R 59.24`, **all-time `bn=58.27` & `en=62.49` records**; beats `30.7B` on 3/4 languages).
  - **Self-Protective GenMBR Kill-Guard Confirmed Independently Twice**: Self-MoA synthesis regressed Macro F1 (`-0.1704`, `p=0.9985` on `s1337`; `-0.0884`, `p=0.921` on `r160`; win rate `<= 9.12% < 15%`), automatically blocked (`kept_genmbr=false`).
- **ACL System Paper (`paper/main.pdf`)**: Complete 8-page ACL system paper (`4.00` main pages, `0` warnings, `0.0pt` overfull, 3 publication-grade figures, verified BibTeX).
