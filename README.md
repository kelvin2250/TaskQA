# TaskQA — BLP-2027 Subtask 2B: Single-Model Multilingual Cultural QA (`CULTURA-MBR`)

Workspace nghiên cứu tự trị và mã nguồn thực nghiệm cho cuộc thi **BLP-2027 Shared Task 2 — Subtask 2B: Multilingual Cultural Question Answering (`2B All Languages (macro)` — Bangla `bn`, English `en`, Assamese `as`, Hindi `hi`)** tại **BLP Workshop @ NAACL 2027**, vận hành trên hạ tầng **NVIDIA RTX PRO 6000 Blackwell (96GB VRAM)** với tuân thủ tuyệt đối luật **1 mô hình đa ngôn ngữ duy nhất (`Single Multilingual Model`)**.

---

## Kết Quả Chính Thức & Các Cột Mốc Đột Phá (`Waves 0–6`, `91` Runs trên `RTX PRO 6000`)

| Hạng | Mã Run | Mô hình Đa ngôn ngữ Duy nhất & Phương pháp | Tham số | `dev` Macro BS-F1 (`5,146` QA) | `dev_test` Chính thức (`10,392` QA) | Ghi chú Khoa học & Kiểm định |
|---:|---|---|---:|---:|---:|---|
| — | Baseline BTC | Official Organizer `mT5-Base` Baseline | `0.58B` | — | `51.30` (`0.5130`) | `BS-P = 56.35 / BS-R = 48.02` |
| — | `LinguaMind AI` | EvalAI Public Leaderboard #2 | — | — | `53.55` (`0.5355`) | `BS-P = 57.01 / BS-R = 51.59` |
| — | **`Learners ((mix_v7))`** | **EvalAI Public Leaderboard #1** | — | — | **`56.34` (`0.5634`)** | `BS-P = 58.67 / BS-R = 55.34` |
| **`#1`** | **`W6C-M7a`** | **`Krutrim-2-12B-IT` + RRF Tie-Cap + `BGE-M3` + View-4 RAG + `CULTURA-MBR v2`** | **`12.25B`** | **`60.55`** (`62.97 / 59.26`) | *(Giữ kín niêm phong)* | **Kỷ lục mới toàn chiến dịch ở `<= 14B` (`+0.31` trên `30.7B`)**, **`as = 62.76`**, `+0.54*` vs `W6-M1a` (`p = 0.0000`), `18/18` nhóm `+` vs `W5-X3` |
| **`#2`** | **`W6C-M7-Ship`** | **`Krutrim-2-12B-IT` + RRF Tie-Cap + `BGE-M3` + View-4 RAG (`K={12,5,5,4}`)** | **`12.25B`** | **`60.49`** (`62.89 / 59.22`) | *(Đã đóng gói nộp)* | **`+0.48*` vs `W6-M1a` (`p = 0.0040`)**, `100.0%` Script ([`best_sub14b_checkpoint/task.zip`](submissions/best_sub14b_checkpoint/task.zip)) |
| **`#3`** | **`W6C-M7-TrB`** | **`Krutrim-2-12B-IT` Track B Anchored `5-way Rank-160 Iso-C` + View-4 RAG** | **`12.25B`** | **`60.35`** (`62.50 / 59.31`) | *(Giữ kín)* | Kỷ lục **`bn = 58.59`** toàn dự án & **`hi = 58.89`** nhóm `<= 14B` (`60.30` trên `4-way Rank-128`, **`en = 62.55`**) |
| **`#4`** | **`W4-X8`** | **`Google Gemma-4-31B-IT` + `Soft EOS` + `CULTURA-MBR`** | `30.7B` | **`60.24`** (`62.10 / 59.44`) | **`57.69` (`0.5769`)** | **`+1.35` pts vượt Public #1**, `18/18` nhóm văn hóa `+`, `100.00%` Script ([`best_checkpoint/task.zip`](submissions/best_checkpoint/task.zip)) |
| `#5` | `W6-M1a` | `Krutrim-2-12B-IT` + `CULTURA-MBR v2` (`+1.06*` vs `W5-X3`) | `12.25B` | `60.01` (`62.64 / 58.56`) | *(Đã lưu backup)* | Vượt `Ministral-3-14B` (`W6-M1b = 59.84`, `W5-M2 = 59.81`) trên cả `4/4` ngôn ngữ |
| `#6` | `W4-X9` | `Sarvam-M-24B` + `Soft EOS` + `CULTURA-MBR` | `23.6B` | `59.58` (`61.54 / 58.70`) | **`56.73` (`0.5673`)** | Vượt Public #1 độc lập trên họ Mistral Indic, `18/18` nhóm văn hóa `+`, `100.00%` Script |
| `#7` | **`W6B-M5a`** | **`Krutrim-2-12B-IT` + RRF Tie-Cap Fix (Greedy, `0.81h`)** | **`12.25B`** | **`59.50`** (`62.51 / 57.77`) | *(Giữ kín)* | **`+0.55*` vs `W5-X3` (`58.96`, `p = 0.0000`)**, vượt `30.7B` Greedy (`W4-X3 = 59.34`) nhanh gấp `2.1×` |
| `#8` | `W5-M1` / `W4-G2` | `Gemma-4-12B-IT` (`11.91B`) / `Qwen3-14B Rank-96 Iso-C` (`14.8B`) + `MBR` | `11.9–14.8B` | `59.21` / `59.13` | *(Giữ kín)* | `CULTURA-MBR` nâng có ý nghĩa thống kê cả 5/5 họ kiến trúc (`p <= 0.0045`) |

---

## Bài Báo Hệ Thống ACL (`paper/main.pdf`), Báo Cáo Nghiên Cứu & Kiểm Toán Độc Lập

- **[`paper/main.pdf`](paper/main.pdf)** ([`paper/main.tex`](paper/main.tex), [`paper/custom.bib`](paper/custom.bib), [`paper/generate_figures.py`](paper/generate_figures.py)): **Bài báo hệ thống BLP-2027 Shared Task 2B chuẩn ACL (8 trang: đúng 4.00 trang nội dung chính + References + Appendix, `0` lỗi/cảnh báo biên dịch, 3 hình 300-DPI sinh trực tiếp từ dữ liệu thực nghiệm)**.
- **[`docs/exp_plan_sub14b.md`](docs/exp_plan_sub14b.md)** & **[`docs/sub14b_error_forensics.md`](docs/sub14b_error_forensics.md)**: Kế hoạch & phân tích lỗi chuyên sâu chiến dịch Level-3 `<= 14.0B` (Wave 6, khóa ngân sách `56.70h / 60.00h` GPU, bóc tách RRF rank-cap eviction `-98.1%`, `HC-Dr. GRPO`, `LOO GenMBR` kill-guard `5/5` runs).

- **[`runs/FINAL_SPRINT_REPORT.md`](runs/FINAL_SPRINT_REPORT.md)**: Báo cáo tổng kết toàn diện chiến dịch tự trị (Đợt 0 → Đợt 5), bảng tiến trình phương pháp, quy luật mở rộng trên **11 mô hình thuộc 7 họ kiến trúc (`7B → 32.8B`)** và ma trận `CULTURA-MBR` trên 5 mô hình.
- **[`docs/paper_blueprint_and_sota_eval.md`](docs/paper_blueprint_and_sota_eval.md)**: Đánh giá SOTA có kiểm chứng và đề cương bộ đôi bài báo khoa học (**Paper 1**: *BLP-2027 System Paper @ NAACL 2027*; **Paper 2**: *ACL/EMNLP Main Track qua ARR*).
- **[`docs/paper_tables_and_spectral_forensics.md`](docs/paper_tables_and_spectral_forensics.md)**: Số liệu đo phổ Grassmann trên `280` tầng LoRA của `Qwen3-14B`, chứng minh thực nghiệm định lý hợp nhất làm trắng cực đẳng hướng **`Rank-96 Iso-C`** kèm bảng giai thừa `2×2` (`W4-G3`) và phân rã 18 nhóm văn hóa.
- **[`runs/RED_TEAM_AUDIT_REPORT.md`](runs/RED_TEAM_AUDIT_REPORT.md)**: Báo cáo kiểm toán độc lập xác nhận **`PASS 4/4 Gates`** (tuân thủ 1 mô hình duy nhất, `0%` rò rỉ `dev_test`, `100.0000%` chuẩn chữ viết `as`/`bn`/`en`/`hi`, khóa phần cứng `RTX PRO 6000` và đối khớp số liệu).
- **[`docs/exp_plan_w3_w4.md`](docs/exp_plan_w3_w4.md)** & **[`research-state.yaml`](research-state.yaml)**: Kế hoạch thực nghiệm có tiêu chí dừng (`Kill Criterion`) và nhật ký trạng thái toàn bộ các giả thuyết.

---

## Cấu Trúc Thư Mục

```text
TaskQA/
├── external/blp27_task2/        # Git submodule repo chính thức BTC (data/, scorer/, format_checker/)
├── paper/                       # Bài báo hệ thống chuẩn ACL (main.pdf 8 trang, main.tex, custom.bib, generate_figures.py, figures/)
├── kaggle/
│   ├── kaggle_run.json          # Cấu hình profiles GPU: rtx (NvidiaRtxPro6000 96GB), l4x4 (NvidiaL4), t4
│   └── queue.json               # Hàng đợi thực nghiệm tự động theo đợt (Wave W0 -> W6C)
├── tools/
│   ├── make_llm_notebook.py     # Trình sinh tự động taskqa_llm.ipynb (Engine v2.5.1: đa kiến trúc, RRF Tie-Cap, Iso-C, HC-Dr. GRPO, CULTURA-MBR v2)
│   ├── kaggle_run.py            # CLI chính: accounts, quota, setup, push, runs, wait, fetch, report, compare
│   ├── setup_accounts.py        # Khởi tạo đồng loạt tài khoản Kaggle (dataset + offline Layer-9 BERTScore scorers)
│   ├── stage_llm_kaggle.py      # Stage offline 12+ LLM & BGE-M3 / Reranker-v2-M3 lên Kaggle Cloud
│   ├── prepare_w6_phase2_adapters.py # Kiểm định phổ Grassmann 5x5 (280 tầng) & đóng gói adapter Phase 2-3 đa tài khoản
│   ├── check_level3_budget.py   # Chốt chặn kiểm toán ngân sách GPU Wave 6 (56.70h / 60.00h hard cap)
│   ├── scheduler.py             # Điều phối chạy song song hàng đợi thí nghiệm kèm hot-reload & auto-chain
│   ├── paper_tables_and_spectral_stats.py # Phân tích phổ SVD/Grassmann 280 tầng LoRA & xuất bảng bài báo
│   └── unseal_dev_test.py       # Mở niêm phong điểm dev_test có ghi nhật ký kiểm toán (tối đa 2 lần)
├── taskqa_llm.ipynb             # Notebook thực nghiệm chuẩn hóa (sinh tự động 100% từ tools/make_llm_notebook.py)
├── data_rag/                    # Kho tri thức Wikipedia văn hóa 4 ngôn ngữ không rò rỉ (77,333 đoạn)
├── submissions/
│   ├── best_sub14b_checkpoint/  # Gói nộp Quán quân <=14B W6C-M7-Ship (12.25B, 60.49 dev, SHA-256 2F6704B3...)
│   ├── best_checkpoint/         # Gói nộp Quán quân 30.7B W4-X8 (60.24 dev / 0.5769 dev_test, SHA-256 80A2B371...)
│   └── *_backup/                # 19 gói nộp dự phòng đơn mô hình đã kiểm định (W6C-M7-R128 60.30, W6-M1a 60.01, ...)
├── docs/ & literature/          # Thiết kế bài báo, phân tích lỗi Sub-14B, bảng phân tích phổ & tổng quan tài liệu
├── src/, scripts/ & tests/      # Module Python lõi, script phụ trợ & 34 unit tests (Engine v2.3–v2.5.1, đa kiến trúc)
└── runs/                        # Báo cáo tổng kết, kiểm toán độc lập, EDA, registry.json, manifest & compare CI
```

---

## Khởi Chạy Nhanh Quy Trình Nghiên Cứu & Đánh Giá

Xem hướng dẫn cài đặt đa tài khoản tại [`docs/HUONG-DAN-KAGGLE-14ACC.md`](docs/HUONG-DAN-KAGGLE-14ACC.md) và quy chế tại [`AGENTS.md`](AGENTS.md) / [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

```powershell
Set-Location d:\TaskQA
$PY = "C:\Users\phatt\AppData\Local\Programs\Python\Python313\python.exe"

# 1. Sao chép .env.example -> .env, điền KAGGLE_USERNAME / KAGGLE_API_TOKEN và kiểm tra hạn ngạch:
& $PY tools\setup_accounts.py --check-only

# 2. Tái sinh notebook chuẩn hóa Engine v2.5.1 và chạy trọn bộ 34 unit tests:
& $PY tools\make_llm_notebook.py
& $PY -m pytest tests\ -v

# 3. Chạy cổng kiểm tra Smoke Gate (2–5 phút) trên NVIDIA RTX PRO 6000 (--profile rtx):
& $PY tools\kaggle_run.py push --experiment E13_unimax_clean_v1 --name smoke `
  --profile rtx --kernel-source stage-gemma4-31b-p1 --set RUN_MODE=smoke

# 4. Vận hành tự động hàng đợi thí nghiệm song song trong kaggle/queue.json:
& $PY tools\scheduler.py

# 5. Xem bảng xếp hạng toàn chiến dịch, báo cáo chi tiết 18 nhóm văn hóa & kiểm định Paired Bootstrap 95% CI:
& $PY tools\kaggle_run.py runs --leaderboard
& $PY tools\kaggle_run.py report w4x8g431bmbr
& $PY tools\kaggle_run.py compare w4x3g431b w4x8g431bmbr
```
