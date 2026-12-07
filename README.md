# TaskQA — BLP-2027 Subtask 2B: Single-Model Multilingual Cultural QA (`CULTURA-MBR`)

Workspace nghiên cứu tự trị và mã nguồn thực nghiệm cho cuộc thi **BLP-2027 Shared Task 2 — Subtask 2B: Multilingual Cultural Question Answering (`2B All Languages (macro)` — Bangla `bn`, English `en`, Assamese `as`, Hindi `hi`)** tại **BLP Workshop @ NAACL 2027**, vận hành trên hạ tầng **NVIDIA RTX PRO 6000 Blackwell (96GB VRAM)** với tuân thủ tuyệt đối luật **1 mô hình đa ngôn ngữ duy nhất (`Single Multilingual Model`)**.

---

## Kết Quả Chính Thức & Các Cột Mốc Đột Phá (`Waves 0–5`, `63` Runs trên `RTX PRO 6000`)

| Hạng | Mã Run | Mô hình Đa ngôn ngữ Duy nhất & Phương pháp | Tham số | `dev` Macro BS-F1 (`5,146` QA) | `dev_test` Chính thức (`10,392` QA) | Ghi chú Khoa học & Kiểm định |
|---:|---|---|---:|---:|---:|---|
| — | Baseline BTC | Official Organizer Baseline | — | `51.30` | `51.30` (`0.5130`) | `BS-P = 56.35 / BS-R = 48.02` |
| — | `LinguaMind AI` | EvalAI Public Leaderboard #2 | — | — | `53.55` (`0.5355`) | `BS-P = 57.01 / BS-R = 51.59` |
| — | **`Learners ((mix_v7))`** | **EvalAI Public Leaderboard #1** | — | — | **`56.34` (`0.5634`)** | `BS-P = 58.67 / BS-R = 55.34` |
| **`#1`** | **`W4-X8`** | **`Google Gemma-4-31B-IT` + `Soft EOS` + `CULTURA-MBR`** | `30.7B` | **`60.24`** (`62.10 / 59.44`) | **`57.69` (`0.5769`)** | **`+1.35` pts vượt Public #1**, `18/18` nhóm văn hóa `+`, `100.00%` Script ([`best_checkpoint/task.zip`](submissions/best_checkpoint/task.zip)) |
| **`#2`** | **`W5-M2`** | **`Ministral-3-14B-2512` + `Soft EOS` + `CULTURA-MBR`** | **`14.0B`** | **`59.81`** (`61.81 / 58.86`) | *(Giữ kín niêm phong)* | **Á quân toàn chiến dịch ở `14B`**, kỷ lục **`as = 62.32`**, `18/18` nhóm văn hóa `+` (`p = 0.0000`) |
| **`#3`** | **`W4-X9`** | **`Sarvam-M-24B` + `Soft EOS` + `CULTURA-MBR`** | `23.6B` | **`59.58`** (`61.54 / 58.70`) | **`56.73` (`0.5673`)** | Vượt Public #1 độc lập trên họ Mistral Indic, `18/18` nhóm văn hóa `+`, `100.00%` Script |
| `#4` | `W4-X3` | `Google Gemma-4-31B-IT` + `E13 UniMax` + `NEFTune` (Greedy) | `30.7B` | `59.34` (`62.62 / 57.42`) | *(Giữ kín)* | `+0.99` vượt `Qwen3-32B` (`p = 0.0000`), sinh `15.5k` câu trong `1.71h` |
| `#5` | `W5-M1` | `Google Gemma-4-12B-IT` + `Soft EOS` + `CULTURA-MBR` | `12.0B` | `59.21` (`61.16 / 58.34`) | *(Giữ kín)* | `+0.79` vượt Greedy (`p = 0.0000`), `17/18` nhóm văn hóa `+`, tổng MBR `2.96h` |
| `#6` | `W4-G2` | `Qwen3-14B Rank-96 Iso-C` + `Soft EOS` + `CULTURA-MBR` | `14.8B` | `59.13` (`60.75 / 58.45`) | *(Giữ kín)* | Hợp nhất làm trắng cực 3 quỹ đạo trực giao (`58.71` Greedy → `59.13` MBR) |
| `#7` | `W5-X3` | `Ola Krutrim-2-12B-Instruct` + `E13 UniMax` + `NEFTune` (Greedy) | `12.2B` | `58.96` (`61.87 / 57.32`) | *(Giữ kín)* | `as = 60.23`, thắng có ý nghĩa thống kê `Qwen3-32B` (`58.35`, `p = 0.0120`) ở `12.2B` |

---

## Báo Cáo Nghiên Cứu, Thiết Kế Bài Báo & Kiểm Toán Độc Lập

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
├── kaggle/
│   ├── kaggle_run.json          # Cấu hình profiles GPU: rtx (NvidiaRtxPro6000 96GB), l4x4 (NvidiaL4), t4
│   └── queue.json               # Hàng đợi thực nghiệm tự động theo đợt (Wave W0 -> W5)
├── tools/
│   ├── make_llm_notebook.py     # Trình sinh tự động taskqa_llm.ipynb (Engine v2.5: đa kiến trúc, Iso-C Merge, CULTURA-MBR)
│   ├── kaggle_run.py            # CLI chính: accounts, quota, setup, push, runs, wait, fetch, report, compare
│   ├── setup_accounts.py        # Khởi tạo đồng loạt tài khoản Kaggle (dataset + offline Layer-9 BERTScore scorers)
│   ├── stage_llm_kaggle.py      # Stage offline 11+ LLM đa kiến trúc từ HuggingFace thẳng lên Kaggle Cloud
│   ├── scheduler.py             # Điều phối chạy song song hàng đợi thí nghiệm kèm kiểm tra sẵn sàng stage-*
│   ├── paper_tables_and_spectral_stats.py # Phân tích phổ SVD/Grassmann 280 tầng LoRA & xuất bảng bài báo
│   └── unseal_dev_test.py       # Mở niêm phong điểm dev_test có ghi nhật ký kiểm toán (tối đa 2 lần)
├── taskqa_llm.ipynb             # Notebook thực nghiệm chuẩn hóa (sinh tự động 100% từ tools/make_llm_notebook.py)
├── data_rag/                    # Kho tri thức Wikipedia văn hóa 4 ngôn ngữ không rò rỉ (77,333 đoạn)
├── submissions/
│   ├── best_checkpoint/         # Gói nộp Quán quân W4-X8 (60.24 dev / 0.5769 dev_test, format_checker PASSED)
│   └── *_backup/                # 15 gói nộp dự phòng đơn mô hình đã kiểm định (W5-M2 59.81, W4-X9 56.73, ...)
├── docs/ & literature/          # Thiết kế bài báo, bảng phân tích phổ, giao thức chống rò rỉ & tổng quan tài liệu
├── src/, scripts/ & tests/      # Module Python lõi, script phụ trợ & bộ kiểm thử tương thích đa kiến trúc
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

# 2. Tái sinh notebook chuẩn hóa Engine v2.5 và chạy bộ kiểm thử tương thích đa kiến trúc:
& $PY tools\make_llm_notebook.py
& $PY -m pytest tests\test_multi_arch_compatibility.py tests\test_engine_v24.py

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
