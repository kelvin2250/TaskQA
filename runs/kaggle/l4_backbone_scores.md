# So sánh backbone TaskQA 2B trên 4×L4

Mỗi mô hình được SFT trên cùng dữ liệu bốn ngôn ngữ. E26 chạy lại với cùng RAG có ngưỡng và CULTURA-MBR, tắt GenMBR.
Dev gồm 5.146 câu. Dev-test gồm 10.392 câu và được mở niêm phong có ghi audit để báo cáo.
Các điểm là BERTScore macro trên thang 0–100. Khoảng tin cậy 95% của chênh lệch dùng paired bootstrap phân tầng theo ngôn ngữ trên Dev.

Trạng thái `running` của scheduler gồm cả notebook đang chờ GPU trên Kaggle.

| Mô hình | Account | Smoke SFT | SFT full | Smoke E26 | E26 full | Dev E26 F1/P/R | Dev-test E26 F1/P/R | Δ Dev E26 so với SFT cùng model [CI] | Δ Dev E26 so với Qwen 2.5 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| meta-llama/Llama-3.1-8B-Instruct | acc8 | pending | pending | pending | pending | — | — | — | — |
| Qwen/Qwen2.5-7B-Instruct | acc10 | failed | pending | pending | pending | — | — | — | — |
| google/gemma-3-4b-it | default | pending | pending | pending | pending | — | — | — | — |
| CohereLabs/tiny-aya-fire | acc2 | pending | pending | pending | pending | — | — | — | — |
| Qwen/Qwen3-4B | acc3 | failed | pending | pending | pending | — | — | — | — |
| mistralai/Mistral-7B-Instruct-v0.3 | acc5 | pending | pending | pending | pending | — | — | — | — |

## Điểm theo ngôn ngữ và dấu vết run

| Run | Dev macro F1/P/R | Dev-test macro F1/P/R | Dev AS/BN/EN/HI | Dev-test AS/BN/EN/HI | Thư mục |
|---|---|---|---|---|---|
