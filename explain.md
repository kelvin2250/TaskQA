# TaskQA 2B — Pipeline đạt 60,55 Dev

**W6C-M7a** là cấu hình có điểm Dev cao nhất trong bảng run hiện tại. Toàn bộ đáp án Bangla, English, Assamese và Hindi do **một Krutrim‑2‑12B‑Instruct đã fine-tune chung** sinh. Hệ thống tìm ví dụ QA trong train, bổ sung Wikipedia ở những câu vượt bộ lọc, rồi dùng **CULTURA‑MBR v2** chọn một bản nháp. Điểm 60,55 là Macro BERTScore F1 trên Dev, tính trung bình đều bốn ngôn ngữ. [Bảng run](runs/kaggle/results.csv) · [Manifest M7a](runs/kaggle/taskqa-e26-m7-pareto-genmbr-w6cm7akrutracka/20261209T034340/taskqa_runs/20261208T184345_E26_m7_pareto_genmbr_43045fbe/manifest.json)

## 1. Huấn luyện một Krutrim cho cả bốn ngôn ngữ

Nhánh `W5-X3` fine-tune Krutrim bằng **SFT + rsLoRA** (hạng 32, `α=64`) và **NEFTune** (`α=5`, thêm nhiễu nhỏ vào embedding lúc học). Từ **37.301 cặp QA train chính thức** của MultiNativQA, Clean Train giữ 34.716 mẫu. Cách trộn UniMax-style tăng lượt gặp dữ liệu theo nhóm ngôn ngữ và vùng. Sau lọc, Assamese tăng từ **1.097 lên 3.840 lượt** trong tổng 41.306 lượt huấn luyện. Prompt train có hướng dẫn theo vùng và tối đa hai ví dụ lấy từ train bằng BM25. Exemplar dropout 35% giúp mô hình quen với prompt thiếu ví dụ. [Log train W5-X3](runs/kaggle/taskqa-e13-unimax-clean-v1-w5x3kru212b/20261207T010747/taskqa-e13-unimax-clean-v1-w5x3kru212b.log) · [Manifest train](runs/kaggle/taskqa-e13-unimax-clean-v1-w5x3kru212b/20261207T010747/taskqa_runs/20261206T171656_E13_unimax_clean_v1_5b9d6ec4/manifest.json)

M7a tái tạo nền `s1337_control` từ adapter `W5-X3` và nạp artifact của nhánh M6. Log M6 ghi hệ số cập nhật GRPO được chọn là **`α=0`**. Mã export nhân phần cập nhật với hệ số này trước khi lưu. Vì vậy, tên adapter trong manifest chưa phải bằng chứng GRPO đóng góp vào 60,55. [Log chọn hệ số M6](runs/kaggle/taskqa-e25-m6-hc-dr-grpo-w6bm6akrugrpo/20261209T004331/taskqa_runs/20261208T174237_E25_m6_hc_dr_grpo_f0dc4463/training_log.json) · [Mã export adapter](tools/make_llm_notebook.py#L5875)

## 2. Trả lời một câu hỏi

1. **Tìm tối đa hai cặp QA mẫu từ train.** Ưu tiên đúng ngôn ngữ và vùng. Hệ thống gộp ba bảng xếp hạng bằng **RRF**. BM25 theo từ tìm từ khóa trùng, BM25 theo cụm ký tự xử lý khác biệt chính tả, còn BGE‑M3 tìm câu gần nghĩa. RRF giới hạn điểm thưởng trùng chủ đề để tránh đẩy ví dụ sát câu hỏi ra khỏi top 2. Đây là bước gần nhất với cách `king001` tìm QA theo vùng. [Mã tìm ví dụ](tools/make_llm_notebook.py#L1040)
2. **Thêm ngữ cảnh Wikipedia khi phù hợp.** Dữ liệu ngoài là **77.333 đoạn mở đầu bài Wikipedia** từ snapshot `20231101`, được lọc, làm sạch và lưu offline. Khi điểm BM25 của ví dụ train gần nhất thấp, hệ thống tìm tối đa bốn đoạn Wiki cùng ngôn ngữ rồi dùng **BGE‑Reranker-v2-M3** chấm lại. Nếu đoạn tốt nhất đạt **0,68**, hệ thống đưa tối đa một đoạn vào phiên bản prompt riêng, gọi là **View 4**. Log M7a ghi **373/5.146 câu Dev (7,25%)** có ít nhất một bản nháp sinh với Wiki. [Manifest kho Wiki](data_rag/BUILD_MANIFEST.json) · [Mã lọc đoạn](tools/make_llm_notebook.py#L1368) · [Log M7a](runs/kaggle/taskqa-e26-m7-pareto-genmbr-w6cm7akrutracka/20261209T034340/taskqa-e26-m7-pareto-genmbr-w6cm7akrutracka.log)
3. **Cùng một Krutrim sinh các bản nháp.** Mỗi câu có một bản greedy và thêm **16/6/6/5** lượt lấy mẫu min‑p tương ứng **Assamese/Hindi/Bangla/English**. Các prompt dùng hai ví dụ theo thứ tự thường, hai ví dụ đảo thứ tự, hoặc chỉ ví dụ top 1. Câu có Wiki dành 1–2 lượt trong ngân sách cho View 4. **Soft EOS** khuyến khích câu giải thích đầy đủ hơn. **Dynamic Horizon** nhận diện câu cần trả lời ngắn để gỡ ràng buộc đó khi phù hợp. [Mã sinh](tools/make_llm_notebook.py#L4486)
4. **CULTURA‑MBR v2 chọn một bản nháp.** Hệ thống dùng encoder BERTScore Layer 9 theo ngôn ngữ để so các bản nháp với nhau. Điểm nội bộ `Fβ` thay đổi theo vùng và loại câu, giúp cân bằng đủ ý với trả lời đúng trọng tâm. Sau khi làm sạch đầu ra và kiểm tra hệ chữ, hệ thống xuất một đáp án cho mỗi ID. M7a cũng thử **GenMBR**, tức sinh thêm câu tổng hợp từ các bản nháp. Dev giảm từ **60,5498 xuống 60,4271**, nên gói cuối giữ lựa chọn của MBR v2. [Mã MBR](tools/make_llm_notebook.py#L4105) · [Ablation GenMBR](runs/kaggle/taskqa-e26-m7-pareto-genmbr-w6cm7akrutracka/20261209T034340/taskqa_runs/20261208T184345_E26_m7_pareto_genmbr_43045fbe/genmbr_ablation.json)

## 3. Các mốc điểm cần phân biệt

| Run | Dev | Dev-test | Cấu hình |
| --- | ---: | ---: | --- |
| **M7a** | **60,55** | Có gói chạy lại. Audit chưa ghi điểm khi đối chiếu ngày 13/12/2026. | Pipeline trên, ngân sách mẫu 16/6/6/5 ngoài greedy. |
| **s1337-full-ship** | 60,49 | 57,91 | Nạp trực tiếp adapter `W5-X3`. Cùng cách truy xuất QA, View 4 và MBR v2, với ngân sách mẫu 12/5/5/4. |
| **r128-full-ship** | 60,30 | 58,12 | Gộp bốn adapter Krutrim bằng Iso‑C trước khi chạy suy luận. |

Điểm 60,55 đo **cả pipeline**. Để biết Wikipedia tự nó giúp bao nhiêu, cần so bật/tắt View 4 trên cùng checkpoint, cùng ví dụ train và cùng ngân sách sinh. Tỷ lệ 7,25% chỉ đo số câu đã sinh bản nháp có Wiki. [Bảng điểm Dev theo run](runs/kaggle/results.csv) · [Audit Dev-test](runs/kaggle/unseal_audit.jsonl) · [Gói Dev-test của M7a chạy lại](runs/kaggle/taskqa-e26-m7-pareto-genmbr-dt01-w6cm7akr/20261213T122208/taskqa_runs/20261212T184442_E26_m7_pareto_genmbr_43045fbe/submission_dev_test/task.zip)

Chi tiết các nhánh đã thử và bằng chứng so sánh nằm trong [báo cáo Wave 6](docs/exp_plan_sub14b.md), [bản thảo hệ thống](paper/main.tex) và [paper SemEval của king001](https://aclanthology.org/2026.semeval-1.142/).
