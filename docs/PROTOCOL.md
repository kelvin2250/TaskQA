# Protocol Nghiên cứu & Thực nghiệm — BLP-2027 Task 2 (`CULTURA-MBR`)

Tài liệu này quy định giao thức thực nghiệm khép kín (kế thừa từ quy trình nghiên cứu của `vicoqa` và điều chỉnh theo đúng luật chính thức của **BLP-2027 Task 2 @ NAACL 2027**).

---

## 1. Phân tách Tập dữ liệu & Chống Rò rỉ (Zero-Leakage Contract)

| Tập dữ liệu | Số mẫu | Vai trò bắt buộc | Quy tắc kiểm soát |
|---|---:|---|---|
| **`train`** | `37,301` | Huấn luyện SFT LoRA & làm kho truy xuất ví dụ mẫu nội bộ (`RegionalExemplarBank`). | Khi truy xuất ví dụ BM25 lúc train, bắt buộc loại trừ chính `id` đang xét (`exclude_id = row["id"]`). |
| **`dev`** | `5,146` | **Tập duy nhất dùng để chọn mô hình, prompt, số shot, siêu tham số, ngưỡng Gated RAG và MBR.** | Mọi lệnh `kaggle_run.py report`, `compare`, `runs --leaderboard` chỉ đọc `best_dev_*`. |
| **`dev_test`** | `10,392` | Bộ test gốc của bài báo MultiNativQA (bảng xếp hạng Development phase trên EvalAI). | Mặc định `SEAL_DEV_TEST=True` lưu điểm trong `sealed_dev_test/` và đóng gói `submission_dev_test/task.zip`. Có thể mở điểm đã lưu của các run hoàn tất để báo cáo, không giới hạn số lượt. Dùng `dev` để chọn cấu hình; giữ `dev_test` ngoài dữ liệu train và kho truy xuất. |
| **`test`** *(15/01/2027)* | *Blind* | Bộ test mù vòng Evaluation chính thức (không có cột `answer`). | Chỉ chạy các cấu hình Finalist đã khóa hoàn toàn từ trước. |

---

## 2. Quy tắc Kiến trúc theo Luật BTC

1. **Subtask 2A (Monolingual QA — 4 bảng xếp hạng `2A-bn`, `2A-en`, `2A-as`, `2A-hi`):**
   - Mỗi ngôn ngữ dùng **1 model riêng biệt**. Các ngôn ngữ khác nhau được phép dùng backbone / số epoch / cấu hình khác nhau (ví dụ `as` ít dữ liệu train 4 epochs, `bn`/`hi`/`en` train 2 epochs).
   - Có thể gộp cả 4 job (`M2A_bn`, `M2A_en`, `M2A_as`, `M2A_hi`) chạy song song trên 4 GPU của 1 máy `l4x4` qua `tools/pack_run.py`.
2. **Subtask 2B (Multilingual QA — 4 bảng lẻ + bảng tổng `2B-All`):**
   - Bắt buộc dùng **duy nhất 1 model đa ngôn ngữ** (được train chung trên cả 4 ngôn ngữ) để sinh đáp án cho mọi dòng dự đoán nộp ở `2B`.
   - Được phép lấy mẫu nhiều ứng viên từ **chính model đó** để chọn bằng MBR (`DECODE_MODE="mbr_bertscore"`), hoặc gộp trọng số các seed của cùng kiến trúc (`SOUP_ADAPTERS`) thành 1 model duy nhất trước khi suy luận.

---

## 3. Vòng lặp Nghiên cứu Chuẩn (Hypothesis-Driven Loop)

Mỗi ý tưởng mới (Prompt, Upsampling, NEFTune, Backbone mới, Gated RAG, MBR) luôn đi qua đúng **5 bước**:

1. **Đặt giả thuyết rõ ràng (`--why`):** Ghi 1 câu giả thuyết khi push (vd. *"Upsample Assamese x4 trong 2B có nâng BS-F1 của `as` mà không làm giảm `bn`/`en`/`hi`?"*).
2. **Smoke Test (`RUN_MODE=smoke`, ~3 phút):** Kiểm tra không lỗi code, không tràn VRAM, xác nhận đúng GPU (`NVIDIA L4` × 4 hoặc `RTX PRO 6000`), kiểm tra bộ chấm điểm offline chạy mượt.
3. **Chạy Wave song song trên 14 tài khoản (`scheduler.py` / `kaggle_run.py`):** Luôn có **Matched Control** (chỉ thay đổi đúng 1 biến số cần kiểm chứng).
4. **Mổ xẻ kết quả trên `dev` (`report` & `compare`):**
   - Nhìn chênh lệch `BS-P` vs `BS-R` để chẩn đoán bệnh độ dài (dài dòng làm tụt `BS-P`, quá cụt làm tụt `BS-R`).
   - Nhìn bảng `Theo Vùng (lang_region)` (`bn_bd` vs `bn_in`, `en_bd` vs `en_qa`) để phát hiện nhầm lẫn văn hóa/luật pháp địa phương.
   - Nhìn bảng `Theo Category (18 chủ đề)` để biết nhóm nào đang kéo tụt điểm — **chỉ bật Gated RAG cho những `category` thực sự thiếu tri thức sự kiện** và chỉ giữ nếu `compare` trên `dev` dương rõ rệt.
5. **Báo cáo điểm Dev-test (`unseal_dev_test.py`):** Mở điểm đã chấm của các run hoàn tất và ghi từng run mới được mở vào `runs/kaggle/unseal_audit.jsonl`. Ghi rõ các run chỉ có điểm Dev và các run đã có điểm Dev-test trong bảng báo cáo.
