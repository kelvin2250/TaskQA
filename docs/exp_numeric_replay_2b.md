# Exp 2B — kiểm chứng dữ kiện trên cache Krutrim

## Giả thuyết và đối chứng

Đơn vị so sánh là cùng câu hỏi, cùng checkpoint và cùng tập ứng viên gốc của W6C-M7a. Đóng băng MBR v2 làm đối chứng. Contrast chính là chọn theo bằng chứng rồi quay về MBR khi thiếu căn cứ, so với chính MBR trên toàn dev. Chốt chính sách trước khi xem điểm. Vote, tần suất giá trị, tráo nguồn sai thực thể và các chính sách địa danh phục vụ giải thích cơ chế. Nếu dùng các biến thể này để chọn chính sách sau khi xem kết quả, ghi rõ phân tích thăm dò.

Ưu tiên Wikipedia đã cố định trong data_rag/BUILD_MANIFEST.json làm bằng chứng độc lập với answer bank. So sánh nguồn QA train riêng, báo cáo tỷ lệ câu và đáp án trùng train. Hai nguồn có cấu trúc và độ bao phủ khác nhau. Một lần lặp lại của cùng văn bản không phải hai nguồn độc lập. Đo tỷ lệ đủ điều kiện, tỷ lệ đổi đáp án, chi phí, tỷ lệ truy xuất đúng đối tượng và số lỗi mới. Hạn chế đề xuất sửa sang các ứng viên cùng ngôn ngữ có sẵn trong pool.

**Kill criterion.** Không chuyển sang huấn luyện hoặc thay anchor khi placebo đem lại lợi ích tương đương, số sửa sai ≥ số sửa đúng trong đánh giá factual, hoặc cận dưới paired bootstrap 95% trên toàn dev ≤ 0. Nếu selector giữ nguyên toàn bộ đáp án, báo cáo coverage bằng 0 và dừng nhánh cấu hình đó. Một smoke chỉ chứng minh đường chạy. Không suy ra điểm thi từ smoke, oracle hoặc số lần trùng chữ số.

## Pilot để phân biệt lỗi sinh và lỗi chọn

Môi trường chấm trên máy này là `.venv/Scripts/python.exe` (Python 3.13, dùng lại PyTorch 2.6.0+cu124 và Transformers 4.57.1 đã cài). Cài riêng trong venv bert-score 0.3.13, huggingface-hub 0.36.2 và normalizer của csebuetnlp ở commit d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9. Trọng số ba encoder có sẵn ở `runs/_hf_scorers`. Đây là môi trường đánh giá local. Hai xung đột pip báo với datasets/fsspec và unstructured/emoji liên quan đến gói dùng chung ngoài luồng chấm này.

Đã tạo ballot từ 200 câu dev, lấy ngẫu nhiên 50 câu mỗi ngôn ngữ, seed 20261210. Tệp ballot.csv có một hàng cho mỗi ứng viên khác nhau sau khi bỏ bản trùng nguyên văn, trộn thứ tự, có tổng cộng 1.482 hàng. Với mỗi câu, mọi hàng có cùng tiền tố Q. coordinator_key.csv chứa ánh xạ về ID, lựa chọn MBR và xác suất lấy mẫu. Chỉ giao ballot cho hai người bản ngữ độc lập. Tệp có văn bản tự do của mô hình và dữ liệu gốc, đọc cột văn bản dưới dạng text khi nhập vào ứng dụng bảng tính.

Ghi cùng một required_fact cho mọi ứng viên của một câu. Giá trị verdict là correct, wrong, missing, unverifiable hoặc not_applicable. Chấm từng ứng viên trên cùng dữ kiện và đơn vị. Ghi nguồn khi xác nhận một dữ kiện bên ngoài câu hỏi. Sau đối soát, gom theo câu trước khi tính tỷ lệ. Nếu ít nhất một ứng viên đúng và MBR sai, đó là lỗi chọn. Nếu dữ kiện là cần thiết, có thể xác minh và không ứng viên nào chứa đáp án đúng, đó là lỗi sinh. Báo cáo riêng các trường hợp không xác minh được. Tỷ lệ toàn bộ dev tính theo macro bốn ngôn ngữ, mỗi câu có một phiếu sau đối soát.

Tái tạo pilot trong một thư mục mới bằng PowerShell tại repo:

```powershell
Set-Location D:/TaskQA
& .venv/Scripts/python.exe tools/prepare_candidate_audit.py --output runs/replay_2b/audit_repeat
```

Chỉ mở nhánh huấn luyện sửa tối thiểu nếu pilot cho thấy pool thường thiếu dữ kiện bắt buộc. Yêu cầu đó bảo vệ thiết kế out-of-fold trong [đề cương nghiên cứu](research_agenda_private_2b.md). Cache dev ở đây chỉ dùng đánh giá. Dữ liệu cho nhánh huấn luyện sẽ cần bản nháp tạo riêng từ các fold của train.
