Kích hoạt skill `blp27-task2b-sprint` và `autoresearch` để chạy chiến dịch Autonomous Research **10 giờ** (đóng băng huấn luyện nặng ở `T+08h00m`, kiểm toán Red-Team & đóng gói xong toàn bộ trước `T+09h45m`) cho duy nhất **BLP-2027 Subtask 2B (`2B All Languages (macro)` — 1 model đa ngôn ngữ duy nhất cho cả 4 ngôn ngữ `bn`, `en`, `as`, `hi`)**:

### 1. Bảng Điểm Thật Trên EvalAI Public Leaderboard (`Split: 2B All Languages (macro)`) & Mục Tiêu
- **Official Organizer Baseline**: **`0.5130`** (`51.30` — `BERTScore-P: 0.5635`, `BERTScore-R: 0.4802`, `ROUGE-1: 0.2302`, `METEOR: 0.1372`).
- **Current Rank 2 (`LinguaMind AI`)**: **`0.5355`** (`53.55` — `BERTScore-P: 0.5701`, `BERTScore-R: 0.5159`).
- **CURRENT TOP 1 (`Learners ((mix_v7))`)**: **`0.5634`** (`56.34` — `BERTScore-P: 0.5867`, `BERTScore-R: 0.5534`, `ROUGE-1: 0.2876`, `ROUGE-L: 0.2338`, `METEOR: 0.2039`, `BLEU: 0.0474`).
- **Mục tiêu chiến dịch**: Đánh bại mốc **`0.5634`** (`56.34`) có ý nghĩa thống kê trên **Stratified Paired Bootstrap 95% CI**, hướng thẳng tới **`0.5750+`** (`57.50+`) và tiếp tục tối ưu không giới hạn trần cho tới mốc đóng băng `T+08h00m` (hoàn tất đóng gói nộp bài trước `T+09h45m`).

### 2. Chẩn Đoán Chiến Lược Cốt Lõi (Bắt Buộc Khai Thác)
- **Đòn bẩy công thức `2B All Languages (macro)`**: Điểm xếp hạng là trung bình cộng đều 4 ngôn ngữ `(F1_bn + F1_en + F1_as + F1_hi) / 4` (mỗi ngôn ngữ chiếm đúng **25%**). Dù Assamese (`as`) chỉ có `1,131` mẫu train / `157` mẫu dev (~3% tập dữ liệu), tăng `+4.0` điểm trên `as` sẽ kéo thẳng `+1.00` điểm (`+0.0100`) trên bảng tổng sắp!
- **Điểm nghẽn Recall (`BERTScore-R << BERTScore-P`)**: Toàn bộ leaderboard đang hụt `BERTScore-R` nặng so với `BERTScore-P` (`0.4802` ở Baseline, `0.5159` ở Rank 2). Top 1 `Learners ((mix_v7))` bứt phá nhờ kéo `BERTScore-R` vọt lên **`0.5534`** mà vẫn giữ `BERTScore-P` cao (`0.5867`) thông qua **data mixture (`mix_v7`)** + **độ phủ tri thức văn hóa địa phương** (trả lời trúng và đủ ý cốt lõi, không viết lan man làm tụt `P`).

### 3. Trạng Thái Xuất Phát & Quy Tắc Vận Hành Khép Kín
- **Hạ tầng đã sẵn sàng 100%**: 14 tài khoản Kaggle (`default`, `acc2`..`acc14`) đều đủ quyền **`rtx` (`RTX PRO 6000 96GB`)** và **`l4x4` (`4×L4 96GB`)**, đã upload sẵn `blp27-task2-data` và stage sẵn bộ chấm offline `stage-blp27-scorers` (có `csebuetnlp` normalizer chuẩn cho `bn` + 3 encoder Layer-9) cùng LLM nền.
- **An toàn môi trường**: Luôn `Set-Location d:\TaskQA` ở đầu mỗi lệnh (và thêm `-NoProfile` nếu gọi `powershell.exe` lồng nhau) để `$PROFILE` không bao giờ nhảy sang `D:\vicoqa`.
- **Khởi động ngay**: Ghi mốc `START_EPOCH` vào `runs/sprint_clock.json`, kiểm tra ngay `runs --leaderboard` & trạng thái các run có sẵn trong `D:\TaskQA` để kế thừa trực tiếp, đẩy ngay Wave GPU trên 14 tài khoản song song với Subagents mổ xẻ lỗi `Worst-30` (`ΔP` vs `ΔR` theo từng ngôn ngữ/vùng/18 chủ đề) + săn SOTA thực chiến cho đến khi vượt xa mốc **`0.5634`**!
