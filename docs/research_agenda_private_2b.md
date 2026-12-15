# BLP-2027 2B — Chiến lược private test và thiết kế paper

Ngày 10/12/2026. Đề xuất ưu tiên kiểm chứng **khi nào bằng chứng truy xuất giúp một mô hình chọn đúng chi tiết văn hóa đã xuất hiện trong các ứng viên**. Kiểm tra trên cache trước khi đầu tư thêm vào huấn luyện. Đây là kế hoạch nghiên cứu, các hiệu ứng dự kiến chưa phải kết quả thực nghiệm.

## Bằng chứng hiện có

Snapshot 06:53 UTC ngày 10/12 ghi phatthachdau / Run 01 hạng nhất development với 0,579097, SOLID hạng hai với 0,570762 và Learners hạng ba với 0,563397. Khoảng cách hai đội đầu là 0,008335. Kết quả công khai là điểm trên development phase. Private test gồm 500 câu mới cho mỗi ngôn ngữ. [Leaderboard JSON](https://multilingual-qa.github.io/data/leaderboard.json) · [Thể lệ và dữ liệu](https://multilingual-qa.github.io/)

| Run (profile RTX) | Dev macro F1, thang 100 | Dev_test đã công bố trong audit | Ý nghĩa |
|---|---:|---:|---|
| W4-X3-gemma4-31b-neftune | 59,34 | | Đối chứng greedy cho Gemma |
| W4-X8-gemma4-31b-cultura-mbr | 60,24 | 57,69 | Gói giải mã tăng 0,90 so với W4-X3, CI 95% [0,61; 1,19]. Recall tăng 2,02, precision giảm 0,52 |
| W6-M1a-kru12b-mbr-v2 | 60,01 | | Đối chứng Krutrim MBR trước các thay đổi retrieval và cấu hình |
| W6C-M7-s1337-norgpo-dev | 60,38 | | Đối chứng gần M7a, chênh lệch +0,17 của M7a có CI [−0,14; +0,48] |
| W6C-M7a-kru12b-trackA-genmbr | 60,55 | Không chạy split này | So với M1a tăng 0,54 [0,22; 0,90]. So với Gemma W4-X8 tăng 0,31 [−0,33; +0,91] |
| W6C-M7-s1337-full-ship | 60,49 | 57,91 | Bản đóng gói riêng. SHA-256 zip trùng best_sub14b_checkpoint. So với Gemma trên dev, +0,25 [−0,40; +0,87] |

Để tái kiểm, tra đúng job trong [results.csv](../runs/kaggle/results.csv), dùng cột dir để mở manifest.json, best_dev_scores.csv và best_dev_by_lang.csv. Các khoảng tin cậy là paired bootstrap phân tầng theo ngôn ngữ của lệnh compare trên toàn dev. Các ô trống không được sử dụng ở đây. Điểm dev_test dẫn từ [audit log](../runs/kaggle/unseal_audit.jsonl) chỉ dùng báo cáo. Zip Gemma trong best_checkpoint có SHA-256 bắt đầu 80A2B371, zip Krutrim 60,49 bắt đầu 2F6704B3. Điểm chính xác của run đóng gói khớp leaderboard sau làm tròn. Còn thiếu ID/biên nhận nối submission công khai với zip.

**Những hướng đã trả lời được một phần.** Hai exemplar BM25 theo ngôn ngữ và vùng là baseline mạnh từ sớm (W1-E2 51,61, W1-E3 55,32). W3-T4 thêm dữ liệu Assamese tổng hợp đạt 57,86 so với W3-P0 57,92. W3-S1 SimPO đạt 56,87. Iso-C trên Qwen đạt 58,71 (W4-G1), nhưng bản Krutrim Track B anchored đạt 60,35. Kết quả phụ thuộc checkpoint và công thức. Chưa có lý do ưu tiên một vòng sweep merge/RL mới. Đặc biệt, file genmbr_ablation.json của M7a ghi tổng hợp tự do từ các bản nháp làm giảm 0,123 điểm [−0,211; −0,042]. Run 60,55 giữ đáp án MBR v2. Điểm 60,55 cũng gộp nhiều thay đổi so với M1a. Gán trọn +0,54 cho một retriever sẽ vượt quá bằng chứng.

## Audit mới trên 5.146 câu dev của M7a

Nối dev_mbr_cands.jsonl với best_dev_scores.csv bằng id. Lấy candidates đến n_orig_cands, dùng chosen_mbr_v2 làm đáp án đã chọn. So khớp chuỗi sau Unicode NFKC, casefold và gộp khoảng trắng. Với số, lấy từng dãy chữ số thập phân Unicode và quy về 0–9. Toàn bộ đáp án được chọn có mặt trong tập ứng viên gốc.

| Ngôn ngữ | Số câu | Có ứng viên khớp toàn bộ reference | MBR đã chọn bản khớp | Reference chứa số | Câu có ≥1 số reference bị bỏ sót nhưng có trong ứng viên khác |
|---|---:|---:|---:|---:|---:|
| as | 157 | 22 | 16 | 49 | 20 |
| bn | 1.883 | 125 | 78 | 734 | 219 |
| en | 1.820 | 175 | 145 | 735 | 214 |
| hi | 1.286 | 45 | 27 | 407 | 117 |
| Tổng | 5.146 | 367 | 266 | 1.925 | 570 |

Trong **101** cơ hội khớp nguyên văn bị bỏ lỡ, **78** reference cũng xuất hiện nguyên văn trong câu trả lời train cùng ngôn ngữ. Điều này phù hợp với khả năng truy hồi lại đáp án quen thuộc, nhưng không xác định được nó đến từ exemplar, trọng số hay một đáp án ngắn phổ biến. Có **84** câu hỏi dev khớp câu hỏi train cùng ngôn ngữ theo chuẩn hóa trên. Hai kiểm tra trùng câu hỏi và trùng đáp án đo hai hiện tượng khác nhau. Bắt buộc báo cáo riêng câu có/không có đáp án quen khi diễn giải cơ chế. Các câu diễn đạt tương đương hoặc trùng nghĩa vẫn có thể nằm bên ngoài nhóm trùng chuỗi.

Con số 570 là tín hiệu để lấy mẫu kiểm tra. Số có thể là thứ tự trong danh sách, năm ngoài trọng tâm, hoặc đi với sai đơn vị. Trong 1.547 câu thiếu ít nhất một số của reference, có 977 câu mà toàn bộ pool đều thiếu mọi số đang xét bị bỏ sót. Một selector chỉ đổi lựa chọn trong pool không thể tự bổ sung chúng. Gold chỉ được dùng trong phép chẩn đoán. Không dùng gold làm đặc trưng lúc dự đoán.

## Ba thí nghiệm theo thứ tự quyết định

### 1. Chọn đáp án theo chi tiết có bằng chứng khi các ứng viên bất đồng

Giữ nguyên checkpoint, toàn bộ pool và MBR hiện tại. Với các câu có ứng viên bất đồng về năm, số lượng hay tên riêng, lấy đoạn văn độc lập từ corpus train/public đã cố định. So khớp **thực thể, thuộc tính, giá trị và đơn vị**. Chỉ ưu tiên ứng viên khi đoạn văn hỗ trợ đúng quan hệ được hỏi. Nếu không phân biệt được các ứng viên thì giữ lựa chọn MBR. Bắt đầu bằng năm và số lượng vì có thể xây baseline kiểm tra được bằng quy tắc. Giữ nguyên cách sinh câu trả lời của một mô hình 2B.

Đối chứng cùng pool gồm MBR gốc, bỏ phiếu theo giá trị, chọn theo tần suất giá trị trong đoạn văn, và kiểm tra đầy đủ quan hệ. Đảo đoạn bằng văn bản cùng chủ đề nhưng khác thực thể để làm placebo. Đo macro F1 trên toàn dev, tỷ lệ sửa đúng/đổi sai trên mọi câu bị đổi, và độ chính xác factual do người bản ngữ đánh giá mù. Báo cáo chi phí retrieval. Ưu tiên số câu có bằng chứng phân biệt thật trên 1.925 câu chứa số trước khi mở rộng sang tên riêng. **Dừng** nếu placebo hiệu quả tương đương, số câu bị sửa sai ≥ số sửa đúng, hoặc cận dưới CI trên macro dev ≤ 0. Nếu phần tăng chỉ nằm ở đáp án từng có trong train, giới hạn claim ở tái sử dụng tri thức quen thuộc.

### 2. Truy xuất theo địa danh mà câu hỏi thực sự nhắm tới

Metadata vùng cho biết xuất xứ câu hỏi. Một người ở Kolkata vẫn có thể hỏi về Bangladesh. Ví dụ dev bn_in_d8682b7e79f29c7ebee7ad8f4db3d349 hỏi tên phim nói tiếng Bangla đầu tiên **ở Bangladesh**. Gắn cứng vùng người hỏi vào bộ lọc dễ lấy nhầm đối tượng. Thử ba chính sách trên cùng chỉ mục: vùng nguồn, địa danh tường minh trong câu hỏi, và chọn vùng nguồn làm mặc định khi câu hỏi không nói rõ. Dùng danh mục địa danh/biệt danh từ train hoặc nguồn công khai có phiên bản. Cho phép truy xuất chéo ngôn ngữ khi cùng địa danh, giữ đầu ra bằng ngôn ngữ gốc.

Đo passage đúng đối tượng trong top-k trước khi sinh. So với baseline retrieval hiện tại ở cùng k, số token, checkpoint và số ứng viên. Thêm placebo đổi địa danh sang một địa danh cùng ngôn ngữ, cùng loại thực thể. Tách các câu có xung đột vùng, trùng vùng và không xác định được địa danh. **Dừng** nếu passage đúng đối tượng không tăng trên nhóm xung đột hoặc lợi ích biến mất khi bỏ câu gần trùng train. Chỉ đưa sang pipeline thi nếu vượt Gate 2 toàn dev. Nếu cải thiện có thật nhưng hiếm, giữ làm kết quả phân tích cho paper.

### 3. Dạy mô hình bổ sung đúng một dữ kiện còn thiếu

Chỉ mở nhánh này nếu audit thủ công cho thấy lỗi thiếu chi tiết quan trọng mà pool không cung cấp. Với train, chia theo cụm thực thể/chủ đề. Tạo bản nháp out-of-fold bằng checkpoint chưa được huấn luyện trên fold mục tiêu và loại cùng cụm khỏi exemplar bank. Từ câu trả lời train, tạo cặp sửa tối thiểu cho một ngày, tên, đơn vị hoặc điều kiện địa phương có bằng chứng. Thêm trường hợp bản nháp đúng thì giữ nguyên. LoRA SFT đồng thời cả bốn ngôn ngữ. Khi suy luận, chính checkpoint đó sinh và sửa tối đa một lần khi có bằng chứng.

So với SFT đáp án đầy đủ cùng số token, cùng tỷ lệ ngôn ngữ, cùng checkpoint khởi tạo và cùng ngân sách suy luận. So thêm với synthesis không ràng buộc đã hồi quy ở M7a. Đo chi tiết đúng được thêm, chi tiết sai mới, tỷ lệ sửa hỏng câu ban đầu đúng, latency và F1. **Dừng** nếu tăng recall chỉ nhờ câu dài hơn trên đối chứng cùng độ dài, nếu lỗi factual mới không giảm so với sửa tự do, hoặc macro CI không qua Gate 2. Đây là nhánh tốn compute nhất.

## Thiết kế để quyết định private test

1. Chốt trước một đối chứng Krutrim có thể tái tạo và xuất zip, một metric chính (macro F1) và một contrast xác nhận. M7a phục vụ replay vì có cache. Kiểm tra lại chính sách thắng trên pipeline bản ship 60,49 với seed độc lập. Không chọn theo các điểm dev_test đã mở.
2. Chỉ học ngưỡng, từ điển, negative và chính sách từ train. Giữ các cụm cùng thực thể/câu gần trùng trong cùng fold khi hiệu chỉnh. Báo cáo riêng độ phổ biến, câu hỏi mới, đáp án mới, vùng, độ dài và bốn ngôn ngữ. Dev đã dùng qua nhiều wave nên một lần chia lại dev không tạo ra bộ kiểm định độc lập.
3. Dùng compare theo chuẩn repo trên 5.146 ID, phân tầng theo bốn ngôn ngữ. Bổ sung bootstrap theo cụm thực thể để kiểm tra độ nhạy với câu tương quan. Nếu chạy nhiều biến thể, tách contrast xác nhận đã đăng ký trước hoặc hiệu chỉnh Holm. Một điểm F1 tăng trong bất cứ ngôn ngữ nào có cùng trọng số +0,25 macro. 157 câu Assamese tạo độ bất định lớn cho ước lượng dev.
4. Trước full GPU chạy smoke bằng runner có sẵn. Khi xác nhận thắng trên đúng control, kiểm tra đủ ID, model duy nhất, ngôn ngữ/chữ viết, câu rỗng, manifest, scorer và hash. Đóng gói theo Gate 4. Freeze ứng viên trên dev trước khi báo cáo dev_test. Kết luận xếp hạng private chỉ khi BTC công bố.

## Paper bốn trang

**Câu hỏi trung tâm:** Khi nhiều bản nháp đồng ý về chủ đề nhưng mâu thuẫn ở một dữ kiện địa phương, bằng chứng truy xuất có giúp một mô hình chọn được câu trả lời đúng hơn không? Kết quả âm cũng phân biệt được ba cơ chế: đáp án đúng không có trong pool, có nhưng bằng chứng không phân giải được, hoặc bằng chứng đủ nhưng selector chọn sai.

- **Bảng 1** giữ một checkpoint, cùng tập ứng viên và ngân sách. Báo cáo greedy, MBR, bỏ phiếu, MBR + kiểm tra bằng chứng, placebo, F1/P/R từng ngôn ngữ, paired CI và chi phí. Ghi riêng tác động của retrieval mới lên pool trong một ablation độc lập.
- **Hình 1** biểu diễn mọi câu bị đổi theo chiều đúng→sai, sai→đúng, không đổi chất lượng, hoặc chưa xác minh được. Tách đáp án quen/mới và đúng/sai địa danh. Để xác định lỗi sinh so với lỗi chọn trên mọi kiểu câu trả lời, chấm oracle best-of-K bằng scorer chính thức trên dev, kèm tỷ lệ người đánh giá thấy ít nhất một ứng viên đúng trên mẫu. Exact match chỉ là chẩn đoán hẹp.
- **Đánh giá người dùng bản ngữ** lấy mẫu ngẫu nhiên phân tầng 50 câu/ngôn ngữ làm pilot, cộng mẫu bất đồng để phân tích lỗi, ghi xác suất lấy mẫu và báo cáo riêng. Hai người đọc độc lập, ẩn tên hệ thống, tráo thứ tự, cho phép hòa và “thiếu bằng chứng”. Chấm đúng thực thể/giá trị/đơn vị, đầy đủ, tự nhiên. Báo cáo agreement, xử lý bất đồng, CI và ước tính thêm cỡ mẫu từ pilot trước khi claim cải thiện chất lượng.
- **Sửa phạm vi claim của bản thảo hiện có.** Việc đổi cùng lúc họ model, pretraining và tokenizer không đủ thiết lập “scaling laws”. Gọi đó là quan sát theo backbone. Tách phương pháp thật sự bật trong Gemma và Krutrim. Ghi rõ utility nội bộ có F-beta thích nghi trong khi metric xếp hạng là F1. Đặt tên đúng pha và ngày của bảng xếp hạng. [Bản thảo hiện tại](../paper/main.tex)

## Nền tảng nghiên cứu và giới hạn chuyển giao

- [Abstract-only] Hasan và cộng sự xây NativQA quanh câu hỏi tự nhiên và đặc thù địa phương. Điều này định hướng kiểm tra cả tính đúng tại địa phương lẫn cách diễn đạt tự nhiên. [NativQA, ACL Findings 2025](https://aclanthology.org/2025.findings-acl.770/)
- Tanwar và cộng sự đo khả năng truy cập cùng kiến thức văn hóa qua nhiều ngôn ngữ bằng câu hỏi trắc nghiệm song song. Chuyển sang QA sinh tự do ở Assam hoặc Dhaka là giả thuyết mới cần kiểm chứng bằng đối chứng địa danh. [XNationQA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.756/)
- Mallen và cộng sự thấy retrieval có giá trị khác nhau theo độ phổ biến của thực thể. Baseline adaptive retrieval và phép tách thực thể quen/mới là hai đối chứng cần thiết. [When Not to Trust Language Models, ACL 2023](https://aclanthology.org/2023.acl-long.546/)
- Neeman và cộng sự dùng dữ liệu phản thực để tách tri thức trong trọng số khỏi thông tin trong đoạn văn trên Natural Questions. Đổi đoạn cùng chủ đề khác địa phương là cách kiểm tra xem selector đang dùng bằng chứng nào. [DisentQA, ACL 2023](https://aclanthology.org/2023.acl-long.559/)
- [Abstract-only] Jinnai và cộng sự khảo sát đa dạng hóa MBR, gồm biến thể k-medoids. Đây là prior art cho đa dạng hóa pool và là đối chứng nếu thêm clustering. [Generating Diverse and High-Quality Texts by MBR Decoding, ACL Findings 2024](https://aclanthology.org/2024.findings-acl.503/)
- Kovacs và cộng sự cho thấy trong dịch máy, metric dùng làm utility có thể phóng đại lợi ích so với đánh giá con người. Ở TaskQA, kết luận về tính đúng văn hóa cần đánh giá độc lập với BERTScore. [Mitigating Metric Bias in Minimum Bayes Risk Decoding, WMT 2024](https://aclanthology.org/2024.wmt-1.109/)
