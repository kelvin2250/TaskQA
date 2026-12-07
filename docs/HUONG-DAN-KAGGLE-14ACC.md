# Hướng dẫn Cài đặt & Vận hành 14 Tài khoản Kaggle (`RTX PRO 6000` & `L4 x4`)

Hệ thống này cho phép bạn điều phối song song **14 tài khoản Kaggle** (`default`, `acc2` .. `acc14` — tổng cộng tới **420 giờ GPU/tuần**) ngay từ máy Windows cá nhân (`D:\TaskQA`) mà **không cần cài PyTorch/GPU nặng ở máy local** và **không tốn băng thông upload model hàng chục GB**.

---

## 1. Cách cài Kaggle CLI & Cấu hình 14 Tài khoản

### 1.1. Cài đặt Kaggle CLI `>= 2.0` (Yêu cầu Python `>= 3.11`)
Chỉ `kaggle >= 2.0` kèm `kagglesdk` mới hỗ trợ cờ `--accelerator` để gọi đúng `NvidiaRtxPro6000` (`6000pro`) và `NvidiaL4` (`l4x4`):

```powershell
& "C:\Users\phatt\AppData\Local\Programs\Python\Python313\python.exe" -m pip install --user -U "kaggle>=2.0" kagglesdk pandas numpy
```
*(Trên máy của bạn hiện đã có sẵn `Python 3.13` và `kaggle.exe`, tool sẽ tự động nhận diện không cần cấu hình PATH).*

### 1.2. Khai báo 14 tài khoản trong `.env`
File `.env` tại gốc `D:\TaskQA\.env` (đã được chặn trong `.gitignore`) chứa danh sách 14 tài khoản theo quy ước:
```ini
KAGGLE_USERNAME=ten_acc_chinh
KAGGLE_API_TOKEN=KGAT_...

KAGGLE_USERNAME_ACC2=ten_acc_2
KAGGLE_API_TOKEN_ACC2=KGAT_...
# ... tương tự tới ACC14
```

### 1.3. Điều kiện BẮT BUỘC để Kaggle cấp GPU `6000pro` hoặc `L4x4`
Đây là các lưu ý sống còn (nếu thiếu 1 điều kiện, Kaggle sẽ không báo lỗi mà **âm thầm hạ xuống GPU T4**):

| Profile (`--profile`) | Phần cứng nhận được | Competition bắt buộc phải Join & Accept Rules | Chuỗi Accelerator chuẩn | Internet trong Kernel |
|---|---|---|---|---|
| **`rtx`** (`6000pro`) | **1 × NVIDIA RTX PRO 6000 Blackwell (~96 GB VRAM)** | `generalist-gaming-agent` | `NvidiaRtxPro6000` | **Bắt buộc TẮT (`false`)** |
| **`l4x4`** *(Mặc định)* | **4 × NVIDIA L4 (4 × 24 GB = 96 GB tổng VRAM)** | `gemma-4-developer-agent` | `NvidiaL4` *(Ghi `NvidiaL4X4` là SAI, sẽ bị hạ xuống T4!)* | **Bắt buộc TẮT (`false`)** |
| **`t4`** *(Dự phòng)* | **2 × NVIDIA Tesla T4 (2 × 16 GB VRAM)** | Không cần | `NvidiaTeslaT4` | Bật (`true`) |

Kiểm tra ngay cả 14 tài khoản xem tài khoản nào đã đủ quyền `L4x4` và `6000pro`, còn bao nhiêu giờ GPU:
```powershell
$PY = "C:\Users\phatt\AppData\Local\Programs\Python\Python313\python.exe"
& $PY tools\setup_accounts.py --check-only
```

---

## 2. Thiết lập Dữ liệu & Model Offline Một lần cho cả 14 Tài khoản

Vì cả `rtx` (`6000pro`) và `l4x4` đều **tắt Internet**, hệ thống dùng kỹ thuật **Cloud Staging**: đẩy một script CPU nhỏ (có bật Internet, không tốn quota GPU!) lên từng tài khoản để tải trực tiếp model từ HuggingFace bằng mạng 10 Gbps của Google Cloud:

```powershell
$PY = "C:\Users\phatt\AppData\Local\Programs\Python\Python313\python.exe"

# Bước 1: Upload dataset blp27-task2-data (~30MB) + Stage bộ chấm điểm chính thức (BanglaBERT, IndicBERTv2, BERT)
#         + Stage sẵn Qwen2.5-7B-Instruct đồng loạt trên cả 14 tài khoản:
& $PY tools\setup_accounts.py --stage-scorers --llms qwen25-7b-instruct --wait-stages

# Khi muốn thử thêm các model khác (không tốn mạng máy cá nhân):
& $PY tools\stage_llm_kaggle.py --preset gemma-2-9b-it --all
& $PY tools\stage_llm_kaggle.py --preset aya-expanse-8b --all
& $PY tools\stage_llm_kaggle.py --preset qwen25-3b-instruct --all
```

---

## 3. Cách Chạy Thí nghiệm Đơn lẻ & Theo Lô (Research Loop)

### 3.1. Luôn chạy Smoke Test (~3 phút) trước khi chạy Full
```powershell
# Chạy thử trên L4x4:
& $PY tools\kaggle_run.py push --experiment E3_lora_bm25_2s --name smoke `
  --profile l4x4 --kernel-source stage-qwen25-7b-instruct --set RUN_MODE=smoke

# Hoặc chạy thử trên RTX PRO 6000 (96 GB VRAM):
& $PY tools\kaggle_run.py push --experiment E3_lora_bm25_2s --name smoke-rtx `
  --account default --profile rtx --kernel-source stage-qwen25-7b-instruct --set RUN_MODE=smoke
```
*(Xem dòng đầu của log trả về: nếu thấy `GPU: NVIDIA L4 | CUDA devices: 4` hoặc `GPU: NVIDIA RTX PRO 6000 ... | VRAM/GPU: 95.0 GB` là cấu hình chuẩn 100%).*

### 3.2. Đẩy từng Ý tưởng / Phương pháp mới bằng `--experiment` và `--set`
Tất cả các cấu hình nằm gọn trong `taskqa_llm.ipynb` (sinh từ `tools/make_llm_notebook.py`):
```powershell
# Đẩy nhiều thí nghiệm song song trên các tài khoản khác nhau (--no-wait để thoát ngay sau khi push):
& $PY tools\kaggle_run.py push --experiment E1_lora_minimal --account default --profile rtx --kernel-source stage-qwen25-7b-instruct --why "Baseline SFT tối giản" --no-wait
& $PY tools\kaggle_run.py push --experiment E2_lora_geo     --account acc3    --profile rtx --kernel-source stage-qwen25-7b-instruct --why "Thêm Persona vùng miền" --no-wait
& $PY tools\kaggle_run.py push --experiment E3_lora_bm25_2s --account acc4    --profile rtx --kernel-source stage-qwen25-7b-instruct --why "Thêm 2-shot Regional BM25" --no-wait
& $PY tools\kaggle_run.py push --experiment E4_lora_as_up   --account acc5    --profile rtx --kernel-source stage-qwen25-7b-instruct --why "Upsample Assamese x4" --no-wait
```

### 3.3. Chạy Tự động Toàn bộ Hàng đợi trên 14 Tài khoản (`scheduler.py`)
Khai báo danh sách các đợt thí nghiệm (`Wave W0, W1, W2...`) trong `kaggle/queue.json`, sau đó chạy:
```powershell
& $PY tools\scheduler.py --status      # Xem trạng thái hàng đợi
& $PY tools\scheduler.py               # Tự động rải job lên 14 tài khoản, tự retry, tự tải kết quả vào results.csv
```
*(Muốn tạm dừng không push thêm job mới nhưng vẫn chờ các job đang chạy tải xong kết quả: tạo file trống `runs\kaggle\scheduler.halt`).*

### 3.4. Gộp 4 Ngôn ngữ Subtask 2A vào MỘT Kernel `L4x4` (`pack_run.py`)
Trên `l4x4` có 4 card L4 (24 GB/card), bạn có thể huấn luyện cả 4 model đơn ngữ (`bn`, `en`, `as`, `hi`) cùng lúc trong **1 kernel duy nhất**:
```powershell
& $PY tools\pack_run.py push P2A-bn P2A-en P2A-as P2A-hi --account acc2 --profile l4x4
```

---

## 4. Theo dõi, Mổ xẻ Lỗi (`Investigate`) & So sánh Phương pháp

```powershell
# 1. Xem trạng thái trực tiếp hoặc Bảng xếp hạng Dev BERTScore-F1:
& $PY tools\kaggle_run.py runs
& $PY tools\kaggle_run.py runs --leaderboard

# 2. Chờ tất cả run đang chạy (tự stream live.log, cảnh báo OOM/NaN, xong cái nào tự tải cái đó):
& $PY tools\kaggle_run.py wait

# 3. Mổ xẻ chi tiết 1 mô hình trên Dev (theo ngôn ngữ, 6 vùng địa lý, 18 category từ thấp->cao, độ dài, 10 câu sai nặng nhất):
& $PY tools\kaggle_run.py report E4_lora_as_up

# 4. So sánh đối đầu 2 phương pháp (Δ BS-F1 trên từng ngôn ngữ, từng vùng, từng category và các câu lật điểm):
& $PY tools\kaggle_run.py compare E1_lora_minimal E4_lora_as_up

# 5. Khi đã chốt Finalist trên Dev -> mở niêm phong điểm Dev-Test & lấy file task.zip nộp EvalAI:
& $PY tools\unseal_dev_test.py E4_lora_as_up --reason "Chốt finalist Wave 1 trên Dev"
```
