# Compare A=E4_lora_as_up vs B=E4_lora_as_up/qwen14b (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 56.00 (`0.5600`) → 56.00 (`0.5600`) | **Δ = +0.00 (`+0.0000`)**
Macro BS-P / BS-R:   P 58.86→58.86 (+0.00) | R 54.43→54.43 (+0.00)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[+0.00, +0.00]** (`[+0.0000, +0.0000]`) | p=1.0000 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 55.88→55.88 (+0.00, ΔP +0.0/ΔR +0.0) | bn: F1 54.70→54.70 (+0.00, ΔP +0.0/ΔR +0.0) | en: F1 61.10→61.10 (+0.00, ΔP +0.0/ΔR +0.0) | hi: F1 52.31→52.31 (+0.00, ΔP +0.0/ΔR +0.0)
Theo Vùng: as_in 55.88→55.88 (+0.00) | bn_bd 55.39→55.39 (+0.00) | bn_in 53.99→53.99 (+0.00) | en_bd 61.67→61.67 (+0.00) | en_qa 60.78→60.78 (+0.00) | hi_in 52.31→52.31 (+0.00)
Theo Category (Δ giảm dần): weather +0.00 | travel +0.00 | tradition +0.00 | sports +0.00 | religion +0.00 | plants +0.00 | names +0.00 | literature +0.00 | language +0.00 | immigration +0.00 | geography +0.00 | general +0.00 | food_drinks +0.00 | events +0.00 | education +0.00 | cloths +0.00 | business +0.00 | animals +0.00
Config khác nhau: không có

So từng câu (|ΔBS-F1| ≥ 15): B tăng 0 câu, B giảm 0 câu / 5146 câu chung

B tốt hơn (top 6):

B tệ hơn (top 6):
