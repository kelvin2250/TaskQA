# Compare A=nguynduylm/taskqa-e14-cultura-mbr-fbeta-w4x9sarvammmbr vs B=huuhien95/taskqa-e14-cultura-mbr-fbeta-w5m2min314bmbr (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 59.58 (`0.5958`) → 59.81 (`0.5981`) | **Δ = +0.23 (`+0.0023`)**
Macro BS-P / BS-R:   P 61.54→61.81 (+0.27) | R 58.70→58.86 (+0.16)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[-0.24, +0.69]** (`[-0.0024, +0.0069]`) | p=0.1640 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 60.91→62.32 (+1.41, ΔP +1.4/ΔR +1.2) | bn: F1 57.01→56.99 (-0.02, ΔP +0.1/ΔR -0.1) | en: F1 61.80→61.40 (-0.40, ΔP -0.4/ΔR -0.4) | hi: F1 58.60→58.54 (-0.06, ΔP -0.0/ΔR -0.1)
Theo Vùng: as_in 60.91→62.32 (+1.41) | bn_bd 57.56→57.39 (-0.16) | bn_in 56.46→56.58 (+0.12) | en_bd 61.65→61.66 (+0.01) | en_qa 61.89→61.25 (-0.64) | hi_in 58.60→58.54 (-0.06)
Theo Category (Δ giảm dần): travel +1.14 | animals +1.13 | cloths +0.64 | immigration +0.63 | geography +0.43 | weather +0.41 | education +0.27 | events +0.22 | plants +0.07 | religion -0.21 | language -0.35 | names -0.40 | tradition -0.42 | literature -0.50 | business -0.50 | general -0.71 | food_drinks -0.83 | sports -1.03
Config khác nhau: ADAPTER_SHA256: '528437b9aec5720e6ca70985df0c783df37476f2e71cba9af87aa3555eb96c47'→'9ee2a57992579044ef33ece5af151ac48ddaf7c86f888765b7f128b676dff6cf', GEN_MAX_BATCH: 64→96, GEN_TOKENS_PER_BATCH: 65536→114688, LOAD_ADAPTER: 'taskqa-e13-unimax-clean-v1-w4x6sarvamm24b'→'taskqa-e13-unimax-clean-v1-w5x2min314b', MICRO_TOKENS: 8192→12288, MODEL_HINT: 'sarvam-m'→'ministral3-14b', SAMPLE_TOKENS_PER_BATCH: 40960→81920

So từng câu (|ΔBS-F1| ≥ 15): B tăng 203 câu, B giảm 246 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
