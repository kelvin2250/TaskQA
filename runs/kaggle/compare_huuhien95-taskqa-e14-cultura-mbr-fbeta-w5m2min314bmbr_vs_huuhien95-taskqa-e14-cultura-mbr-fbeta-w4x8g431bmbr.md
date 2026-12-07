# Compare A=huuhien95/taskqa-e14-cultura-mbr-fbeta-w5m2min314bmbr vs B=huuhien95/taskqa-e14-cultura-mbr-fbeta-w4x8g431bmbr (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 59.81 (`0.5981`) → 60.24 (`0.6024`) | **Δ = +0.43 (`+0.0043`)**
Macro BS-P / BS-R:   P 61.81→62.10 (+0.29) | R 58.86→59.44 (+0.58)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[-0.08, +0.93]** (`[-0.0008, +0.0093]`) | p=0.0460 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 62.32→61.28 (-1.04, ΔP -1.4/ΔR -0.7) | bn: F1 56.99→57.95 (+0.96, ΔP +0.9/ΔR +1.1) | en: F1 61.40→62.05 (+0.65, ΔP +1.4/ΔR +0.1) | hi: F1 58.54→59.68 (+1.14, ΔP +0.3/ΔR +1.9)
Theo Vùng: as_in 62.32→61.28 (-1.04) | bn_bd 57.39→58.42 (+1.03) | bn_in 56.58→57.47 (+0.89) | en_bd 61.66→61.93 (+0.27) | en_qa 61.25→62.12 (+0.86) | hi_in 58.54→59.68 (+1.14)
Theo Category (Δ giảm dần): religion +1.71 | weather +1.51 | tradition +1.43 | general +1.38 | names +1.20 | geography +1.05 | education +0.88 | plants +0.87 | literature +0.78 | sports +0.78 | events +0.52 | language +0.52 | food_drinks +0.51 | travel +0.43 | animals +0.37 | business +0.02 | immigration -0.09 | cloths -0.17
Config khác nhau: ADAPTER_SHA256: '9ee2a57992579044ef33ece5af151ac48ddaf7c86f888765b7f128b676dff6cf'→'b9e40d41faa67cadc1e9b8e1d91765fac3e17a7bd1b9e556a1d4caf86cb95ea7', GEN_MAX_BATCH: 96→48, GEN_TOKENS_PER_BATCH: 114688→49152, LOAD_ADAPTER: 'taskqa-e13-unimax-clean-v1-w5x2min314b'→'taskqa-e13-unimax-clean-v1-w4x3g431b', MICRO_TOKENS: 12288→6144, MODEL_HINT: 'ministral3-14b'→'gemma-4-31b-it', SAMPLE_TOKENS_PER_BATCH: 81920→24576

So từng câu (|ΔBS-F1| ≥ 15): B tăng 261 câu, B giảm 187 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
