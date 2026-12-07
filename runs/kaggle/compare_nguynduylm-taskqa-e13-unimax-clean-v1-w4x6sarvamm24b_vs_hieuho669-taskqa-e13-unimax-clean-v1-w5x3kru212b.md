# Compare A=nguynduylm/taskqa-e13-unimax-clean-v1-w4x6sarvamm24b vs B=hieuho669/taskqa-e13-unimax-clean-v1-w5x3kru212b (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 58.69 (`0.5869`) → 58.96 (`0.5896`) | **Δ = +0.27 (`+0.0027`)**
Macro BS-P / BS-R:   P 61.27→61.87 (+0.60) | R 57.33→57.32 (-0.01)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[-0.26, +0.79]** (`[-0.0026, +0.0079]`) | p=0.1650 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 59.41→60.23 (+0.82, ΔP +1.4/ΔR +0.2) | bn: F1 56.70→57.06 (+0.36, ΔP +0.8/ΔR +0.0) | en: F1 61.29→61.03 (-0.26, ΔP -0.4/ΔR -0.2) | hi: F1 57.34→57.50 (+0.16, ΔP +0.6/ΔR -0.1)
Theo Vùng: as_in 59.41→60.23 (+0.82) | bn_bd 57.21→57.79 (+0.58) | bn_in 56.18→56.32 (+0.14) | en_bd 61.10→61.52 (+0.42) | en_qa 61.40→60.75 (-0.65) | hi_in 57.34→57.50 (+0.16)
Theo Category (Δ giảm dần): tradition +1.04 | immigration +0.95 | education +0.94 | religion +0.75 | plants +0.51 | events +0.46 | travel +0.43 | geography +0.38 | language +0.33 | animals +0.29 | cloths +0.18 | food_drinks -0.00 | literature -0.29 | names -0.32 | general -0.42 | sports -0.53 | weather -0.57 | business -1.25
Config khác nhau: GEN_MAX_BATCH: 64→96, GEN_TOKENS_PER_BATCH: 65536→114688, LEARNING_RATE: 0.00015→0.00016, MICRO_TOKENS: 8192→12288, MODEL_HINT: 'sarvam-m'→'krutrim2-12b', SAMPLE_TOKENS_PER_BATCH: 40960→81920

So từng câu (|ΔBS-F1| ≥ 15): B tăng 261 câu, B giảm 251 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
