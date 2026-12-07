# Compare A=nguynduylm/taskqa-e13-unimax-clean-v1-w4x4q3527b vs B=hieuho669/taskqa-e13-unimax-clean-v1-w5x3kru212b (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 58.75 (`0.5875`) → 58.96 (`0.5896`) | **Δ = +0.20 (`+0.0020`)**
Macro BS-P / BS-R:   P 61.51→61.87 (+0.36) | R 57.23→57.32 (+0.10)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[-0.29, +0.70]** (`[-0.0029, +0.0070]`) | p=0.2110 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 59.31→60.23 (+0.91, ΔP +1.3/ΔR +0.6) | bn: F1 57.20→57.06 (-0.13, ΔP +0.1/ΔR -0.3) | en: F1 61.39→61.03 (-0.36, ΔP -0.6/ΔR -0.2) | hi: F1 57.10→57.50 (+0.40, ΔP +0.7/ΔR +0.3)
Theo Vùng: as_in 59.31→60.23 (+0.91) | bn_bd 57.98→57.79 (-0.19) | bn_in 56.40→56.32 (-0.08) | en_bd 61.49→61.52 (+0.04) | en_qa 61.34→60.75 (-0.59) | hi_in 57.10→57.50 (+0.40)
Theo Category (Δ giảm dần): language +0.74 | sports +0.45 | cloths +0.37 | events +0.32 | education +0.29 | animals +0.20 | names +0.19 | plants +0.18 | business +0.02 | immigration -0.06 | travel -0.11 | weather -0.17 | general -0.17 | tradition -0.22 | food_drinks -0.25 | literature -0.54 | religion -0.70 | geography -0.77
Config khác nhau: GEN_MAX_BATCH: 32→96, GEN_TOKENS_PER_BATCH: 32768→114688, LEARNING_RATE: 0.00014→0.00016, LORA_TARGETS: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']→['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], MICRO_TOKENS: 6144→12288, MODEL_HINT: 'qwen3.5-27b'→'krutrim2-12b', SAMPLE_TOKENS_PER_BATCH: 16384→81920, SLICE_WEIGHTS: {'as_in': 3.5, 'hi_in': 1.2, 'bn_in': 0.95, 'bn_bd': 0.85, 'en_bd': 1.0, 'en_qa': 0.85}→{}

So từng câu (|ΔBS-F1| ≥ 15): B tăng 227 câu, B giảm 227 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
