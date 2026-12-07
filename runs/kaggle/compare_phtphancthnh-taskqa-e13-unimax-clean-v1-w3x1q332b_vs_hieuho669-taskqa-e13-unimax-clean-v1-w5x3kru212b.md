# Compare A=phtphancthnh/taskqa-e13-unimax-clean-v1-w3x1q332b vs B=hieuho669/taskqa-e13-unimax-clean-v1-w5x3kru212b (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 58.35 (`0.5835`) → 58.96 (`0.5896`) | **Δ = +0.61 (`+0.0061`)**
Macro BS-P / BS-R:   P 61.54→61.87 (+0.33) | R 56.42→57.32 (+0.90)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[+0.07, +1.12]** (`[+0.0007, +0.0112]`) | p=0.0120 → **PASS Gate 2 (95% CI > 0)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 58.47→60.23 (+1.76, ΔP +1.0/ΔR +2.4) | bn: F1 57.02→57.06 (+0.04, ΔP +0.1/ΔR +0.2) | en: F1 61.43→61.03 (-0.40, ΔP -1.1/ΔR +0.1) | hi: F1 56.47→57.50 (+1.03, ΔP +1.3/ΔR +0.9)
Theo Vùng: as_in 58.47→60.23 (+1.76) | bn_bd 58.03→57.79 (-0.24) | bn_in 55.99→56.32 (+0.33) | en_bd 61.37→61.52 (+0.16) | en_qa 61.47→60.75 (-0.71) | hi_in 56.47→57.50 (+1.03)
Theo Category (Δ giảm dần): education +1.02 | language +0.93 | immigration +0.66 | names +0.56 | animals +0.41 | tradition +0.35 | religion +0.34 | sports +0.27 | literature +0.17 | business +0.15 | general +0.09 | plants +0.06 | food_drinks -0.01 | cloths -0.01 | events -0.17 | travel -0.18 | weather -0.39 | geography -0.75
Config khác nhau: EOS_MIN_NEW_TOKENS_BY_REGION: None→{}, EOS_MIN_WORDS_BY_REGION: None→{}, EOS_PENALTY: None→1.0, EOS_SOFT_PENALTY: None→1.07, EXEMPLAR_HYBRID_RRF: None→False, EXEMPLAR_SWAP: None→False, GEN_MAX_BATCH: 48→96, GEN_TOKENS_PER_BATCH: 49152→114688, LEARNING_RATE: 0.00014→0.00016, MBR_CENTROID_BONUS: None→0.0, MBR_LEX_WEIGHT: None→0.12, MBR_MULTIVIEW_AS: None→False, MBR_MULTIVIEW_K_VIEWS: None→[], MBR_MULTIVIEW_LANGS: None→[], MBR_MULTIVIEW_LOW_BM25: None→0.0, MBR_UTILITY_MODE: None→'raw', MERGE_BASIN_GROUPS: None→[], MERGE_SVD_TOPK: None→0, METHOD: 'base'→'neftune', MICRO_TOKENS: 6144→12288, MODEL_HINT: '32b'→'krutrim2-12b', SAMPLE_TOKENS_PER_BATCH: 24576→81920, SEED: 42→1337, SOUP_NORM_PRESERVE: None→False, STRICT_BANGLA_BANS: None→True

So từng câu (|ΔBS-F1| ≥ 15): B tăng 280 câu, B giảm 254 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
