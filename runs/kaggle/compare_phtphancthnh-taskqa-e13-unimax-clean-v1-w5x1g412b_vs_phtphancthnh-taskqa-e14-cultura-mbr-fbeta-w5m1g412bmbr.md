# Compare A=phtphancthnh/taskqa-e13-unimax-clean-v1-w5x1g412b vs B=phtphancthnh/taskqa-e14-cultura-mbr-fbeta-w5m1g412bmbr (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 58.43 (`0.5843`) → 59.21 (`0.5921`) | **Δ = +0.79 (`+0.0079`)**
Macro BS-P / BS-R:   P 61.62→61.16 (-0.46) | R 56.52→58.34 (+1.82)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[+0.53, +1.06]** (`[+0.0053, +0.0106]`) | p=0.0000 → **PASS Gate 2 (95% CI > 0)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 57.99→59.17 (+1.18, ΔP -0.2/ΔR +2.5) | bn: F1 57.35→57.28 (-0.06, ΔP -1.1/ΔR +0.8) | en: F1 60.53→61.45 (+0.92, ΔP +0.3/ΔR +1.4) | hi: F1 57.84→58.95 (+1.11, ΔP -0.9/ΔR +2.6)
Theo Vùng: as_in 57.99→59.17 (+1.18) | bn_bd 58.18→57.80 (-0.38) | bn_in 56.49→56.75 (+0.26) | en_bd 61.15→61.48 (+0.33) | en_qa 60.18→61.43 (+1.25) | hi_in 57.84→58.95 (+1.11)
Theo Category (Δ giảm dần): cloths +1.51 | plants +1.23 | names +1.20 | food_drinks +1.15 | business +0.80 | literature +0.78 | sports +0.72 | animals +0.58 | geography +0.57 | tradition +0.51 | general +0.46 | language +0.42 | weather +0.29 | travel +0.20 | education +0.17 | immigration +0.11 | religion +0.02 | events -0.06
Config khác nhau: ADAPTER_SHA256: None→'256ba640619924b819ccb08ec624c02dfaf45400e8025599e167468c7410e8c6', CLEAN_TRAIN: True→False, DECODE_MODE: 'greedy'→'mbr_bertscore', EOS_MIN_WORDS_BY_REGION: {}→{'as_in': 24, 'hi_in': 25, 'bn_bd': 22, 'bn_in': 0}, EXEMPLAR_DROPOUT: 0.35→0.0, EXPERIMENT: 'E13_unimax_clean_v1'→'E14_cultura_mbr_fbeta', LEARNING_RATE: 0.00014→0.0002, LOAD_ADAPTER: ''→'taskqa-e13-unimax-clean-v1-w5x1g412b', MBR_BETA_BY_LANG: {}→{'bn': 1.12, 'en': 1.15, 'as': 1.24, 'hi': 1.26}, MBR_BETA_BY_REGION: {}→{'as_in': 1.24, 'hi_in': 1.26, 'bn_bd': 1.16, 'bn_in': 1.04, 'en_bd': 1.15, 'en_qa': 1.15}, MBR_GREEDY_WEIGHT: 1.0→1.15, MBR_MULTIVIEW_LANGS: []→['as'], MBR_POWER: 1.0→1.65, METHOD: 'neftune'→'base', NUM_EPOCHS: 1→2, SAMPLE_MODE: 'single'→'three_tier_minp', SAMPLE_N: 8→6, SAMPLE_N_BY_LANG: {}→{'as': 16, 'hi': 5, 'bn': 4, 'en': 3}, SEED: 1337→42, TOKENS_PER_BATCH: 32768→16384, TRAIN: True→False, UNIMAX_MIX: True→False

So từng câu (|ΔBS-F1| ≥ 15): B tăng 135 câu, B giảm 94 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
