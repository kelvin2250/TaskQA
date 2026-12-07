# Compare A=huuhien95/taskqa-e13-unimax-clean-v1-w5x2min314b vs B=huuhien95/taskqa-e14-cultura-mbr-fbeta-w5m2min314bmbr (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 58.68 (`0.5868`) → 59.81 (`0.5981`) | **Δ = +1.13 (`+0.0113`)**
Macro BS-P / BS-R:   P 61.33→61.81 (+0.48) | R 57.25→58.86 (+1.61)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[+0.77, +1.52]** (`[+0.0077, +0.0152]`) | p=0.0000 → **PASS Gate 2 (95% CI > 0)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 59.74→62.32 (+2.58, ΔP +2.0/ΔR +3.0) | bn: F1 56.64→56.99 (+0.35, ΔP -0.3/ΔR +0.9) | en: F1 60.96→61.40 (+0.44, ΔP -0.1/ΔR +0.9) | hi: F1 57.39→58.54 (+1.15, ΔP +0.4/ΔR +1.7)
Theo Vùng: as_in 59.74→62.32 (+2.58) | bn_bd 57.33→57.39 (+0.07) | bn_in 55.93→56.58 (+0.64) | en_bd 61.38→61.66 (+0.28) | en_qa 60.72→61.25 (+0.53) | hi_in 57.39→58.54 (+1.15)
Theo Category (Δ giảm dần): sports +1.39 | events +1.22 | weather +1.14 | language +1.11 | animals +0.98 | cloths +0.94 | literature +0.76 | food_drinks +0.75 | business +0.69 | religion +0.65 | immigration +0.56 | travel +0.53 | general +0.47 | plants +0.36 | geography +0.30 | education +0.28 | tradition +0.18 | names +0.13
Config khác nhau: ADAPTER_SHA256: None→'9ee2a57992579044ef33ece5af151ac48ddaf7c86f888765b7f128b676dff6cf', CLEAN_TRAIN: True→False, DECODE_MODE: 'greedy'→'mbr_bertscore', EOS_MIN_WORDS_BY_REGION: {}→{'as_in': 24, 'hi_in': 25, 'bn_bd': 22, 'bn_in': 0}, EXEMPLAR_DROPOUT: 0.35→0.0, EXPERIMENT: 'E13_unimax_clean_v1'→'E14_cultura_mbr_fbeta', LEARNING_RATE: 0.00016→0.0002, LOAD_ADAPTER: ''→'taskqa-e13-unimax-clean-v1-w5x2min314b', MBR_BETA_BY_LANG: {}→{'bn': 1.12, 'en': 1.15, 'as': 1.24, 'hi': 1.26}, MBR_BETA_BY_REGION: {}→{'as_in': 1.24, 'hi_in': 1.26, 'bn_bd': 1.16, 'bn_in': 1.04, 'en_bd': 1.15, 'en_qa': 1.15}, MBR_GREEDY_WEIGHT: 1.0→1.15, MBR_MULTIVIEW_LANGS: []→['as'], MBR_POWER: 1.0→1.65, METHOD: 'neftune'→'base', NUM_EPOCHS: 1→2, SAMPLE_MODE: 'single'→'three_tier_minp', SAMPLE_N: 8→6, SAMPLE_N_BY_LANG: {}→{'as': 16, 'hi': 5, 'bn': 4, 'en': 3}, SEED: 1337→42, TOKENS_PER_BATCH: 32768→16384, TRAIN: True→False, UNIMAX_MIX: True→False

So từng câu (|ΔBS-F1| ≥ 15): B tăng 125 câu, B giảm 83 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
