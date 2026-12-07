# Compare A=hieuho669/taskqa-e16-deltaw-merge-mbr-w4g2grandmbr vs B=huuhien95/taskqa-e14-cultura-mbr-fbeta-w5m2min314bmbr (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 59.13 (`0.5913`) → 59.81 (`0.5981`) | **Δ = +0.68 (`+0.0068`)**
Macro BS-P / BS-R:   P 60.75→61.81 (+1.06) | R 58.45→58.86 (+0.41)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[+0.14, +1.21]** (`[+0.0014, +0.0121]`) | p=0.0040 → **PASS Gate 2 (95% CI > 0)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 59.76→62.32 (+2.56, ΔP +2.3/ΔR +2.8) | bn: F1 56.97→56.99 (+0.02, ΔP +0.6/ΔR -0.4) | en: F1 61.56→61.40 (-0.16, ΔP +0.1/ΔR -0.4) | hi: F1 58.23→58.54 (+0.31, ΔP +1.1/ΔR -0.3)
Theo Vùng: as_in 59.76→62.32 (+2.56) | bn_bd 57.45→57.39 (-0.06) | bn_in 56.47→56.58 (+0.11) | en_bd 61.89→61.66 (-0.22) | en_qa 61.38→61.25 (-0.13) | hi_in 58.23→58.54 (+0.31)
Theo Category (Δ giảm dần): language +1.20 | immigration +1.10 | sports +0.87 | travel +0.87 | cloths +0.79 | events +0.60 | education +0.57 | business +0.32 | literature +0.26 | weather +0.15 | animals +0.00 | general -0.07 | plants -0.08 | names -0.16 | food_drinks -0.25 | tradition -0.48 | geography -1.00 | religion -1.20
Config khác nhau: ADAPTER_SHA256: None→'9ee2a57992579044ef33ece5af151ac48ddaf7c86f888765b7f128b676dff6cf', EXPERIMENT: 'E16_deltaw_merge_mbr'→'E14_cultura_mbr_fbeta', LOAD_ADAPTER: ''→'taskqa-e13-unimax-clean-v1-w5x2min314b', MERGE_ADAPTERS: ['c4_s1337_neft', 'w3t3_janus', 'w3t4_asbridge']→[], MERGE_METHOD: 'iso_c'→'knots_ties', MERGE_WEIGHTS: [0.46, 0.27, 0.27]→[], MODEL_HINT: '14b'→'ministral3-14b', NORM_PRESERVE: False→True, SAMPLE_N_BY_LANG: {'as': 16, 'hi': 4, 'bn': 3, 'en': 2}→{'as': 16, 'hi': 5, 'bn': 4, 'en': 3}

So từng câu (|ΔBS-F1| ≥ 15): B tăng 216 câu, B giảm 206 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
