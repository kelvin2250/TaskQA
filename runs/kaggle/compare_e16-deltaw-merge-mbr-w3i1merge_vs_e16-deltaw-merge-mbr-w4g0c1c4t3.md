# Compare A=E16_deltaw_merge_mbr/w3i1merge vs B=E16_deltaw_merge_mbr/w4g0c1c4t3 (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 57.92 (`0.5792`) → 57.93 (`0.5793`) | **Δ = +0.01 (`+0.0001`)**
Macro BS-P / BS-R:   P 60.86→60.88 (+0.02) | R 56.15→56.16 (+0.01)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[-0.00, +0.03]** (`[-0.0000, +0.0003]`) | p=0.0580 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 57.88→57.92 (+0.05, ΔP +0.1/ΔR +0.0) | bn: F1 56.39→56.39 (-0.00, ΔP -0.0/ΔR -0.0) | en: F1 61.16→61.16 (+0.00, ΔP +0.0/ΔR +0.0) | hi: F1 56.27→56.27 (-0.00, ΔP +0.0/ΔR -0.0)
Theo Vùng: as_in 57.88→57.92 (+0.05) | bn_bd 57.05→57.05 (-0.00) | bn_in 55.70→55.70 (+0.00) | en_bd 61.52→61.52 (+0.00) | en_qa 60.96→60.96 (+0.00) | hi_in 56.27→56.27 (-0.00)
Theo Category (Δ giảm dần): education +0.03 | travel +0.00 | immigration +0.00 | general +0.00 | food_drinks +0.00 | business +0.00 | religion +0.00 | weather +0.00 | literature +0.00 | language +0.00 | plants -0.00 | names -0.00 | sports -0.00 | tradition -0.00 | geography -0.00 | animals -0.00 | events -0.00 | cloths -0.00
Config khác nhau: MERGE_SWEEP_SPECS: [{'name': 'c4_clean', 'adapters': ['c4_s1337_neft'], 'method': 'linear', 'weights': [1.0], 'norm_preserve': False}, {'name': 'linear_32_68', 'adapters': ['c1_s42_base', 'c4_s1337_neft'], 'method': 'linear', 'weights': [0.32, 0.68], 'norm_preserve': True}, {'name': 'slerp_28_72', 'adapters': ['c1_s42_base', 'c4_s1337_neft'], 'method': 'slerp', 'weights': [0.28, 0.72], 'norm_preserve': True}, {'name': 'norm_knots_35_65', 'adapters': ['c1_s42_base', 'c4_s1337_neft'], 'method': 'knots_ties', 'weights': [0.35, 0.65], 'density': 0.65, 'norm_preserve': True}]→[{'name': 'c4_clean', 'adapters': ['c4_s1337_neft'], 'method': 'linear', 'weights': [1.0], 'norm_preserve': False}, {'name': 'knots_c4_t3_60_40', 'adapters': ['c4_s1337_neft', 'taskqa-e13-unimax-clean-v1-w3t3janus'], 'method': 'knots_ties', 'weights': [0.6, 0.4], 'density': 0.7, 'norm_preserve': True}, {'name': 'knots_c1_c4_t3_15_50_35', 'adapters': ['c1_s42_base', 'c4_s1337_neft', 'taskqa-e13-unimax-clean-v1-w3t3janus'], 'method': 'knots_ties', 'weights': [0.15, 0.5, 0.35], 'density': 0.7, 'norm_preserve': True}, {'name': 'knots_c1_c4_t3_20_45_35_d80', 'adapters': ['c1_s42_base', 'c4_s1337_neft', 'taskqa-e13-unimax-clean-v1-w3t3janus'], 'method': 'knots_ties', 'weights': [0.2, 0.45, 0.35], 'density': 0.8, 'norm_preserve': True}], SAMPLE_N: 12→6, SAMPLE_N_BY_LANG: {'as': 24, 'hi': 14, 'bn': 10, 'en': 8}→{'as': 12, 'hi': 4, 'bn': 4, 'en': 4}, SOUP_NORM_PRESERVE: None→False

So từng câu (|ΔBS-F1| ≥ 15): B tăng 0 câu, B giảm 0 câu / 5146 câu chung

B tốt hơn (top 6):

B tệ hơn (top 6):
