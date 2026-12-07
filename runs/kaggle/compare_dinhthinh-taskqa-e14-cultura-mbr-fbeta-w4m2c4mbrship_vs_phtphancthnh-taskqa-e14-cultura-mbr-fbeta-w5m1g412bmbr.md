# Compare A=dinhthinh/taskqa-e14-cultura-mbr-fbeta-w4m2c4mbrship vs B=phtphancthnh/taskqa-e14-cultura-mbr-fbeta-w5m1g412bmbr (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 59.00 (`0.5900`) → 59.21 (`0.5921`) | **Δ = +0.22 (`+0.0022`)**
Macro BS-P / BS-R:   P 61.73→61.16 (-0.57) | R 57.37→58.34 (+0.98)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[-0.25, +0.70]** (`[-0.0025, +0.0070]`) | p=0.1835 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 60.33→59.17 (-1.16, ΔP -2.8/ΔR +0.3) | bn: F1 57.09→57.28 (+0.19, ΔP -0.8/ΔR +1.2) | en: F1 61.47→61.45 (-0.02, ΔP +0.6/ΔR -0.5) | hi: F1 57.11→58.95 (+1.84, ΔP +0.7/ΔR +2.8)
Theo Vùng: as_in 60.33→59.17 (-1.16) | bn_bd 57.72→57.80 (+0.08) | bn_in 56.44→56.75 (+0.31) | en_bd 61.69→61.48 (-0.21) | en_qa 61.34→61.43 (+0.09) | hi_in 57.11→58.95 (+1.84)
Theo Category (Δ giảm dần): sports +1.48 | cloths +1.39 | weather +1.13 | tradition +1.07 | language +1.00 | education +0.95 | travel +0.93 | geography +0.91 | plants +0.57 | literature +0.53 | food_drinks +0.53 | immigration +0.44 | events +0.40 | religion +0.33 | business +0.23 | animals +0.02 | general -0.30 | names -0.85
Config khác nhau: ADAPTER_SHA256: 'dc10be0d2a7274ed1fa105d29c8ae679bc76a74544e0935f468a178638c9bbf6'→'256ba640619924b819ccb08ec624c02dfaf45400e8025599e167468c7410e8c6', EOS_MIN_WORDS_BY_REGION: {}→{'as_in': 24, 'hi_in': 25, 'bn_bd': 22, 'bn_in': 0}, LOAD_ADAPTER: 'c4_s1337_neft'→'taskqa-e13-unimax-clean-v1-w5x1g412b', MODEL_HINT: '14b'→'gemma-4-12b-it', SAMPLE_N_BY_LANG: {'as': 16, 'hi': 4, 'bn': 4, 'en': 3}→{'as': 16, 'hi': 5, 'bn': 4, 'en': 3}

So từng câu (|ΔBS-F1| ≥ 15): B tăng 243 câu, B giảm 216 câu / 5146 câu chung

B tốt hơn (top 0):

B tệ hơn (top 0):
