# Digest E14_cultura_mbr_fbeta/w5m2min314bmbr — 20261206T194342_E14_cultura_mbr_fbeta_36a7c0c9
Giả thuyết: Wave 5 14B Contender #2 Stage B (~4.4h on acc7): Ministral-3-14B-Instruct-2512-BF16 + Soft EOS Horizon + Cardinal Layer-9 F_beta^1.65 CULTURA-MBR + 3-view Assamese MV-MBR
Overrides: {"MODEL_NAME": "mistralai/Ministral-3-14B-Instruct-2512-BF16", "MODEL_HINT": "ministral3-14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "taskqa-e13-unimax-clean-v1-w5x2min314b", "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 25, "bn_bd": 22, "bn_in": 0}, "EOS_SOFT_PENALTY": 1.07, "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N_BY_LANG": {"as": 16, "hi": 5, "bn": 4, "en": 3}, "MBR_UTILITY_MODE": "raw", "MBR_MULTIVIEW_LANGS": ["as"], "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "MBR_SHORT_FACTOID_BETA": 0.95, "MBR_POWER": 1.65, "MBR_GREEDY_WEIGHT": 1.15} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 59.81** (`0.5981`) | BS-P 61.81 (`0.6181`) | BS-R 58.86 (`0.5886`) | R-1 34.20 (`0.3420`) | R-L 28.55 (`0.2855`) | METEOR 26.28 (`0.2628`) | BLEU 14.00 (`0.1400`) | Script 99.99% | Words pred/gold: 27.3/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.81 | 61.81 | 58.86

Theo Ngôn ngữ: as (n=157): F1 62.32 [P 63.7/R 61.6, scr 100.0%] | bn (n=1883): F1 56.99 [P 58.1/R 57.3, scr 100.0%] | en (n=1820): F1 61.40 [P 63.3/R 60.3, scr 99.9%] | hi (n=1286): F1 58.54 [P 62.1/R 56.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 62.32 (w=27/28) | bn_bd: 57.39 (w=25/32) | bn_in: 56.58 (w=20/21) | en_bd: 61.66 (w=33/41) | en_qa: 61.25 (w=33/39) | hi_in: 58.54 (w=27/35)
Theo Category (thấp -> cao): religion: 57.1 | immigration: 57.1 | education: 57.9 | animals: 57.9 | sports: 58.0 | plants: 58.1 | tradition: 58.3 | cloths: 58.5 | language: 58.5 | names: 58.7 | travel: 59.0 | food_drinks: 59.5 | business: 59.9 | general: 60.1 | literature: 60.7 | geography: 60.8 | weather: 61.0 | events: 61.5
Theo độ dài Gold (từ): 1-10: 57.16 (n=629) | 11-25: 60.51 (n=1244) | 26-45: 59.31 (n=2053) | 46+: 58.31 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 19.7 (P 15/R 29)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में, महिलाएं विभिन्न प्रकार की पारंपरिक पोशाकें पहनती हैं जिनमें… | Gold: साड़ी
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 22.5 (P 18/R 30)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: ট্রান্সপোর্ট ম্যানেজমেন্ট সিস্টেম (টিএমএস) হল এমন একটি ব্যবস্থা যা গণ… | Gold: ৭৭
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_76db765e5c6ad95ad54172831ebef584 | hi_in | sports | F1 26.0 (P 25/R 27)] Q: कबड्डी में बोनस किंग कौन है? | Pred: कबड्डी में बोनस किंग का अर्थ होता है एक टीम में सबसे ज्यादा रन बनाने … | Gold: बोनस किंग असलम इनामदार
- [hi_in_9d5b0b4d3eca1306da410c596429e9c9 | hi_in | tradition | F1 26.4 (P 20/R 39)] Q: निम्नलिखित में से कौन एक लोकप्रिय नवरात्रि लोक नृत्य है? | Pred: नवरात्रि नृत्य, जिसे गजरा नृत्य के नाम से भी जाना जाता है, एक लोकप्रि… | Gold: गरबा
- [hi_in_f2cce85cb69cee7ba0d50ec7a317b0c2 | hi_in | religion | F1 26.8 (P 20/R 40)] Q: असम का मुख्य त्योहार कौन सा है? | Pred: असम में मनाए जाने वाले प्रमुख त्योहार हैं बिहू, बैशागू, अली-ऐ-लिगांग,… | Gold: बिहु
- [bn_in_cfac7d049676421f6c47d14d46a01bbc | bn_in | names | F1 27.0 (P 17/R 64)] Q: বিশ্ব কবির নাম কি? | Pred: রবীন্দ্রনাথ ঠাকুর (৭ মে ১৮৬১ - ৭ আগস্ট ১৯৪১, ২৫ বৈশাখ ১২৬৮ - ২২ শ্রাব… | Gold: রবীন্দ্রনাথ
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 27.7 (P 24/R 33)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: भारत में सबसे ज्यादा शाकाहारी राजस्थान में हैं. | Gold: गुजरात
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 27.8 (P 25/R 31)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा गैंडे पाए जाते हैं. | Gold: गाय
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 28.0 (P 20/R 44)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: নেপাল এবং চীন যৌথভাবে ঘোষণা করেছে যে পৃথিবীর সর্বোচ্চ পর্বতশৃঙ্গ এভার… | Gold: এভারেস্ট
