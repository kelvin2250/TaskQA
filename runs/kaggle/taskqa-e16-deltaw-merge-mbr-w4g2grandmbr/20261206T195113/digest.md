# Digest E16_deltaw_merge_mbr/w4g2grandmbr — 20261206T024034_E16_deltaw_merge_mbr_649fa942
Giả thuyết: Wave 4 Qwen3-14B Finalist (~8.9h exact runtime inside acc6 11.7h quota): Exact W4-G1 Winner Iso-C([0.46 C4, 0.27 T3, 0.27 T4], 58.71 greedy, p=0.0005) + Soft EOS Horizon + Cardinal F_beta^1.65 CULTURA-MBR + 3-view Assamese MV-MBR
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "MERGE_ADAPTERS": ["c4_s1337_neft", "w3t3_janus", "w3t4_asbridge"], "MERGE_METHOD": "iso_c", "MERGE_WEIGHTS": [0.46, 0.27, 0.27], "NORM_PRESERVE": false, "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 25, "bn_bd": 22, "bn_in": 0}, "EOS_SOFT_PENALTY": 1.07, "DECODE_MODE": "mbr_bertscore", "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N_BY_LANG": {"as": 16, "hi": 4, "bn": 3, "en": 2}, "MBR_UTILITY_MODE": "raw", "MBR_MULTIVIEW_LANGS": ["as"], "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "MBR_SHORT_FACTOID_BETA": 0.95, "MBR_POWER": 1.65, "MBR_GREEDY_WEIGHT": 1.15} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 59.13** (`0.5913`) | BS-P 60.75 (`0.6075`) | BS-R 58.45 (`0.5845`) | R-1 33.06 (`0.3306`) | R-L 27.51 (`0.2751`) | METEOR 25.26 (`0.2526`) | BLEU 13.26 (`0.1326`) | Script 99.99% | Words pred/gold: 28.9/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.13 | 60.75 | 58.45

Theo Ngôn ngữ: as (n=157): F1 59.76 [P 61.4/R 58.9, scr 100.0%] | bn (n=1883): F1 56.97 [P 57.5/R 57.8, scr 100.0%] | en (n=1820): F1 61.56 [P 63.2/R 60.7, scr 99.9%] | hi (n=1286): F1 58.23 [P 61.0/R 56.5, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.76 (w=26/28) | bn_bd: 57.45 (w=26/32) | bn_in: 56.47 (w=22/21) | en_bd: 61.89 (w=35/41) | en_qa: 61.38 (w=35/39) | hi_in: 58.23 (w=28/35)
Theo Category (thấp -> cao): immigration: 56.0 | sports: 57.2 | language: 57.3 | education: 57.3 | cloths: 57.7 | animals: 57.9 | travel: 58.1 | plants: 58.2 | religion: 58.3 | tradition: 58.8 | names: 58.9 | business: 59.6 | food_drinks: 59.8 | general: 60.2 | literature: 60.5 | events: 60.9 | weather: 60.9 | geography: 61.8
Theo độ dài Gold (từ): 1-10: 55.95 (n=629) | 11-25: 60.39 (n=1244) | 26-45: 59.31 (n=2053) | 46+: 58.60 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 18.9 (P 13/R 32)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: महिलाओं के लिए, पारंपरिक कपड़े सलवार कमीज, शर्ट, साड़ी, चोली/खादी, लु… | Gold: साड़ी
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 19.9 (P 16/R 27)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: वर्तमान में भारत में 15 प्रमुख शैक्षणिक बोर्ड चल रहे हैं। इनमें सबसे … | Gold: सीबीएसई
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 22.0 (P 19/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक पाए जाने वाले जीवों का नाम है टिड्डी। | Gold: गाय
- [hi_in_9d5b0b4d3eca1306da410c596429e9c9 | hi_in | tradition | F1 24.8 (P 22/R 29)] Q: निम्नलिखित में से कौन एक लोकप्रिय नवरात्रि लोक नृत्य है? | Pred: भारत के विभिन्न राज्यों में नौ दिनों तक चलने वाली नवरात्रि पर्व में ल… | Gold: गरबा
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_204af4fa85f25fb58dc908d2993e949d | hi_in | tradition | F1 25.6 (P 19/R 38)] Q: नवरात्रि में कौन सा नृत्य किया जाता है? | Pred: नवरात्रि के दौरान गजनाट्य, भगवती नृत्य, रासलीला, चाप्पेली, झूलन लीला,… | Gold: गरबा
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 26.5 (P 24/R 30)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का अंग्रेजी में नाम 'योगर्ट' है। | Gold: Yogurt
- [hi_in_fe546d4fa190ec02eff087f861e944d4 | hi_in | food_drinks | F1 27.2 (P 19/R 46)] Q: इंडिया की नेशनल ड्रिंक कौन सी है? | Pred: चाय को भारत की राष्ट्रीय पेय के रूप में मान्यता दी गई है। | Gold: चाय
- [hi_in_6311241873685add194b590f2ff5f742 | hi_in | names | F1 27.8 (P 24/R 33)] Q: चांद पर जाने वाली सबसे पहली महिला का नाम क्या था? | Pred: मिलिए क्रिस्टीना कोच से , जो चांद पर जाने वाली पहली महिला होंगी। | Gold: कल्पना चावला
- [bn_in_9ac3929c6f1805a348b46c3a721769ab | bn_in | food_drinks | F1 28.9 (P 25/R 35)] Q: ভারতের জাতীয় জিনিস কয়টি? | Pred: ভারতের জাতীয় খাবার হল দাল ভাত, যা প্রায় সব ভারতীয়ের মৌলিক খাবার। এ… | Gold: 17টি
