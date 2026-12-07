# Digest E16_deltaw_merge_mbr/w3m0mbr — 20261205T092427_E16_deltaw_merge_mbr_8f0816a5
Giả thuyết: S3 Leverage-Weighted (region, med_len)-Calibrated CULTURA-MBR on NormKnOTS([0.35, 0.65], C1+C4) Qwen3-14B (acc5, <12h safe) + exports dev_mbr_cands.jsonl
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "MERGE_ADAPTERS": ["c1_s42_base", "c4_s1337_neft"], "MERGE_METHOD": "knots_ties", "MERGE_WEIGHTS": [0.35, 0.65], "MERGE_DENSITY": 0.65, "NORM_PRESERVE": true, "DECODE_MODE": "mbr_bertscore", "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N_BY_LANG": {"as": 12, "hi": 4, "bn": 4, "en": 4}, "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "MBR_SHORT_FACTOID_BETA": 0.95, "MBR_POWER": 1.5, "MBR_GREEDY_WEIGHT": 1.25} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 58.59** (`0.5859`) | BS-P 61.53 (`0.6153`) | BS-R 56.82 (`0.5682`) | R-1 31.96 (`0.3196`) | R-L 27.04 (`0.2704`) | METEOR 23.38 (`0.2338`) | BLEU 11.41 (`0.1141`) | Script 99.99% | Words pred/gold: 23.9/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 58.59 | 61.53 | 56.82

Theo Ngôn ngữ: as (n=157): F1 59.67 [P 62.3/R 58.0, scr 100.0%] | bn (n=1883): F1 56.72 [P 58.7/R 56.2, scr 100.0%] | en (n=1820): F1 61.51 [P 64.0/R 59.9, scr 99.9%] | hi (n=1286): F1 56.44 [P 61.2/R 53.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.67 (w=22/28) | bn_bd: 57.29 (w=20/32) | bn_in: 56.14 (w=19/21) | en_bd: 62.00 (w=32/41) | en_qa: 61.24 (w=30/39) | hi_in: 56.44 (w=21/35)
Theo Category (thấp -> cao): immigration: 55.0 | cloths: 56.7 | education: 56.8 | animals: 56.9 | language: 56.9 | plants: 57.2 | sports: 57.5 | travel: 57.6 | religion: 57.7 | business: 58.4 | tradition: 58.4 | names: 58.5 | events: 59.5 | food_drinks: 59.7 | weather: 59.9 | general: 60.2 | geography: 60.4 | literature: 60.5
Theo độ dài Gold (từ): 1-10: 57.14 (n=629) | 11-25: 60.04 (n=1244) | 26-45: 58.60 (n=2053) | 46+: 57.20 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 22.4 (P 17/R 32)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: सलवार कमीज, शर्ट, सूट, पायजामा, लेहंगा चोली, साड़ी, छाजा और पश्मीना ऊ… | Gold: साड़ी
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 25.2 (P 30/R 22)] Q: दलित राष्ट्रपति कौन है? | Pred: राष्ट्रपति द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [bn_in_e756fe3108afd9c6a98da14b3c4a4569 | bn_in | immigration | F1 25.2 (P 20/R 35)] Q: ভিসার মেয়াদ বাড়াতে কতদিন লাগে? | Pred: আপনি যদি ভিসা বৃদ্ধির জন্য আবেদন করতে চান, তাহলে আমাদের অনলাইন সামগ্র… | Gold: 8 সপ্তাহ
- [hi_in_76db765e5c6ad95ad54172831ebef584 | hi_in | sports | F1 26.3 (P 25/R 27)] Q: कबड्डी में बोनस किंग कौन है? | Pred: कबड्डी में बोनस किंग उस खिलाड़ी को कहा जाता है, जो अपने टीम के साथ एक… | Gold: बोनस किंग असलम इनामदार
- [hi_in_9d5b0b4d3eca1306da410c596429e9c9 | hi_in | tradition | F1 26.3 (P 20/R 38)] Q: निम्नलिखित में से कौन एक लोकप्रिय नवरात्रि लोक नृत्य है? | Pred: नवरात्रि के दौरान, लोग भक्ति और उत्साह के साथ विभिन्न प्रकार के लोक न… | Gold: गरबा
- [en_qa_98181d6c8737dcf5af4315b869bb2647 | en_qa | general | F1 26.4 (P 23/R 31)] Q: Who has the most petrol stations in the world? | Pred: The United States has the most gas stations of any country in the wor… | Gold: , China
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 27.0 (P 24/R 30)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक कृमि पाए जाते हैं। | Gold: गाय
