# Digest E14_cultura_mbr_fbeta/w3m1c4mbrdev — 20261205T120931_E14_cultura_mbr_fbeta_645a0757
Giả thuyết: S3b Fast Dev-Only CULTURA-MBR (K=17 on as, K=7 on hi/bn/en, ~2.2h) on W3-I1 winner c4_clean (57.92) + exports dev_mbr_cands.jsonl before W4-G1
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "c4_s1337_neft", "EVAL_DEV_TEST": false, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 6}} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 59.12** (`0.5912`) | BS-P 61.86 (`0.6186`) | BS-R 57.49 (`0.5749`) | R-1 32.72 (`0.3272`) | R-L 27.50 (`0.2750`) | METEOR 24.20 (`0.2420`) | BLEU 11.97 (`0.1197`) | Script 99.97% | Words pred/gold: 25.5/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.12 | 61.86 | 57.49

Theo Ngôn ngữ: as (n=157): F1 60.20 [P 63.2/R 58.2, scr 100.0%] | bn (n=1883): F1 57.08 [P 58.9/R 56.6, scr 100.0%] | en (n=1820): F1 61.80 [P 63.7/R 60.6, scr 99.9%] | hi (n=1286): F1 57.40 [P 61.5/R 54.6, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.20 (w=22/28) | bn_bd: 57.85 (w=21/32) | bn_in: 56.29 (w=19/21) | en_bd: 62.10 (w=33/41) | en_qa: 61.64 (w=33/39) | hi_in: 57.40 (w=24/35)
Theo Category (thấp -> cao): immigration: 56.5 | cloths: 56.5 | education: 57.0 | language: 57.0 | religion: 57.5 | plants: 57.7 | sports: 58.0 | animals: 58.1 | tradition: 58.3 | travel: 58.5 | names: 59.1 | business: 59.3 | food_drinks: 59.7 | weather: 60.1 | general: 60.7 | literature: 60.9 | events: 61.0 | geography: 61.0
Theo độ dài Gold (từ): 1-10: 57.76 (n=629) | 11-25: 60.60 (n=1244) | 26-45: 58.99 (n=2053) | 46+: 57.72 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 18.5 (P 14/R 26)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: सलवार एवं कुर्ती : जिस तरह पुरुष कुर्ता और पायजामा पहनते हैं उसी तरह … | Gold: साड़ी
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 21.0 (P 30/R 16)] Q: दलित राष्ट्रपति कौन है? | Pred: द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 22.8 (P 21/R 25)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक जीवों की प्रजातियाँ वन्य जीवों की हैं। | Gold: गाय
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 23.2 (P 16/R 39)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: भारतीय शैक्षिक प्रणाली में सबसे प्रसिद्ध केन्द्रीय माध्यमिक और उच्चतर… | Gold: सीबीएसई
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_204af4fa85f25fb58dc908d2993e949d | hi_in | tradition | F1 28.0 (P 22/R 39)] Q: नवरात्रि में कौन सा नृत्य किया जाता है? | Pred: नवरात्रि के दौरान भगवान शिव का एक लोकप्रिय नृत्य जो उनकी आस्था को बढ़… | Gold: गरबा
- [hi_in_0d6da509cec6d048758fad3ce3e6579a | hi_in | names | F1 28.4 (P 54/R 19)] Q: शाहरुख खान का सबसे बड़ा बच्चा कौन है? | Pred: आर्यन खान | Gold: शाहरुख खान के छोटे बेटे अबराम खान 8 साल के हो गए हैं। अबराम का जन्म 2…
