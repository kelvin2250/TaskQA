# Digest E14_cultura_mbr_fbeta/w5m1g412bmbr — 20261206T191954_E14_cultura_mbr_fbeta_4b36260e
Giả thuyết: Wave 5 Midweight Contender #1 Stage B (~3.8h on default): Google Gemma-4-12B-IT + Soft EOS Horizon + Cardinal Layer-9 F_beta^1.65 CULTURA-MBR + 3-view Assamese MV-MBR
Overrides: {"MODEL_NAME": "google/gemma-4-12B-it", "MODEL_HINT": "gemma-4-12b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "taskqa-e13-unimax-clean-v1-w5x1g412b", "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 25, "bn_bd": 22, "bn_in": 0}, "EOS_SOFT_PENALTY": 1.07, "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N_BY_LANG": {"as": 16, "hi": 5, "bn": 4, "en": 3}, "MBR_UTILITY_MODE": "raw", "MBR_MULTIVIEW_LANGS": ["as"], "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "MBR_SHORT_FACTOID_BETA": 0.95, "MBR_POWER": 1.65, "MBR_GREEDY_WEIGHT": 1.15} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 59.21** (`0.5921`) | BS-P 61.16 (`0.6116`) | BS-R 58.34 (`0.5834`) | R-1 33.08 (`0.3308`) | R-L 27.29 (`0.2729`) | METEOR 25.02 (`0.2502`) | BLEU 13.07 (`0.1307`) | Script 99.97% | Words pred/gold: 26.6/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.21 | 61.16 | 58.34

Theo Ngôn ngữ: as (n=157): F1 59.17 [P 60.6/R 58.6, scr 100.0%] | bn (n=1883): F1 57.28 [P 58.2/R 57.7, scr 100.0%] | en (n=1820): F1 61.45 [P 64.0/R 59.8, scr 99.9%] | hi (n=1286): F1 58.95 [P 61.8/R 57.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.17 (w=27/28) | bn_bd: 57.80 (w=25/32) | bn_in: 56.75 (w=19/21) | en_bd: 61.48 (w=31/41) | en_qa: 61.43 (w=30/39) | hi_in: 58.95 (w=28/35)
Theo Category (thấp -> cao): immigration: 56.6 | religion: 57.6 | education: 57.9 | animals: 58.0 | names: 58.1 | plants: 58.3 | cloths: 58.3 | sports: 58.4 | language: 58.4 | travel: 58.9 | tradition: 59.4 | food_drinks: 59.9 | business: 60.1 | general: 60.2 | events: 60.7 | weather: 60.8 | literature: 61.4 | geography: 61.5
Theo độ dài Gold (từ): 1-10: 56.69 (n=629) | 11-25: 60.80 (n=1244) | 26-45: 59.49 (n=2053) | 46+: 58.50 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 18.1 (P 16/R 21)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक पाए जाने वाले सरीसृप सांप हैं। भारत में करीब 300 प… | Gold: गाय
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 21.0 (P 30/R 16)] Q: दलित राष्ट्रपति कौन है? | Pred: द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 22.9 (P 19/R 28)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: महिलाओं के लिए पारंपरिक कपड़े साड़ी, सलवार कमीज, लहंगा चोली और घाघरा … | Gold: साड़ी
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 23.8 (P 20/R 30)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: भारत की अर्थव्यवस्था में कृषि क्षेत्र का योगदान सबसे बड़ा है। भारत की… | Gold: चीनी उद्योग
- [hi_in_f2cce85cb69cee7ba0d50ec7a317b0c2 | hi_in | religion | F1 24.9 (P 18/R 43)] Q: असम का मुख्य त्योहार कौन सा है? | Pred: बिहू असम का सबसे महत्वपूर्ण त्योहार है। यह फसल के मौसम की शुरुआत का प… | Gold: बिहु
- [bn_in_9ac3929c6f1805a348b46c3a721769ab | bn_in | food_drinks | F1 25.1 (P 20/R 35)] Q: ভারতের জাতীয় জিনিস কয়টি? | Pred: ভারতের জাতীয় প্রতীকগুলি হল: জাতীয় পশু - বাঘ, জাতীয় পাখি - ময়ূর, জ… | Gold: 17টি
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [en_qa_98181d6c8737dcf5af4315b869bb2647 | en_qa | general | F1 26.2 (P 24/R 29)] Q: Who has the most petrol stations in the world? | Pred: Tesco is the largest petrol station operator in the world, with 10,54… | Gold: , China
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 26.3 (P 25/R 27)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को इंग्लिश में Curd कहते हैं। | Gold: Yogurt
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 26.7 (P 20/R 39)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज खिलाड़ी का … | Gold: डिंग लिरेन
