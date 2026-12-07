# Digest E14_cultura_mbr_fbeta/w4x9sarvammmbr — 20261206T063340_E14_cultura_mbr_fbeta_3ce61c88
Giả thuyết: Wave 4 Cross-Family MBR Generalization (~5.8h fast runtime on refreshed acc4 28.3h quota): Sovereign Indic Mistral Sarvam-M-24B (58.69 greedy) + Soft EOS Horizon + Cardinal F_beta^1.65 CULTURA-MBR + 3-view Assamese MV-MBR -> proves MBR across 3 model families (Qwen3, Gemma-4, Mistral/Sarvam-M)
Overrides: {"MODEL_NAME": "sarvamai/sarvam-m", "MODEL_HINT": "sarvam-m", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "taskqa-e13-unimax-clean-v1-w4x6sarvamm24b", "GEN_MAX_BATCH": 80, "GEN_TOKENS_PER_BATCH": 81920, "SAMPLE_TOKENS_PER_BATCH": 57344, "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 25, "bn_bd": 22, "bn_in": 0}, "EOS_SOFT_PENALTY": 1.07, "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N_BY_LANG": {"as": 16, "hi": 5, "bn": 4, "en": 3}, "MBR_UTILITY_MODE": "raw", "MBR_MULTIVIEW_LANGS": ["as"], "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "MBR_SHORT_FACTOID_BETA": 0.95, "MBR_POWER": 1.65, "MBR_GREEDY_WEIGHT": 1.15} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 59.58** (`0.5958`) | BS-P 61.54 (`0.6154`) | BS-R 58.70 (`0.5870`) | R-1 33.66 (`0.3366`) | R-L 28.39 (`0.2839`) | METEOR 25.92 (`0.2592`) | BLEU 14.11 (`0.1411`) | Script 99.99% | Words pred/gold: 27.4/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.58 | 61.54 | 58.70

Theo Ngôn ngữ: as (n=157): F1 60.91 [P 62.3/R 60.4, scr 100.0%] | bn (n=1883): F1 57.01 [P 58.0/R 57.4, scr 100.0%] | en (n=1820): F1 61.80 [P 63.7/R 60.7, scr 99.9%] | hi (n=1286): F1 58.60 [P 62.1/R 56.3, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.91 (w=27/28) | bn_bd: 57.56 (w=25/32) | bn_in: 56.46 (w=20/21) | en_bd: 61.65 (w=34/41) | en_qa: 61.89 (w=33/39) | hi_in: 58.60 (w=26/35)
Theo Category (thấp -> cao): immigration: 56.5 | animals: 56.8 | religion: 57.3 | education: 57.6 | cloths: 57.8 | travel: 57.8 | plants: 58.1 | tradition: 58.8 | language: 58.9 | sports: 59.1 | names: 59.1 | food_drinks: 60.3 | geography: 60.4 | business: 60.4 | weather: 60.6 | general: 60.8 | literature: 61.2 | events: 61.3
Theo độ dài Gold (từ): 1-10: 57.48 (n=629) | 11-25: 60.67 (n=1244) | 26-45: 59.34 (n=2053) | 46+: 58.44 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 21.0 (P 30/R 16)] Q: दलित राष्ट्रपति कौन है? | Pred: द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 21.6 (P 16/R 33)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: महिलाएं घाघरा और चोली, सलवार कमीज, साड़ी, लहंगा चोली और अन्य कई पारंप… | Gold: साड़ी
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 22.6 (P 20/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाया जाने वाला जीव सफेद बाघ है। | Gold: गाय
- [en_qa_98181d6c8737dcf5af4315b869bb2647 | en_qa | general | F1 25.5 (P 23/R 30)] Q: Who has the most petrol stations in the world? | Pred: As of 2023, the largest fueling station network in the world is opera… | Gold: , China
- [hi_in_45dd651b2ad4ab823d30161fbe32b2d4 | hi_in | names | F1 25.8 (P 25/R 27)] Q: बॉक्सिंग का किंग कौन है? | Pred: विश्व के नंबर एक मुक्केबाज वियतनाम के ले थान तोंग हैं। | Gold: Muhammad Ali
- [hi_in_71258a9bcaea3c0fe87bdebc268ebc59 | hi_in | cloths | F1 27.2 (P 34/R 23)] Q: भारत में पहला फैशन डिजाइनर कौन है? | Pred: मैरी कॉम | Gold: भारत के पहले फैशन डिजाइनर थे महात्मा गांधी
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 27.4 (P 25/R 30)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का इंग्लिश शब्द 'yogurt' है। | Gold: Yogurt
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 27.9 (P 22/R 38)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা (বাংলা: কলকাতা, রোমানাইজড: কলকাতা) হল ভারতের পশ্চিমবঙ্গ রাজ্যে… | Gold: ছিল না।
- [en_bd_25ec666ec9c7ac2b5f84b880a6a89483 | en_bd | sports | F1 28.3 (P 28/R 29)] Q: Who hit double century in test debut? | Pred: On 10 March 2005, during his debut, Mohsin Khan became the first play… | Gold: Brendon Kuruppu Jacques Rudolph Kyle Mayers Devon Conway Mathew Sincl…
- [hi_in_0d6da509cec6d048758fad3ce3e6579a | hi_in | names | F1 28.4 (P 54/R 19)] Q: शाहरुख खान का सबसे बड़ा बच्चा कौन है? | Pred: आर्यन खान | Gold: शाहरुख खान के छोटे बेटे अबराम खान 8 साल के हो गए हैं। अबराम का जन्म 2…
