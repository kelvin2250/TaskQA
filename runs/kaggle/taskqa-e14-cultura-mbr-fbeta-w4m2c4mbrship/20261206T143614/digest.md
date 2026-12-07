# Digest E14_cultura_mbr_fbeta/w4m2c4mbrship — 20261205T202310_E14_cultura_mbr_fbeta_bb6504be
Giả thuyết: Wave 4 Guaranteed Shippable Packaging of W3-M1 Winner (59.12 Dev, PASS Gate 2 vs W3-X1 58.35 p=0.0000) on idle acc5 (13.8h quota, exact 10.3h runtime <12h safe): c4_s1337_neft + Cardinal Layer-9 F_beta^1.65 CULTURA-MBR + 3-view Assamese MV-MBR + full dev_test task.zip
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "c4_s1337_neft", "EVAL_DEV_TEST": true, "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N_BY_LANG": {"as": 16, "hi": 4, "bn": 4, "en": 3}, "MBR_UTILITY_MODE": "raw", "MBR_MULTIVIEW_LANGS": ["as"], "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "MBR_SHORT_FACTOID_BETA": 0.95, "MBR_POWER": 1.65, "MBR_GREEDY_WEIGHT": 1.15} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 59.00** (`0.5900`) | BS-P 61.73 (`0.6173`) | BS-R 57.37 (`0.5737`) | R-1 32.49 (`0.3249`) | R-L 27.34 (`0.2734`) | METEOR 23.97 (`0.2397`) | BLEU 12.06 (`0.1206`) | Script 99.97% | Words pred/gold: 25.4/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.00 | 61.73 | 57.37

Theo Ngôn ngữ: as (n=157): F1 60.33 [P 63.4/R 58.3, scr 100.0%] | bn (n=1883): F1 57.09 [P 59.0/R 56.5, scr 100.0%] | en (n=1820): F1 61.47 [P 63.4/R 60.3, scr 99.9%] | hi (n=1286): F1 57.11 [P 61.1/R 54.4, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.33 (w=22/28) | bn_bd: 57.72 (w=20/32) | bn_in: 56.44 (w=19/21) | en_bd: 61.69 (w=33/41) | en_qa: 61.34 (w=33/39) | hi_in: 57.11 (w=24/35)
Theo Category (thấp -> cao): immigration: 56.2 | sports: 56.9 | education: 56.9 | cloths: 56.9 | religion: 57.2 | language: 57.4 | plants: 57.7 | travel: 58.0 | animals: 58.0 | tradition: 58.3 | names: 59.0 | food_drinks: 59.4 | weather: 59.7 | business: 59.9 | events: 60.3 | general: 60.5 | geography: 60.6 | literature: 60.9
Theo độ dài Gold (từ): 1-10: 57.50 (n=629) | 11-25: 60.40 (n=1244) | 26-45: 58.72 (n=2053) | 46+: 57.73 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_9d5b0b4d3eca1306da410c596429e9c9 | hi_in | tradition | F1 24.3 (P 18/R 37)] Q: निम्नलिखित में से कौन एक लोकप्रिय नवरात्रि लोक नृत्य है? | Pred: नवरात्रि के दौरान, लोग अपने पसंदीदा लोक नृत्यों का आनंद लेते हैं। इनम… | Gold: गरबा
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 25.2 (P 30/R 22)] Q: दलित राष्ट्रपति कौन है? | Pred: राष्ट्रपति द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 26.1 (P 17/R 51)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई को भारत में सर्वश्रेष्ठ बोर्ड माना जाता है, | Gold: सीबीएसई
- [hi_in_204af4fa85f25fb58dc908d2993e949d | hi_in | tradition | F1 26.3 (P 21/R 34)] Q: नवरात्रि में कौन सा नृत्य किया जाता है? | Pred: नौ दिनों के भीतर बहुत सारे त्योहार होते हैं। नवरात्रि फेस्टिवल के दौर… | Gold: गरबा
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 26.4 (P 21/R 35)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: महिलाएं सलवार, चोली, कुर्ती, साड़ी, लुंगी और सूट पहनती हैं। | Gold: साड़ी
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 26.5 (P 24/R 30)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का अंग्रेजी में नाम 'योगर्ट' है। | Gold: Yogurt
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 26.9 (P 24/R 31)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक चूहे पाए जाते हैं। | Gold: गाय
- [bn_in_da2a02411bf9d2155bc421d355d98686 | bn_in | weather | F1 27.8 (P 19/R 56)] Q: পশ্চিমবঙ্গের কোথায় সারা বছর ঠান্ডা থাকে? | Pred: পশ্চিমবঙ্গের দার্জিলিং একটি উচ্চভূমি, যা নিম্নভূমি থেকে 1,000 মিটার (… | Gold: দার্জিলিং
