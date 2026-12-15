# Digest E14_cultura_mbr_fbeta/w4x8g431bmbr — 20261206T024503_E14_cultura_mbr_fbeta_fa612c05
Giả thuyết: Wave 4 Flagship Championship Finalist (~8.97h exact runtime inside acc7 12.1h quota): Single Google Gemma-4-31B-IT (59.34 greedy, PASS Gate 2 p=0.0000) + Soft EOS Horizon + Cardinal F_beta^1.65 CULTURA-MBR + 3-view Assamese MV-MBR -> targets 60.20-60.55+
Overrides: {"MODEL_NAME": "google/gemma-4-31B-it", "MODEL_HINT": "gemma-4-31b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "taskqa-e13-unimax-clean-v1-w4x3g431b", "GEN_MAX_BATCH": 64, "GEN_TOKENS_PER_BATCH": 65536, "SAMPLE_TOKENS_PER_BATCH": 40960, "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 25, "bn_bd": 22, "bn_in": 0}, "EOS_SOFT_PENALTY": 1.07, "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N_BY_LANG": {"as": 16, "hi": 5, "bn": 4, "en": 3}, "MBR_UTILITY_MODE": "raw", "MBR_MULTIVIEW_LANGS": ["as"], "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "MBR_SHORT_FACTOID_BETA": 0.95, "MBR_POWER": 1.65, "MBR_GREEDY_WEIGHT": 1.15} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.24** (`0.6024`) | BS-P 62.10 (`0.6210`) | BS-R 59.44 (`0.5944`) | R-1 34.71 (`0.3471`) | R-L 28.77 (`0.2877`) | METEOR 26.60 (`0.2660`) | BLEU 14.34 (`0.1434`) | Script 99.99% | Words pred/gold: 26.3/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.24 | 62.10 | 59.44

Theo Ngôn ngữ: as (n=157): F1 61.28 [P 62.3/R 61.0, scr 100.0%] | bn (n=1883): F1 57.95 [P 59.0/R 58.4, scr 100.0%] | en (n=1820): F1 62.05 [P 64.7/R 60.3, scr 99.9%] | hi (n=1286): F1 59.68 [P 62.4/R 58.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 61.28 (w=26/28) | bn_bd: 58.42 (w=24/32) | bn_in: 57.47 (w=18/21) | en_bd: 61.93 (w=31/41) | en_qa: 62.12 (w=30/39) | hi_in: 59.68 (w=28/35)
Theo Category (thấp -> cao): immigration: 57.0 | cloths: 58.3 | animals: 58.3 | religion: 58.8 | education: 58.8 | sports: 58.8 | plants: 59.0 | language: 59.0 | travel: 59.4 | tradition: 59.8 | names: 59.9 | business: 59.9 | food_drinks: 60.0 | general: 61.5 | literature: 61.5 | geography: 61.9 | events: 62.0 | weather: 62.5
Theo độ dài Gold (từ): 1-10: 57.16 (n=629) | 11-25: 61.83 (n=1244) | 26-45: 60.13 (n=2053) | 46+: 59.09 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 21.4 (P 20/R 22)] Q: दही का इंग्लिश शब्द क्या है? | Pred: 'दही' को इंग्लिश में 'Curd' कहते हैं। | Gold: Yogurt
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 22.3 (P 16/R 35)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: भारत में सभी शिक्षा बोर्डों के बीच, सीबीएसई (केंद्रीय माध्यमिक शिक्षा… | Gold: सीबीएसई
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 23.4 (P 20/R 29)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक पाया जाने वाला जीव चूहा है। | Gold: गाय
- [hi_in_ef7e2597197c71fc9f662cef86aaefcb | hi_in | immigration | F1 23.8 (P 21/R 27)] Q: दुबई का 5 साल का वीजा कितने का है? | Pred: दुबई में 5 साल का गोल्डन वीजा पाने के लिए आपको लगभग 17,000 रुपये से ल… | Gold: INR 4076.
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.6 (P 21/R 33)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: भारत में सबसे बड़ा नियोक्ता कृषि क्षेत्र है, जो देश की कुल आबादी के 5… | Gold: चीनी उद्योग
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 26.8 (P 23/R 33)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: সর্বভারতীয় তৃণমূল কংগ্রেস (TMC) একটি ভারতীয় রাজনৈতিক দল। | Gold: ৭৭
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 27.3 (P 35/R 22)] Q: दलित राष्ट्रपति कौन है? | Pred: राम नाथ कोविन्द | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_f2cce85cb69cee7ba0d50ec7a317b0c2 | hi_in | religion | F1 28.0 (P 21/R 41)] Q: असम का मुख्य त्योहार कौन सा है? | Pred: बिहू असम का सबसे महत्वपूर्ण त्योहार है। यह साल में तीन बार मनाया जाता… | Gold: बिहु
- [hi_in_1478c3a7dd702af94943b166a9f30a5e | hi_in | cloths | F1 28.1 (P 32/R 25)] Q: साड़ी पहनने के कितने अलग अलग तरीके हैं? | Pred: साड़ी पहनने के 10 तरीके | Gold: 1 ओपन पल्‍लू साड़ी स्‍टाइल 2 साड़ी ऑन स्‍कर्ट ... 3 साड़ी विद जैकेट .…
