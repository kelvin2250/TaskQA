# Digest E20_m3_clean_bridge_lori/w6m3akrus3407 — 20261208T040056_E20_m3_clean_bridge_lori_6c2b8a7b
Giả thuyết: M3a Orthogonal Trajectory #3 (s3407) on Krutrim-2-12B: Clean hi_in->as_in (0% bn_in source, 0% Bangla bleed) + en_bd->bn_bd Dhaka Bridge + LoRI Orthogonal Subspace Training
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00022, "SEED": 3407, "EVAL_DEV_TEST": false, "REFURB_TEACHER_ADAPTER": "w5x3_krutrim2_12b"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.48h

**Dev 2B-All (Macro 4-lang): BS-F1 58.59** (`0.5859`) | BS-P 61.49 (`0.6149`) | BS-R 56.95 (`0.5695`) | R-1 32.24 (`0.3224`) | R-L 27.40 (`0.2740`) | METEOR 23.96 (`0.2396`) | BLEU 12.32 (`0.1232`) | Script 99.95% | Words pred/gold: 24.0/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1309 | 58.59 | 61.49 | 56.95

Theo Ngôn ngữ: as (n=157): F1 59.18 [P 61.4/R 57.9, scr 100.0%] | bn (n=1883): F1 57.27 [P 59.4/R 56.7, scr 99.9%] | en (n=1820): F1 60.69 [P 63.2/R 59.1, scr 99.9%] | hi (n=1286): F1 57.22 [P 61.9/R 54.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.18 (w=24/28) | bn_bd: 58.18 (w=20/32) | bn_in: 56.33 (w=18/21) | en_bd: 61.14 (w=32/41) | en_qa: 60.44 (w=30/39) | hi_in: 57.22 (w=21/35)
Theo Category (thấp -> cao): immigration: 56.6 | animals: 56.8 | religion: 57.0 | cloths: 57.0 | travel: 57.1 | sports: 57.2 | plants: 57.2 | education: 58.0 | language: 58.3 | tradition: 58.5 | business: 58.7 | names: 58.9 | food_drinks: 59.3 | general: 59.4 | literature: 59.9 | weather: 60.5 | geography: 60.8 | events: 60.8
Theo độ dài Gold (từ): 1-10: 58.53 (n=629) | 11-25: 60.22 (n=1244) | 26-45: 58.10 (n=2053) | 46+: 57.52 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 23.4 (P 21/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाया जाने वाला जानवर गौर है। | Gold: गाय
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 23.5 (P 27/R 21)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: सबसे पहले पेड़-पौधे पानी में ही पैदा हुए थे। | Gold: ओल्ड त्जिक्को (स्वीडन)
- [bn_in_61768d07efc31123682d6e3983908669 | bn_in | immigration | F1 24.4 (P 19/R 35)] Q: বিয়ের কতদিন পর গ্রীন কার্ড পাওয়া যায়? | Pred: আপনি যদি আপনার জীবনসঙ্গীকে মার্কিন যুক্তরাষ্ট্রে নিয়ে আসতে চান, তাহল… | Gold: 9.3 মাস
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 24.5 (P 22/R 27)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में यॉगर्ट (yogurt) कहते हैं। | Gold: Yogurt
- [hi_in_970dba10ea719bf4731ecc83034fa10c | hi_in | plants | F1 24.9 (P 36/R 19)] Q: सबसे अच्छा छायादार पेड़ कौन सा है? | Pred: सिल्वर मेपल | Gold: जापानी पगोडा वृक्ष घनी छाया प्रदान करने वाले, इन पेड़ों को वसंत ऋतु म…
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.5 (P 20/R 35)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार सृजक है, जो देश के कुल श्रम बल… | Gold: चीनी उद्योग
- [hi_in_8f81023ed6f620bc2bce0cd8e4fe0939 | hi_in | literature | F1 25.8 (P 22/R 31)] Q: हिंदी साहित्य के रचनाकार कौन हैं? | Pred: हिंदी साहित्य के इतिहास में भक्तिकाल का नाम स्वर्ण अक्षरों में अंकित … | Gold: आचार्य रामचन्द्र शुक्ल
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 26.6 (P 19/R 45)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: भारत के लिए वीज़ा आवेदन केंद्र (वीएसी) के माध्यम से या सीधे ई-वीजा आव… | Gold: 30 दिन
