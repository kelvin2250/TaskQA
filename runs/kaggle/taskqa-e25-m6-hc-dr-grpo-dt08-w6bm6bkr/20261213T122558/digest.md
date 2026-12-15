# Digest E25_m6_hc_dr_grpo/dt08-w6bm6bkr — 20261212T230315_E25_m6_hc_dr_grpo_31bd9a19
Giả thuyết: Dev-test reporting for frozen taskqa-e25-m6-hc-dr-grpo-w6bm6bkrutrackb Dev 59.2029; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "INIT_MERGE_SPEC": {"name": "trackB_isoc_rank160_5way_raw", "adapters": ["w5x3_krutrim2_12b", "w6m2a_kru_s2027", "w6m3a_kru_s3407", "w6m4a_kru_s4099", "w6m3bs1_kru_s5150"], "method": "iso_c", "weights": [0.23, 0.2, 0.19, 0.19, 0.19], "norm_preserve": false, "lambda": 1.0}, "EVAL_DEV_TEST": true, "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 5.05h

**Dev 2B-All (Macro 4-lang): BS-F1 59.20** (`0.5920`) | BS-P 62.00 (`0.6200`) | BS-R 57.68 (`0.5768`) | R-1 33.36 (`0.3336`) | R-L 28.20 (`0.2820`) | METEOR 25.15 (`0.2515`) | BLEU 13.46 (`0.1346`) | Script 99.93% | Words pred/gold: 26.8/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
2 |    -   | 59.20 | 62.00 | 57.68

Theo Ngôn ngữ: as (n=157): F1 60.05 [P 63.7/R 57.7, scr 100.0%] | bn (n=1883): F1 57.79 [P 59.5/R 57.7, scr 99.9%] | en (n=1820): F1 61.17 [P 63.1/R 60.1, scr 99.8%] | hi (n=1286): F1 57.80 [P 61.7/R 55.3, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.05 (w=21/28) | bn_bd: 58.67 (w=22/32) | bn_in: 56.89 (w=21/21) | en_bd: 61.83 (w=35/41) | en_qa: 60.80 (w=33/39) | hi_in: 57.80 (w=25/35)
Theo Category (thấp -> cao): immigration: 56.4 | cloths: 56.8 | animals: 57.4 | language: 57.8 | sports: 57.8 | religion: 58.0 | travel: 58.1 | plants: 58.5 | business: 58.6 | education: 58.7 | names: 59.5 | food_drinks: 59.7 | general: 59.7 | tradition: 60.1 | weather: 60.4 | events: 60.8 | literature: 61.0 | geography: 61.5
Theo độ dài Gold (từ): 1-10: 58.50 (n=629) | 11-25: 60.56 (n=1244) | 26-45: 58.98 (n=2053) | 46+: 57.94 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_44e951229340c30960678cec93fe7f99 | hi_in | events | F1 17.9 (P 35/R 12)] Q: भारतीय अंतर्राष्ट्रीय फिल्म महोत्सव iffi का 54 वां संस्करण 20 से 28 नवंबर … | Pred: गोवा | Gold: केंद्रीय सूचना और प्रसारण मंत्री श्री अनुराग ठाकुर ने आज घोषणा की कि …
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 20.2 (P 17/R 25)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जीवों में से एक है गौर या भारतीय ग… | Gold: गाय
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.2 (P 19/R 36)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार क्षेत्र है, जो देश की कुल कार्… | Gold: चीनी उद्योग
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.4 (P 23/R 28)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहा जाता है। | Gold: Yogurt
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 26.0 (P 18/R 48)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई (CBSE) बोर्ड भारत में सबसे लोकप्रिय और व्यापक रूप से मान्यता … | Gold: सीबीएसई
- [as_in_d0a312cadb99b7c9829b149124218f33 | as_in | literature | F1 26.2 (P 46/R 18)] Q: সাহিত্য অকাডেমী বঁটা লাভ কৰা প্ৰথম অসমীয়া উপন্যাস কোনখন? | Pred: বনফুল | Gold: যতীন্দ্ৰ নাথ দুয়াৰা (অসমীয়া: अहि धीनाथ दुवा; ১৮৯২–১৯৬৪) অসমীয়া সাহ…
- [hi_in_0608fdcef043bfa370889e0ce6b77042 | hi_in | business | F1 26.2 (P 31/R 23)] Q: भारत में सबसे ज्यादा कमाई करने वाला मूवी कौन सा है? | Pred: दंगल (2016) | Gold: 'बाहुबली 2 द कंक्लूजन' साल 2022 में आई 'केजीएफ चैप्टर 2' ने 859.7 करो…
