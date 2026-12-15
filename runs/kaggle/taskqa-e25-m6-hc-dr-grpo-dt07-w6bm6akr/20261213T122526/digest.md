# Digest E25_m6_hc_dr_grpo/dt07-w6bm6akr — 20261212T224135_E25_m6_hc_dr_grpo_f0dc4463
Giả thuyết: Dev-test reporting for frozen taskqa-e25-m6-hc-dr-grpo-w6bm6akrugrpo Dev 59.2379; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "INIT_MERGE_SPEC": {"name": "s1337_control", "adapters": ["w5x3_krutrim2_12b"], "method": "linear", "weights": [1.0], "norm_preserve": false, "lambda": 1.0}, "EVAL_DEV_TEST": true, "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 4.63h

**Dev 2B-All (Macro 4-lang): BS-F1 59.24** (`0.5924`) | BS-P 62.19 (`0.6219`) | BS-R 57.55 (`0.5755`) | R-1 33.41 (`0.3341`) | R-L 28.31 (`0.2831`) | METEOR 25.02 (`0.2502`) | BLEU 13.17 (`0.1317`) | Script 99.93% | Words pred/gold: 26.1/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
2 |    -   | 59.24 | 62.19 | 57.55

Theo Ngôn ngữ: as (n=157): F1 60.38 [P 64.0/R 57.9, scr 100.0%] | bn (n=1883): F1 57.77 [P 59.7/R 57.5, scr 99.9%] | en (n=1820): F1 61.00 [P 63.0/R 59.8, scr 99.8%] | hi (n=1286): F1 57.81 [P 62.0/R 55.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.38 (w=20/28) | bn_bd: 58.52 (w=21/32) | bn_in: 56.99 (w=21/21) | en_bd: 61.42 (w=35/41) | en_qa: 60.76 (w=33/39) | hi_in: 57.81 (w=24/35)
Theo Category (thấp -> cao): cloths: 56.6 | animals: 57.1 | immigration: 57.2 | travel: 57.6 | sports: 57.8 | religion: 58.1 | plants: 58.1 | language: 58.3 | education: 58.5 | business: 58.9 | tradition: 59.1 | food_drinks: 59.4 | names: 59.6 | general: 60.0 | weather: 60.0 | events: 60.6 | literature: 61.1 | geography: 61.5
Theo độ dài Gold (từ): 1-10: 58.80 (n=629) | 11-25: 60.60 (n=1244) | 26-45: 58.85 (n=2053) | 46+: 57.72 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [en_bd_47d279b3d041e20dd71e042a923adbfd | en_bd | sports | F1 24.9 (P 23/R 27)] Q: Who is the coach of Bangladesh women's cricket team? | Pred: Bangladesh women's national cricket team (Bengali: বাংলাদেশ মহিলা ক্র… | Gold: Team coach Hashan Tillakaratne
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.4 (P 23/R 28)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहा जाता है। | Gold: Yogurt
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.6 (P 19/R 38)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार प्रदाता है, जो देश की कुल कार्… | Gold: चीनी उद्योग
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 26.0 (P 18/R 48)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई (CBSE) बोर्ड भारत में सबसे लोकप्रिय और व्यापक रूप से मान्यता … | Gold: सीबीएसई
- [hi_in_0608fdcef043bfa370889e0ce6b77042 | hi_in | business | F1 26.2 (P 31/R 23)] Q: भारत में सबसे ज्यादा कमाई करने वाला मूवी कौन सा है? | Pred: दंगल (2016) | Gold: 'बाहुबली 2 द कंक्लूजन' साल 2022 में आई 'केजीएफ चैप्टर 2' ने 859.7 करो…
- [hi_in_bc3218bb5ba6f51a19e2561a60316e20 | hi_in | education | F1 27.7 (P 35/R 23)] Q: दुनिया की सबसे कठिन परीक्षा कौन सी है? | Pred: गैरीसन परीक्षा | Gold: दुनिया की सबसे कठिन परीक्षा चीन की गाओकाओ(Gaokao) एग्जाम को माना जाता…
- [en_bd_4e634aa16b704665a6a8e572f149856f | en_bd | events | F1 27.9 (P 25/R 31)] Q: What is Diwali called in Bengali? | Pred: Diwali, or Deepavali, is a festival of lights and one of the major fe… | Gold: Bengali: দীপাবলী
