# Digest E18_cultura_mbr_v2/w6m1akru212bmbr — 20261207T194556_E18_cultura_mbr_v2_149fd584
Giả thuyết: M1a Full Stage B on Krutrim-2-12B (12.25B, 58.96 Greedy -> CULTURA-MBR v2: Pilot Unconstrained Greedy + Dynamic Horizon + 4-lang MV-MBR; full Dev + DevTest submission)
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "w5x3_krutrim2_12b", "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 5}} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.01** (`0.6001`) | BS-P 62.64 (`0.6264`) | BS-R 58.56 (`0.5856`) | R-1 34.28 (`0.3428`) | R-L 28.88 (`0.2888`) | METEOR 25.95 (`0.2595`) | BLEU 13.57 (`0.1357`) | Script 99.95% | Words pred/gold: 25.3/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.01 | 62.64 | 58.56

Theo Ngôn ngữ: as (n=157): F1 61.67 [P 63.8/R 60.5, scr 100.0%] | bn (n=1883): F1 58.13 [P 60.2/R 57.6, scr 99.9%] | en (n=1820): F1 61.61 [P 63.6/R 60.4, scr 99.8%] | hi (n=1286): F1 58.63 [P 63.0/R 55.7, scr 100.0%]
Theo Vùng (lang_region): as_in: 61.67 (w=25/28) | bn_bd: 59.18 (w=21/32) | bn_in: 57.06 (w=18/21) | en_bd: 62.28 (w=34/41) | en_qa: 61.23 (w=32/39) | hi_in: 58.63 (w=23/35)
Theo Category (thấp -> cao): sports: 57.7 | religion: 57.8 | immigration: 57.9 | animals: 58.0 | plants: 58.5 | cloths: 58.5 | travel: 58.6 | language: 58.7 | education: 58.9 | business: 59.6 | tradition: 59.8 | food_drinks: 60.0 | names: 60.0 | general: 60.4 | events: 61.2 | weather: 61.6 | geography: 62.0 | literature: 62.5
Theo độ dài Gold (từ): 1-10: 59.42 (n=629) | 11-25: 61.28 (n=1244) | 26-45: 59.35 (n=2053) | 46+: 58.38 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 20.2 (P 17/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा संख्या में पाए जाने वाले जानवर गौर (भारतीय बाइसन… | Gold: गाय
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 22.8 (P 19/R 29)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक पोशाक साड़ी, लहंगा-चोली और कुर्ती-सल… | Gold: साड़ी
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 23.5 (P 23/R 24)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में दही (Curd) कहते हैं। | Gold: Yogurt
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 26.1 (P 26/R 26)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: सबसे पहले पृथ्वी पर कौन सा पेड़ आया था? सबसे पहले पृथ्वी पर ट्राइकोफा… | Gold: ओल्ड त्जिक्को (स्वीडन)
- [bn_in_b768406c831f687bf7a9dce4d3de48fc | bn_in | literature | F1 26.9 (P 20/R 40)] Q: বঙ্কিমচন্দ্রের গ্রন্থ সংখ্যা কত? | Pred: বঙ্কিমচন্দ্র চট্টোপাধ্যায়ের রচিত গ্রন্থাবলী হলো - দুর্গেশনন্দিনী (১৮… | Gold: ১৫টি উপন্যাস লিখেছিলেন
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 27.0 (P 21/R 38)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা, কলকাতা নামেও পরিচিত (2001 সাল পর্যন্ত এর সরকারী নাম), হল ভারত… | Gold: ছিল না।
- [bn_in_cfac7d049676421f6c47d14d46a01bbc | bn_in | names | F1 28.0 (P 18/R 64)] Q: বিশ্ব কবির নাম কি? | Pred: রবীন্দ্রনাথ ঠাকুর (৭ মে ১৮৬১ - ৭ আগস্ট ১৯৪১; ২৫ বৈশাখ ১২৬৮ - ২২ শ্রাব… | Gold: রবীন্দ্রনাথ
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 28.2 (P 37/R 23)] Q: दलित राष्ट्रपति कौन है? | Pred: राम नाथ कोविंद | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
