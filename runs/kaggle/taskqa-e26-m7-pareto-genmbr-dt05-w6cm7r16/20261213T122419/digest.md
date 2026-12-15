# Digest E26_m7_pareto_genmbr/dt05-w6cm7r16 — 20261212T183125_E26_m7_pareto_genmbr_adf6d0f1
Giả thuyết: Dev-test reporting for frozen taskqa-e26-m7-pareto-genmbr-w6cm7r160norgpo Dev 60.2805; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 5}, "EVAL_DEV_TEST": true, "LOAD_ADAPTER": "", "MERGE_ADAPTERS": ["w5x3_krutrim2_12b", "w6m2a_kru_s2027", "w6m3a_kru_s3407", "w6m4a_kru_s4099", "w6m3bs1_kru_s5150"], "MERGE_WEIGHTS": [0.23, 0.2, 0.19, 0.19, 0.19], "MERGE_METHOD": "iso_c", "NORM_PRESERVE": false, "MERGE_LAMBDA": 1.0, "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.28** (`0.6028`) | BS-P 62.41 (`0.6241`) | BS-R 59.24 (`0.5924`) | R-1 34.71 (`0.3471`) | R-L 29.11 (`0.2911`) | METEOR 26.77 (`0.2677`) | BLEU 14.64 (`0.1464`) | Script 99.96% | Words pred/gold: 27.5/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.28 | 62.41 | 59.24

Theo Ngôn ngữ: as (n=157): F1 61.79 [P 64.0/R 60.5, scr 100.0%] | bn (n=1883): F1 58.27 [P 59.4/R 58.6, scr 99.9%] | en (n=1820): F1 62.49 [P 64.0/R 61.8, scr 99.9%] | hi (n=1286): F1 58.56 [P 62.4/R 56.1, scr 100.0%]
Theo Vùng (lang_region): as_in: 61.79 (w=24/28) | bn_bd: 59.33 (w=23/32) | bn_in: 57.20 (w=20/21) | en_bd: 63.08 (w=35/41) | en_qa: 62.16 (w=35/39) | hi_in: 58.56 (w=26/35)
Theo Category (thấp -> cao): animals: 57.6 | immigration: 58.1 | language: 58.1 | sports: 58.2 | travel: 58.4 | religion: 59.0 | cloths: 59.0 | plants: 59.1 | education: 59.2 | names: 59.9 | tradition: 60.2 | business: 60.2 | food_drinks: 60.8 | general: 61.0 | literature: 61.4 | weather: 61.5 | geography: 62.2 | events: 62.9
Theo độ dài Gold (từ): 1-10: 58.10 (n=629) | 11-25: 61.67 (n=1244) | 26-45: 60.05 (n=2053) | 46+: 58.96 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 20.8 (P 18/R 25)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाये जाने वाले जानवर गौर (बाइसन) और नीलगाय हैं। | Gold: गाय
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 23.2 (P 17/R 38)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: केंद्रीय माध्यमिक शिक्षा बोर्ड (सीबीएसई) भारत में स्कूली शिक्षा के लि… | Gold: सीबीएसई
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.4 (P 23/R 28)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहा जाता है। | Gold: Yogurt
- [en_bd_47d279b3d041e20dd71e042a923adbfd | en_bd | sports | F1 25.4 (P 23/R 29)] Q: Who is the coach of Bangladesh women's cricket team? | Pred: Bangladesh women's cricket team (Bengali: বাংলাদেশ জাতীয় মহিলা ক্রিক… | Gold: Team coach Hashan Tillakaratne
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 26.7 (P 19/R 44)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: আল ইন্ডিয়া তৃণমূল কংগ্রেস (এআইটিএমসি) হল একটি ভারতীয় রাজনৈতিক দল, য… | Gold: ৭৭
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 28.0 (P 20/R 44)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: নেপাল এবং চীন যৌথভাবে ঘোষণা করেছে যে পৃথিবীর সর্বোচ্চ পর্বতশৃঙ্গ এভার… | Gold: এভারেস্ট
