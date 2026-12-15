# Digest E26_m7_pareto_genmbr/dt01-w6cm7akr — 20261212T184442_E26_m7_pareto_genmbr_43045fbe
Giả thuyết: Dev-test reporting for frozen taskqa-e26-m7-pareto-genmbr-w6cm7akrutracka Dev 60.5498; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "INIT_MERGE_SPEC": {"name": "s1337_control", "adapters": ["w5x3_krutrim2_12b"], "method": "linear", "weights": [1.0], "norm_preserve": false, "lambda": 1.0}, "LOAD_ADAPTER": "taskqa-e25-m6-hc-dr-grpo-w6bm6akrugrpo", "LOAD_ADAPTER_ALPHA": 32, "LOAD_ADAPTER_RSLORA": true, "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 5}, "EVAL_DEV_TEST": true, "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.55** (`0.6055`) | BS-P 62.97 (`0.6297`) | BS-R 59.26 (`0.5926`) | R-1 35.31 (`0.3531`) | R-L 30.00 (`0.3000`) | METEOR 27.21 (`0.2721`) | BLEU 15.30 (`0.1530`) | Script 99.96% | Words pred/gold: 26.0/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.55 | 62.97 | 59.26

Theo Ngôn ngữ: as (n=157): F1 62.76 [P 64.5/R 61.8, scr 100.0%] | bn (n=1883): F1 58.37 [P 60.2/R 58.1, scr 100.0%] | en (n=1820): F1 62.36 [P 64.2/R 61.3, scr 99.8%] | hi (n=1286): F1 58.72 [P 63.0/R 55.8, scr 100.0%]
Theo Vùng (lang_region): as_in: 62.76 (w=26/28) | bn_bd: 59.65 (w=21/32) | bn_in: 57.06 (w=19/21) | en_bd: 62.83 (w=35/41) | en_qa: 62.09 (w=32/39) | hi_in: 58.72 (w=24/35)
Theo Category (thấp -> cao): immigration: 57.6 | animals: 57.8 | sports: 58.4 | travel: 58.6 | education: 58.6 | language: 58.9 | religion: 58.9 | plants: 59.4 | cloths: 59.4 | names: 59.7 | business: 60.0 | food_drinks: 60.7 | tradition: 60.8 | general: 60.9 | weather: 61.3 | literature: 62.3 | events: 62.4 | geography: 62.5
Theo độ dài Gold (từ): 1-10: 58.96 (n=629) | 11-25: 61.78 (n=1244) | 26-45: 60.16 (n=2053) | 46+: 58.45 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 21.6 (P 20/R 24)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का इंग्लिश शब्द क्या है का उत्तर दही (Curd) है। | Gold: Yogurt
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 21.7 (P 18/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवर गौर (इंडियन बाइसन) हैं। | Gold: गाय
- [hi_in_edaed0da2d1183d453fd68361ca471b8 | hi_in | names | F1 22.0 (P 26/R 19)] Q: किशोर कुमार की पत्नी कितनी है? | Pred: चार | Gold: Kishore Kumar ने एक-दो नहीं बल्कि चार शादियां की थी।
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [bn_in_9ac3929c6f1805a348b46c3a721769ab | bn_in | food_drinks | F1 26.0 (P 21/R 34)] Q: ভারতের জাতীয় জিনিস কয়টি? | Pred: ভারতের জাতীয় প্রতীকগুলির মধ্যে রয়েছে ভারতের জাতীয় পশু হিসাবে রয়্য… | Gold: 17টি
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 27.2 (P 21/R 40)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: भारत में 4 प्रमुख बोर्ड हैं - सीबीएसई, आईसीएसई, एनआईओएस और राज्य बोर्… | Gold: सीबीएसई
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 27.8 (P 27/R 29)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: सबसे पहले पृथ्वी पर कौन सा पेड़ आया था? सबसे पहले पृथ्वी पर टेरिडोफाइ… | Gold: ओल्ड त्जिक्को (स्वीडन)
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 28.0 (P 20/R 44)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: নেপাল এবং চীন যৌথভাবে ঘোষণা করেছে যে পৃথিবীর সর্বোচ্চ পর্বতশৃঙ্গ এভার… | Gold: এভারেস্ট
