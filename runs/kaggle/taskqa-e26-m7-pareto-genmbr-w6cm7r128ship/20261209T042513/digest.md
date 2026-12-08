# Digest E26_m7_pareto_genmbr/w6cm7r128ship — 20261208T160947_E26_m7_pareto_genmbr_f911d84c
Giả thuyết: Full dev+dev_test shippable task.zip on acc12 (~4.4h): #2 M5a 4-way Rank-128 Iso-C (59.30 Greedy, BS-R=58.00 record, hi=57.70) + Engine v2.5.1 + BGE-M3 + View-4 Reranked RAG + Pareto-Safe GenMBR (K={12,5,5,4})
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "", "MERGE_ADAPTERS": ["w5x3_krutrim2_12b", "w6m2a_kru_s2027", "w6m3a_kru_s3407", "w6m4a_kru_s4099"], "MERGE_WEIGHTS": [0.28, 0.24, 0.24, 0.24], "MERGE_METHOD": "iso_c", "NORM_PRESERVE": false, "MERGE_LAMBDA": 1.0, "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 12, "hi": 5, "bn": 5, "en": 4}, "EVAL_DEV_TEST": true} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.30** (`0.6030`) | BS-P 62.29 (`0.6229`) | BS-R 59.40 (`0.5940`) | R-1 34.95 (`0.3495`) | R-L 29.48 (`0.2948`) | METEOR 27.31 (`0.2731`) | BLEU 15.29 (`0.1529`) | Script 99.96% | Words pred/gold: 27.5/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.30 | 62.29 | 59.40

Theo Ngôn ngữ: as (n=157): F1 61.37 [P 63.1/R 60.4, scr 100.0%] | bn (n=1883): F1 58.51 [P 59.7/R 58.9, scr 99.9%] | en (n=1820): F1 62.55 [P 64.0/R 61.8, scr 99.9%] | hi (n=1286): F1 58.76 [P 62.4/R 56.4, scr 100.0%]
Theo Vùng (lang_region): as_in: 61.37 (w=26/28) | bn_bd: 59.50 (w=23/32) | bn_in: 57.49 (w=20/21) | en_bd: 62.94 (w=36/41) | en_qa: 62.32 (w=34/39) | hi_in: 58.76 (w=26/35)
Theo Category (thấp -> cao): immigration: 57.6 | animals: 58.1 | sports: 58.2 | language: 58.6 | plants: 58.7 | education: 58.8 | travel: 59.0 | religion: 59.1 | cloths: 59.3 | business: 60.3 | names: 60.4 | tradition: 60.4 | food_drinks: 60.9 | general: 61.2 | literature: 61.5 | weather: 62.2 | geography: 62.5 | events: 63.1
Theo độ dài Gold (từ): 1-10: 58.69 (n=629) | 11-25: 61.79 (n=1244) | 26-45: 60.13 (n=2053) | 46+: 59.00 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 22.2 (P 19/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक संख्या में पाए जाने वाले जानवर चूहे हैं. | Gold: गाय
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 23.8 (P 16/R 45)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई: केंद्रीय माध्यमिक शिक्षा बोर्ड (सीबीएसई) भारत में सबसे लोकप्… | Gold: सीबीएसई
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 24.4 (P 25/R 24)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: वैज्ञानिकों ने पाया है कि सबसे पहले आने वाला पेड़ 47 करोड़ साल पहले आ… | Gold: ओल्ड त्जिक्को (स्वीडन)
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.4 (P 23/R 28)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहा जाता है। | Gold: Yogurt
- [en_bd_25ec666ec9c7ac2b5f84b880a6a89483 | en_bd | sports | F1 26.9 (P 26/R 28)] Q: Who hit double century in test debut? | Pred: On 10 February 2017, during the first test of the tour of India in Pu… | Gold: Brendon Kuruppu Jacques Rudolph Kyle Mayers Devon Conway Mathew Sincl…
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 27.0 (P 21/R 38)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা, কলকাতা নামেও পরিচিত (2001 সাল পর্যন্ত এর সরকারী নাম), হল ভারত… | Gold: ছিল না।
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 27.7 (P 21/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शाकाहारी रहते … | Gold: गुजरात
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 28.0 (P 20/R 44)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: নেপাল এবং চীন যৌথভাবে ঘোষণা করেছে যে পৃথিবীর সর্বোচ্চ পর্বতশৃঙ্গ এভার… | Gold: এভারেস্ট
