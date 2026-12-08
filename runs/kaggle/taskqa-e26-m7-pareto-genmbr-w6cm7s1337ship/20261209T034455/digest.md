# Digest E26_m7_pareto_genmbr/w6cm7s1337ship — 20261208T160539_E26_m7_pareto_genmbr_1a6fb40f
Giả thuyết: Full dev+dev_test shippable task.zip on acc10 (~4.4h): #1 M5a s1337_control (59.50 Greedy) + Engine v2.5.1 + BGE-M3 + View-4 Reranked RAG + Pareto-Safe GenMBR (K={12,5,5,4})
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "w5x3_krutrim2_12b", "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 12, "hi": 5, "bn": 5, "en": 4}, "EVAL_DEV_TEST": true} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.49** (`0.6049`) | BS-P 62.89 (`0.6289`) | BS-R 59.22 (`0.5922`) | R-1 35.35 (`0.3535`) | R-L 29.98 (`0.2998`) | METEOR 27.26 (`0.2726`) | BLEU 15.43 (`0.1543`) | Script 99.96% | Words pred/gold: 26.2/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.49 | 62.89 | 59.22

Theo Ngôn ngữ: as (n=157): F1 62.63 [P 64.4/R 61.6, scr 100.0%] | bn (n=1883): F1 58.41 [P 60.2/R 58.2, scr 100.0%] | en (n=1820): F1 62.31 [P 64.0/R 61.3, scr 99.8%] | hi (n=1286): F1 58.59 [P 62.9/R 55.7, scr 100.0%]
Theo Vùng (lang_region): as_in: 62.63 (w=26/28) | bn_bd: 59.48 (w=22/32) | bn_in: 57.32 (w=19/21) | en_bd: 62.52 (w=34/41) | en_qa: 62.20 (w=33/39) | hi_in: 58.59 (w=24/35)
Theo Category (thấp -> cao): animals: 57.6 | immigration: 57.8 | sports: 58.2 | religion: 58.5 | education: 58.6 | travel: 58.7 | plants: 58.9 | cloths: 59.0 | language: 59.1 | business: 59.7 | names: 60.1 | tradition: 60.3 | food_drinks: 60.6 | general: 61.3 | weather: 61.8 | literature: 62.1 | events: 62.1 | geography: 62.8
Theo độ dài Gold (từ): 1-10: 59.46 (n=629) | 11-25: 61.54 (n=1244) | 26-45: 60.01 (n=2053) | 46+: 58.55 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 16.6 (P 12/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक संख्या में पाया जाने वाला जानवर गौर है, | Gold: गाय
- [hi_in_edaed0da2d1183d453fd68361ca471b8 | hi_in | names | F1 22.0 (P 26/R 19)] Q: किशोर कुमार की पत्नी कितनी है? | Pred: चार | Gold: Kishore Kumar ने एक-दो नहीं बल्कि चार शादियां की थी।
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 22.6 (P 22/R 23)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में कर्ड (curd) कहते हैं. | Gold: Yogurt
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 24.9 (P 18/R 38)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: बता दें कि भारत में मुख्य तौर पर तीन बोर्ड हैं - सीबीएसई (CBSE), आईसी… | Gold: सीबीएसई
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 26.2 (P 23/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: रूस के मैग्नस कार्लसन ने भारत के आर प्रज्ञानंद को पछाड़कर वर्तमान विश… | Gold: डिंग लिरेन
- [hi_in_0c07923c2e006c433052f4e4a37c08e5 | hi_in | religion | F1 26.7 (P 51/R 18)] Q: बौद्ध धर्म के निर्माता कौन है? | Pred: गौतम बुद्ध | Gold: प्रारंभिक बौद्ध ग्रंथ देव ब्रह्मा सहम्पति ने बुद्ध से उपदेश देने के ल…
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 27.0 (P 21/R 38)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা, কলকাতা নামেও পরিচিত (2001 সাল পর্যন্ত এর সরকারী নাম), হল ভারত… | Gold: ছিল না।
