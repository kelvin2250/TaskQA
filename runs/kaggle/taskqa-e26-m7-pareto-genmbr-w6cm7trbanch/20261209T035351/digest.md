# Digest E26_m7_pareto_genmbr/w6cm7trbanch — 20261208T185214_E26_m7_pareto_genmbr_6a545849
Giả thuyết: Track B s1337-Anchored Norm-Balanced 5-way Rank-160 Iso-C ([0.52,0.14,0.06,0.14,0.14] balancing LoRI 2.12x Frobenius norm) + Engine v2.5.1 + BGE-M3 + View-4 RAG + MBR v2 (no GenMBR, ~1.75h on acc11): combines s1337 as=62.61/hi=58.77 with r160 bn=58.27/en=62.49
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 5}, "MBR_GEN_SYNTH": false, "EVAL_DEV_TEST": false, "LOAD_ADAPTER": "", "MERGE_ADAPTERS": ["w5x3_krutrim2_12b", "w6m2a_kru_s2027", "w6m3a_kru_s3407", "w6m4a_kru_s4099", "w6m3bs1_kru_s5150"], "MERGE_WEIGHTS": [0.52, 0.14, 0.06, 0.14, 0.14], "MERGE_METHOD": "iso_c", "NORM_PRESERVE": false, "MERGE_LAMBDA": 1.0} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.35** (`0.6035`) | BS-P 62.50 (`0.6250`) | BS-R 59.31 (`0.5931`) | R-1 34.79 (`0.3479`) | R-L 29.24 (`0.2924`) | METEOR 26.84 (`0.2684`) | BLEU 14.84 (`0.1484`) | Script 99.96% | Words pred/gold: 27.7/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.35 | 62.50 | 59.31

Theo Ngôn ngữ: as (n=157): F1 61.61 [P 63.9/R 60.2, scr 100.0%] | bn (n=1883): F1 58.59 [P 59.9/R 58.8, scr 99.9%] | en (n=1820): F1 62.32 [P 63.7/R 61.6, scr 99.9%] | hi (n=1286): F1 58.89 [P 62.5/R 56.5, scr 100.0%]
Theo Vùng (lang_region): as_in: 61.61 (w=24/28) | bn_bd: 59.46 (w=23/32) | bn_in: 57.70 (w=21/21) | en_bd: 63.19 (w=36/41) | en_qa: 61.83 (w=35/39) | hi_in: 58.89 (w=26/35)
Theo Category (thấp -> cao): animals: 57.6 | immigration: 57.8 | language: 58.2 | cloths: 58.3 | religion: 58.7 | sports: 58.8 | travel: 58.9 | plants: 59.1 | education: 59.4 | business: 60.2 | names: 60.4 | tradition: 60.7 | food_drinks: 60.8 | general: 60.9 | literature: 61.6 | weather: 61.9 | geography: 63.0 | events: 63.2
Theo độ dài Gold (từ): 1-10: 58.40 (n=629) | 11-25: 61.75 (n=1244) | 26-45: 60.24 (n=2053) | 46+: 58.96 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 22.3 (P 19/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवर गौर (Indian Bison) हैं। | Gold: गाय
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 22.9 (P 22/R 24)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: वैज्ञानिकों ने पाया है कि सबसे पहले पृथ्वी पर जो पेड़ आए थे, वे 460 म… | Gold: ओल्ड त्जिक्को (स्वीडन)
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.4 (P 23/R 28)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहा जाता है। | Gold: Yogurt
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 26.0 (P 18/R 48)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई (CBSE) बोर्ड भारत में सबसे लोकप्रिय और व्यापक रूप से मान्यता … | Gold: सीबीएसई
- [hi_in_ef7e2597197c71fc9f662cef86aaefcb | hi_in | immigration | F1 26.4 (P 22/R 33)] Q: दुबई का 5 साल का वीजा कितने का है? | Pred: दुबई 5 साल के वीज़ा का खर्च (Dubai 5 Year Visa Cost) दुबई में पांच सा… | Gold: INR 4076.
- [en_qa_8879d16dc3242dec2f5fb87d2210f2c6 | en_qa | plants | F1 27.4 (P 25/R 31)] Q: Which country is famous for guava? | Pred: Guava is native to the Caribbean, Central America and northern South … | Gold: India.
