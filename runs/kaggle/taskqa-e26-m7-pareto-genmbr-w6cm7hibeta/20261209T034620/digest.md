# Digest E26_m7_pareto_genmbr/w6cm7hibeta — 20261208T190632_E26_m7_pareto_genmbr_1b82d957
Giả thuyết: Targeted hi_in Recall-Lifted s1337_control (beta_hi=1.38, min_w_hi=28, beta_bn_bd=1.18, min_w_bn_bd=22) + Engine v2.5.1 + BGE-M3 + View-4 RAG + MBR v2 (no GenMBR, ~1.75h on acc13): attacks #1 residual hi_in Recall gap (-2.3 vs 30.7B) while preserving P=63.02
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 5}, "MBR_GEN_SYNTH": false, "EVAL_DEV_TEST": false, "LOAD_ADAPTER": "w5x3_krutrim2_12b", "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.38, "bn_bd": 1.18, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}, "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 28, "bn_bd": 22, "en_qa": 0, "bn_in": 0}} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 60.39** (`0.6039`) | BS-P 62.95 (`0.6295`) | BS-R 58.95 (`0.5895`) | R-1 34.74 (`0.3474`) | R-L 29.46 (`0.2946`) | METEOR 26.48 (`0.2648`) | BLEU 14.41 (`0.1441`) | Script 99.95% | Words pred/gold: 25.8/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 60.39 | 62.95 | 58.95

Theo Ngôn ngữ: as (n=157): F1 62.61 [P 64.7/R 61.3, scr 100.0%] | bn (n=1883): F1 58.22 [P 60.2/R 57.8, scr 99.9%] | en (n=1820): F1 61.98 [P 64.0/R 60.7, scr 99.8%] | hi (n=1286): F1 58.76 [P 62.9/R 56.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 62.61 (w=24/28) | bn_bd: 59.01 (w=21/32) | bn_in: 57.41 (w=19/21) | en_bd: 62.24 (w=34/41) | en_qa: 61.84 (w=32/39) | hi_in: 58.76 (w=25/35)
Theo Category (thấp -> cao): animals: 57.1 | immigration: 57.8 | religion: 58.2 | travel: 58.4 | sports: 58.6 | language: 59.0 | cloths: 59.1 | education: 59.2 | plants: 59.3 | business: 59.5 | names: 59.5 | tradition: 60.2 | food_drinks: 60.4 | general: 60.9 | weather: 61.2 | literature: 61.7 | events: 61.9 | geography: 62.9
Theo độ dài Gold (từ): 1-10: 59.66 (n=629) | 11-25: 61.56 (n=1244) | 26-45: 59.67 (n=2053) | 46+: 58.37 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 21.4 (P 18/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवर गौर (भारतीय बाइसन) हैं। | Gold: गाय
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 22.7 (P 24/R 21)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: पृथ्वी पर सबसे पुराने जीवाश्म पेड़ 38.5 करोड़ साल पहले के हैं। | Gold: ओल्ड त्जिक्को (स्वीडन)
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [bn_in_c0dec0d014f2e09c4a76a2a111982275 | bn_in | general | F1 24.4 (P 35/R 19)] Q: টলিউডের মহানায়ক উপাধি কে লাভ করেন? | Pred: এন টি আর | Gold: উত্তম কুমার (জন্ম অরুণ কুমার চট্টোপাধ্যায় ; 3 সেপ্টেম্বর 1926 - 24 জ…
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 25.3 (P 20/R 35)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: অল ইন্ডিয়া তৃণমূল কংগ্রেস (সংক্ষেপে তৃণমূল কংগ্রেস বা টিএমসি) হল ভার… | Gold: ৭৭
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 26.4 (P 25/R 27)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को इंग्लिश में Curd कहते है। | Gold: Yogurt
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 28.0 (P 20/R 44)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: নেপাল এবং চীন যৌথভাবে ঘোষণা করেছে যে পৃথিবীর সর্বোচ্চ পর্বতশৃঙ্গ এভার… | Gold: এভারেস্ট
- [bn_in_cfac7d049676421f6c47d14d46a01bbc | bn_in | names | F1 28.0 (P 18/R 64)] Q: বিশ্ব কবির নাম কি? | Pred: রবীন্দ্রনাথ ঠাকুর (৭ মে ১৮৬১ - ৭ আগস্ট ১৯৪১; ২৫ বৈশাখ ১২৬৮ - ২২ শ্রাব… | Gold: রবীন্দ্রনাথ
