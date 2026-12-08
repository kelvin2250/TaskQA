# Digest E18_cultura_mbr_v2/w6m1bmin314bmbr — 20261207T202630_E18_cultura_mbr_v2_10f9de12
Giả thuyết: M1b Matched Control vs W5-M2 (59.81) on Ministral-3-14B (13.5B): isolates pure CULTURA-MBR v2 gain (Dynamic Horizon + 4-lang MV-MBR + short-complete Hybrid RRF exemplars)
Overrides: {"MODEL_NAME": "mistralai/Ministral-3-14B-Instruct-2512-BF16", "MODEL_HINT": "ministral3-14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "w5x2_ministral3_14b", "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 5}} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 59.84** (`0.5984`) | BS-P 62.21 (`0.6221`) | BS-R 58.57 (`0.5857`) | R-1 34.36 (`0.3436`) | R-L 28.93 (`0.2893`) | METEOR 26.19 (`0.2619`) | BLEU 14.05 (`0.1405`) | Script 99.99% | Words pred/gold: 26.3/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.84 | 62.21 | 58.57

Theo Ngôn ngữ: as (n=157): F1 61.46 [P 63.3/R 60.4, scr 100.0%] | bn (n=1883): F1 57.87 [P 59.4/R 57.8, scr 100.0%] | en (n=1820): F1 61.58 [P 63.6/R 60.4, scr 99.9%] | hi (n=1286): F1 58.47 [P 62.6/R 55.7, scr 100.0%]
Theo Vùng (lang_region): as_in: 61.46 (w=24/28) | bn_bd: 58.89 (w=22/32) | bn_in: 56.82 (w=20/21) | en_bd: 62.15 (w=33/41) | en_qa: 61.27 (w=33/39) | hi_in: 58.47 (w=25/35)
Theo Category (thấp -> cao): religion: 57.3 | immigration: 57.5 | sports: 57.8 | animals: 58.2 | cloths: 58.4 | language: 58.6 | travel: 58.6 | education: 58.7 | plants: 58.7 | names: 59.6 | business: 59.8 | tradition: 59.9 | food_drinks: 60.0 | general: 60.1 | geography: 61.0 | events: 61.4 | weather: 61.5 | literature: 61.6
Theo độ dài Gold (từ): 1-10: 58.21 (n=629) | 11-25: 61.07 (n=1244) | 26-45: 59.28 (n=2053) | 46+: 58.69 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.5 (P 33/R 18)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: सावित्रीबाई फुले | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.8 (P 23/R 30)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक कपड़े साड़ी और सलवार सूट हैं। | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.9 (P 21/R 33)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: भारत में सबसे ज्यादा शाकाहारी लोग राजस्थान में रहते हैं. | Gold: गुजरात
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 27.0 (P 21/R 38)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা, কলকাতা নামেও পরিচিত (2001 সাল পর্যন্ত এর সরকারী নাম), হল ভারত… | Gold: ছিল না।
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 27.3 (P 25/R 30)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा बकरियां पाई जाती हैं। | Gold: गाय
- [hi_in_3f51941b0d8d8c6522302b4f3ddd7a2f | hi_in | names | F1 27.5 (P 31/R 25)] Q: भारत की सबसे प्रसिद्ध महिला कौन है? | Pred: मैरी कॉम | Gold: भारत की पहली महिला प्रधान मंत्री इंदिरा गांधी देश की सबसे लोकप्रिय मह…
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 28.0 (P 20/R 44)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: নেপাল এবং চীন যৌথভাবে ঘোষণা করেছে যে পৃথিবীর সর্বোচ্চ পর্বতশৃঙ্গ এভার… | Gold: এভারেস্ট
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 28.2 (P 37/R 23)] Q: दलित राष्ट्रपति कौन है? | Pred: राम नाथ कोविंद | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_0d6da509cec6d048758fad3ce3e6579a | hi_in | names | F1 28.4 (P 54/R 19)] Q: शाहरुख खान का सबसे बड़ा बच्चा कौन है? | Pred: आर्यन खान | Gold: शाहरुख खान के छोटे बेटे अबराम खान 8 साल के हो गए हैं। अबराम का जन्म 2…
- [en_qa_cf2c8f90b19389d9463b4021efdaabe7 | en_qa | general | F1 28.6 (P 25/R 33)] Q: Where to renew an Indian passport in Qatar? | Pred: You can apply for renewal of your passport up to three years after it… | Gold: Embassy of India, Doha.
