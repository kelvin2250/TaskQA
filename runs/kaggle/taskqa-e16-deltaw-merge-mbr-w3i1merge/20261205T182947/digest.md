# Digest E16_deltaw_merge_mbr/w3i1merge — 20261205T073644_E16_deltaw_merge_mbr_87180f77
Giả thuyết: S1+S2 Single-Kernel Merge Sweep on Qwen3-14B (acc6): evaluates skip-free c4_clean, Linear([0.32,0.68]), SLERP([0.28,0.72]), and NormKnOTS([0.35,0.65]) on Dev and packages dev_test for winner
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "DECODE_MODE": "greedy", "MERGE_SWEEP_SPECS": [{"name": "c4_clean", "adapters": ["c4_s1337_neft"], "method": "linear", "weights": [1.0], "norm_preserve": false}, {"name": "linear_32_68", "adapters": ["c1_s42_base", "c4_s1337_neft"], "method": "linear", "weights": [0.32, 0.68], "norm_preserve": true}, {"name": "slerp_28_72", "adapters": ["c1_s42_base", "c4_s1337_neft"], "method": "slerp", "weights": [0.28, 0.72], "norm_preserve": true}, {"name": "norm_knots_35_65", "adapters": ["c1_s42_base", "c4_s1337_neft"], "method": "knots_ties", "weights": [0.35, 0.65], "density": 0.65, "norm_preserve": true}]} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 57.92** (`0.5792`) | BS-P 60.86 (`0.6086`) | BS-R 56.15 (`0.5615`) | R-1 31.27 (`0.3127`) | R-L 26.32 (`0.2632`) | METEOR 22.82 (`0.2282`) | BLEU 11.33 (`0.1133`) | Script 99.97% | Words pred/gold: 24.6/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 57.92 | 60.86 | 56.15

Theo Ngôn ngữ: as (n=157): F1 57.88 [P 60.8/R 55.8, scr 100.0%] | bn (n=1883): F1 56.39 [P 58.4/R 55.8, scr 100.0%] | en (n=1820): F1 61.16 [P 63.5/R 59.7, scr 99.9%] | hi (n=1286): F1 56.27 [P 60.6/R 53.3, scr 100.0%]
Theo Vùng (lang_region): as_in: 57.88 (w=21/28) | bn_bd: 57.05 (w=20/32) | bn_in: 55.70 (w=19/21) | en_bd: 61.52 (w=32/41) | en_qa: 60.96 (w=31/39) | hi_in: 56.27 (w=22/35)
Theo Category (thấp -> cao): immigration: 55.5 | language: 55.7 | sports: 55.9 | cloths: 56.0 | education: 56.2 | plants: 56.7 | religion: 57.0 | animals: 57.2 | names: 57.9 | tradition: 57.9 | travel: 58.0 | business: 58.9 | weather: 59.3 | food_drinks: 59.4 | events: 59.5 | general: 59.9 | literature: 60.0 | geography: 60.2
Theo độ dài Gold (từ): 1-10: 57.21 (n=629) | 11-25: 59.60 (n=1244) | 26-45: 58.05 (n=2053) | 46+: 57.08 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 18.5 (P 14/R 26)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: सलवार एवं कुर्ती : जिस तरह पुरुष कुर्ता और पायजामा पहनते हैं उसी तरह … | Gold: साड़ी
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 21.0 (P 30/R 16)] Q: दलित राष्ट्रपति कौन है? | Pred: द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 22.8 (P 21/R 25)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक जीवों की प्रजातियाँ वन्य जीवों की हैं। | Gold: गाय
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_9d5b0b4d3eca1306da410c596429e9c9 | hi_in | tradition | F1 24.3 (P 18/R 37)] Q: निम्नलिखित में से कौन एक लोकप्रिय नवरात्रि लोक नृत्य है? | Pred: नवरात्रि के दौरान, लोग अपने पसंदीदा लोक नृत्यों का आनंद लेते हैं। इनम… | Gold: गरबा
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 24.7 (P 17/R 45)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई बोर्ड के छात्रों को अधिक संख्या में विदेशी रुझान प्राप्त होते… | Gold: सीबीएसई
- [hi_in_76db765e5c6ad95ad54172831ebef584 | hi_in | sports | F1 25.0 (P 22/R 28)] Q: कबड्डी में बोनस किंग कौन है? | Pred: कबड्डी में बोनस किंग उस खिलाड़ी को कहा जाता है, जो अपने टीम के साथ एक… | Gold: बोनस किंग असलम इनामदार
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
