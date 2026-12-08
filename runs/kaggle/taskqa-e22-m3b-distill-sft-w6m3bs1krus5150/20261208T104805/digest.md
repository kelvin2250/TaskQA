# Digest E22_m3b_distill_sft/w6m3bs1krus5150 — 20261208T033118_E22_m3b_distill_sft_4464b3b3
Giả thuyết: Track B (M3b-S1) 5th Orthogonal Trajectory (s5150) on Krutrim-2-12B (12.25B): SFT on train_distill_31b.jsonl (0% holdout leakage) for Track B 5-way Rank-160 Iso-C vs Track A 4-way Rank-128 Iso-C
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "DISTILL_TRAIN_FILE": "train_distill_31b.jsonl", "LEARNING_RATE": 0.00016, "SEED": 5150, "EVAL_DEV_TEST": false} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.40h

**Dev 2B-All (Macro 4-lang): BS-F1 58.61** (`0.5861`) | BS-P 61.70 (`0.6170`) | BS-R 56.84 (`0.5684`) | R-1 32.44 (`0.3244`) | R-L 27.57 (`0.2757`) | METEOR 24.06 (`0.2406`) | BLEU 12.07 (`0.1207`) | Script 99.95% | Words pred/gold: 23.7/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1534 | 58.61 | 61.70 | 56.84

Theo Ngôn ngữ: as (n=157): F1 58.97 [P 61.6/R 57.4, scr 100.0%] | bn (n=1883): F1 57.23 [P 59.5/R 56.7, scr 99.9%] | en (n=1820): F1 60.98 [P 63.6/R 59.3, scr 99.8%] | hi (n=1286): F1 57.27 [P 62.2/R 54.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 58.97 (w=22/28) | bn_bd: 58.37 (w=20/32) | bn_in: 56.05 (w=19/21) | en_bd: 61.43 (w=32/41) | en_qa: 60.72 (w=30/39) | hi_in: 57.27 (w=21/35)
Theo Category (thấp -> cao): immigration: 56.6 | religion: 57.1 | animals: 57.2 | plants: 57.2 | cloths: 57.4 | sports: 57.5 | travel: 57.7 | education: 57.9 | language: 57.9 | business: 58.1 | tradition: 58.6 | names: 58.9 | general: 59.5 | food_drinks: 59.7 | weather: 60.2 | events: 60.3 | literature: 60.3 | geography: 61.1
Theo độ dài Gold (từ): 1-10: 58.20 (n=629) | 11-25: 60.69 (n=1244) | 26-45: 58.16 (n=2053) | 46+: 57.49 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 19.6 (P 16/R 24)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जीवों में से एक है गौर या भारतीय ब… | Gold: गाय
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 20.6 (P 17/R 27)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक पोशाक साड़ी है, हालांकि शहरी क्षेत्र… | Gold: साड़ी
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.4 (P 23/R 28)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहा जाता है। | Gold: Yogurt
- [hi_in_16748695a975f0f36dab87a8ef690d32 | hi_in | sports | F1 25.5 (P 29/R 23)] Q: वर्ल्ड नंबर 1 शतरंज खिलाड़ी कौन है? | Pred: अर्जुन एरिगासी | Gold: भारतीय ग्रैंडमास्टर आर प्रज्ञानानंदा ने नॉर्वे शतरंज टूर्नामेंट में व…
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.8 (P 20/R 36)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार सृजनकर्ता है, जो देश की कुल का… | Gold: चीनी उद्योग
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 26.0 (P 18/R 48)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई (CBSE) बोर्ड भारत में सबसे लोकप्रिय और व्यापक रूप से मान्यता … | Gold: सीबीएसई
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 27.0 (P 21/R 38)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা, কলকাতা নামেও পরিচিত (2001 সাল পর্যন্ত এর সরকারী নাম), হল ভারত… | Gold: ছিল না।
