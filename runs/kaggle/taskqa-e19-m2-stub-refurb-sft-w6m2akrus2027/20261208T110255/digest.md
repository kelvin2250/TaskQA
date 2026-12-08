# Digest E19_m2_stub_refurb_sft/w6m2akrus2027 — 20261208T034646_E19_m2_stub_refurb_sft_0f4de95a
Giả thuyết: M2a Orthogonal Trajectory #2 (s2027) on Krutrim-2-12B: Fact-Locked Stub Refurbishment (Layer-9 BS-R>=0.90 + digit lock) + Short-Complete Exemplars + Hybrid Word/Char RRF + Adaptive Budget
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "REFURB_TEACHER_ADAPTER": "w5x3_krutrim2_12b", "LEARNING_RATE": 0.00016, "SEED": 2027, "EVAL_DEV_TEST": false} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.53h

**Dev 2B-All (Macro 4-lang): BS-F1 58.45** (`0.5845`) | BS-P 61.38 (`0.6138`) | BS-R 56.85 (`0.5685`) | R-1 32.41 (`0.3241`) | R-L 27.47 (`0.2747`) | METEOR 24.14 (`0.2414`) | BLEU 11.91 (`0.1191`) | Script 99.96% | Words pred/gold: 23.8/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1565 | 58.45 | 61.38 | 56.85

Theo Ngôn ngữ: as (n=157): F1 58.39 [P 60.5/R 57.3, scr 100.0%] | bn (n=1883): F1 57.08 [P 59.4/R 56.5, scr 100.0%] | en (n=1820): F1 60.95 [P 63.5/R 59.3, scr 99.8%] | hi (n=1286): F1 57.39 [P 62.0/R 54.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 58.39 (w=24/28) | bn_bd: 58.14 (w=20/32) | bn_in: 55.99 (w=18/21) | en_bd: 61.18 (w=32/41) | en_qa: 60.83 (w=30/39) | hi_in: 57.39 (w=22/35)
Theo Category (thấp -> cao): immigration: 56.7 | animals: 57.1 | religion: 57.1 | travel: 57.2 | language: 57.3 | sports: 57.4 | plants: 57.6 | education: 57.7 | cloths: 58.1 | tradition: 58.1 | names: 58.5 | business: 58.8 | general: 59.4 | food_drinks: 59.8 | events: 60.3 | weather: 60.3 | geography: 60.5 | literature: 60.5
Theo độ dài Gold (từ): 1-10: 57.52 (n=629) | 11-25: 60.63 (n=1244) | 26-45: 58.45 (n=2053) | 46+: 57.20 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 16.5 (P 12/R 25)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में यूनानी शब्द "मथो" से लिया गया है, जिसका अर्थ है "… | Gold: Yogurt
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 18.5 (P 14/R 26)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: सलवार एवं कुर्ती : जिस तरह पुरुष कुर्ता और पायजामा पहनते हैं उसी तरह … | Gold: साड़ी
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 21.7 (P 18/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवरों में से एक गैंडा है। | Gold: गाय
- [hi_in_4e7db32a275a55b1648ea0a4ee4e95b6 | hi_in | food_drinks | F1 22.5 (P 29/R 18)] Q: फलों की रानी कौन है? | Pred: केला | Gold: 'मैंगोस्टीन' (Mangosteen) को फलों की रानी कहते हैं।
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 26.0 (P 20/R 36)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार सृजक है, जो देश की कुल कार्यबल… | Gold: चीनी उद्योग
- [hi_in_0608fdcef043bfa370889e0ce6b77042 | hi_in | business | F1 26.2 (P 31/R 23)] Q: भारत में सबसे ज्यादा कमाई करने वाला मूवी कौन सा है? | Pred: दंगल (2016) | Gold: 'बाहुबली 2 द कंक्लूजन' साल 2022 में आई 'केजीएफ चैप्टर 2' ने 859.7 करो…
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 26.5 (P 19/R 44)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई (केंद्रीय माध्यमिक शिक्षा बोर्ड) भारत में सबसे लोकप्रिय और व्… | Gold: सीबीएसई
