# Digest E13_unimax_clean_v1/w3t3janus — 20261205T102631_E13_unimax_clean_v1_b4852a2a
Giả thuyết: S5 Janus Match-Tagged Exemplars ([HIGH MATCH] vs [STYLE-ONLY]) + Adaptive Factoid Budget SFT on Qwen3-14B s2027 (acc4)
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.0002, "SEED": 2027, "TAG_EXEMPLAR_MATCH": true, "ADAPTIVE_BUDGET": true} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 2.81h

**Dev 2B-All (Macro 4-lang): BS-F1 57.84** (`0.5784`) | BS-P 61.03 (`0.6103`) | BS-R 55.92 (`0.5592`) | R-1 30.86 (`0.3086`) | R-L 26.24 (`0.2624`) | METEOR 22.30 (`0.2230`) | BLEU 10.39 (`0.1039`) | Script 99.95% | Words pred/gold: 23.1/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 0.7154 | 57.84 | 61.03 | 55.92

Theo Ngôn ngữ: as (n=157): F1 57.83 [P 60.7/R 56.1, scr 100.0%] | bn (n=1883): F1 56.35 [P 58.9/R 55.4, scr 100.0%] | en (n=1820): F1 60.88 [P 63.8/R 58.9, scr 99.9%] | hi (n=1286): F1 56.29 [P 60.8/R 53.2, scr 99.9%]
Theo Vùng (lang_region): as_in: 57.83 (w=21/28) | bn_bd: 57.17 (w=19/32) | bn_in: 55.50 (w=18/21) | en_bd: 61.38 (w=30/41) | en_qa: 60.60 (w=29/39) | hi_in: 56.29 (w=22/35)
Theo Category (thấp -> cao): immigration: 54.7 | language: 55.3 | sports: 56.1 | education: 56.2 | cloths: 56.6 | animals: 56.7 | plants: 57.0 | religion: 57.2 | names: 57.6 | travel: 57.6 | tradition: 57.9 | business: 58.6 | food_drinks: 59.2 | weather: 59.5 | geography: 59.6 | general: 59.6 | events: 60.0 | literature: 60.6
Theo độ dài Gold (từ): 1-10: 57.09 (n=629) | 11-25: 59.96 (n=1244) | 26-45: 57.75 (n=2053) | 46+: 56.81 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_dfd54a002393daaa68e72b2cc27de50a | hi_in | names | F1 22.8 (P 21/R 25)] Q: भारत में पहला राष्ट्रीय सुरक्षा सलाहकार कौन है? | Pred: राष्ट्रीय सुरक्षा सलाहकार के पद पर अपनी नियुक्ति 1976 में लाभों के बा… | Gold: ब्रजेश मिश्रा
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_3f51941b0d8d8c6522302b4f3ddd7a2f | hi_in | names | F1 23.8 (P 23/R 24)] Q: भारत की सबसे प्रसिद्ध महिला कौन है? | Pred: सरोजिनी नाइडू | Gold: भारत की पहली महिला प्रधान मंत्री इंदिरा गांधी देश की सबसे लोकप्रिय मह…
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 24.3 (P 16/R 47)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई बोर्ड के अंतर्गत शिक्षा प्रदान करने वाले स्कूलों में छात्रों … | Gold: सीबीएसई
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [bn_in_61768d07efc31123682d6e3983908669 | bn_in | immigration | F1 26.3 (P 23/R 30)] Q: বিয়ের কতদিন পর গ্রীন কার্ড পাওয়া যায়? | Pred: আপনি যদি আপনার স্বামী/স্ত্রীর সাথে বিয়ে করেন, তবে আপনি একটি গ্রীন কা… | Gold: 9.3 মাস
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 26.8 (P 24/R 30)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा गैंडा पाए जाते हैं। | Gold: गाय
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 27.3 (P 35/R 22)] Q: दलित राष्ट्रपति कौन है? | Pred: राम नाथ कोविन्द | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 27.8 (P 21/R 42)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी भारत में पहने जाने वाले सबसे प्रमुख कपड़ों में से एक है। | Gold: साड़ी
