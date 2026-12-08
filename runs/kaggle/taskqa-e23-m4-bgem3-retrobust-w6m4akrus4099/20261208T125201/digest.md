# Digest E23_m4_bgem3_retrobust/w6m4akrus4099 — 20261208T053356_E23_m4_bgem3_retrobust_d219fd7f
Giả thuyết: M4a Orthogonal Trajectory #4 (s4099) on Krutrim-2-12B: BGE-M3 Dense-Lexical RRF Exemplar Retrieval + BGE-Reranker-v2-m3 + Doha-Tower dedup + 20% SA-RetRobust training
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00016, "SEED": 4099, "EVAL_DEV_TEST": false} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.45h

**Dev 2B-All (Macro 4-lang): BS-F1 58.77** (`0.5877`) | BS-P 61.66 (`0.6166`) | BS-R 57.19 (`0.5719`) | R-1 32.77 (`0.3277`) | R-L 27.92 (`0.2792`) | METEOR 24.69 (`0.2469`) | BLEU 12.58 (`0.1258`) | Script 99.97% | Words pred/gold: 23.9/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1387 | 58.77 | 61.66 | 57.19

Theo Ngôn ngữ: as (n=157): F1 59.17 [P 61.3/R 58.1, scr 100.0%] | bn (n=1883): F1 57.42 [P 59.5/R 57.0, scr 100.0%] | en (n=1820): F1 60.98 [P 63.7/R 59.2, scr 99.9%] | hi (n=1286): F1 57.53 [P 62.2/R 54.4, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.17 (w=24/28) | bn_bd: 58.17 (w=20/32) | bn_in: 56.64 (w=19/21) | en_bd: 61.62 (w=31/41) | en_qa: 60.62 (w=29/39) | hi_in: 57.53 (w=22/35)
Theo Category (thấp -> cao): animals: 56.7 | sports: 56.8 | cloths: 57.2 | plants: 57.3 | religion: 57.5 | education: 57.5 | immigration: 57.7 | travel: 57.9 | business: 58.4 | language: 58.7 | names: 58.8 | tradition: 59.1 | food_drinks: 59.7 | general: 60.0 | events: 60.2 | weather: 60.4 | geography: 60.5 | literature: 60.9
Theo độ dài Gold (từ): 1-10: 58.29 (n=629) | 11-25: 60.74 (n=1244) | 26-45: 58.26 (n=2053) | 46+: 57.82 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 18.5 (P 13/R 33)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी, लहंगा, चोली, दुपट्टा, सलवार कमीज, सलवार सूट, कुर्ती, पायजामा, … | Gold: साड़ी
- [hi_in_4e7db32a275a55b1648ea0a4ee4e95b6 | hi_in | food_drinks | F1 22.5 (P 29/R 18)] Q: फलों की रानी कौन है? | Pred: केला | Gold: 'मैंगोस्टीन' (Mangosteen) को फलों की रानी कहते हैं।
- [hi_in_ec84ae66f0fd9584f2d5beaccc851c6f | hi_in | sports | F1 22.8 (P 31/R 18)] Q: ओलंपिक स्वर्ण पदक जीतने वाले सबसे कम उम्र के खिलाड़ी कौन थे? | Pred: मार्जोरी गेस्ट्रिंग | Gold: टीम स्पर्धाओं में, ग्रीक जिमनास्ट दिमित्रियोस लाउंड्रास ओलंपिक पदक जी…
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 24.0 (P 25/R 23)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: वैज्ञानिकों ने पृथ्वी पर सबसे पहले उगे पेड़ की पहचान कर ली है. | Gold: ओल्ड त्जिक्को (स्वीडन)
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 25.7 (P 34/R 21)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: राष्ट्रपति द्रौपदी मुर्मू | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_c97e2a5ece5d5e21f10aff0340880c8d | hi_in | food_drinks | F1 26.1 (P 33/R 22)] Q: फल का रानी कौन है? | Pred: केला | Gold: मैंगोस्टीन को फलों की रानी कहा जाता है।
- [hi_in_1478c3a7dd702af94943b166a9f30a5e | hi_in | cloths | F1 26.6 (P 28/R 25)] Q: साड़ी पहनने के कितने अलग अलग तरीके हैं? | Pred: साड़ी पहनने के 80 से अधिक तरीके हैं | Gold: 1 ओपन पल्‍लू साड़ी स्‍टाइल 2 साड़ी ऑन स्‍कर्ट ... 3 साड़ी विद जैकेट .…
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 27.0 (P 21/R 38)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা, কলকাতা নামেও পরিচিত (2001 সাল পর্যন্ত এর সরকারী নাম), হল ভারত… | Gold: ছিল না।
- [en_bd_25ec666ec9c7ac2b5f84b880a6a89483 | en_bd | sports | F1 27.1 (P 26/R 29)] Q: Who hit double century in test debut? | Pred: On 10 December 2019, during the first test of the tour of India in Vi… | Gold: Brendon Kuruppu Jacques Rudolph Kyle Mayers Devon Conway Mathew Sincl…
