# Digest E15_simpo_bc_align/w3s1simpo — 20261205T124152_E15_simpo_bc_align_efcc49e3
Giả thuyết: S4 True On-Policy Length-Filtered SimPO+BC on Qwen3-14B from c4_s1337_neft (acc2): is_train=False prompt match, pure on-policy F1>=0.50, 2 disjoint as pairs, region-aware shaping
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "INIT_ADAPTER": "c4_s1337_neft", "PREF_PROMPTS": 4800, "PREF_K": 5, "LEARNING_RATE": 1.2e-05, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 5.06h

**Dev 2B-All (Macro 4-lang): BS-F1 56.87** (`0.5687`) | BS-P 56.12 (`0.5612`) | BS-R 58.54 (`0.5854`) | R-1 30.22 (`0.3022`) | R-L 23.78 (`0.2378`) | METEOR 24.29 (`0.2429`) | BLEU 10.76 (`0.1076`) | Script 99.96% | Words pred/gold: 36.8/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 5.2531 | 56.87 | 56.12 | 58.54

Theo Ngôn ngữ: as (n=157): F1 56.13 [P 55.4/R 57.6, scr 100.0%] | bn (n=1883): F1 53.97 [P 51.9/R 57.7, scr 99.9%] | en (n=1820): F1 60.87 [P 61.0/R 61.3, scr 99.9%] | hi (n=1286): F1 56.49 [P 56.2/R 57.6, scr 100.0%]
Theo Vùng (lang_region): as_in: 56.13 (w=31/28) | bn_bd: 55.28 (w=33/32) | bn_in: 52.63 (w=31/21) | en_bd: 61.14 (w=40/41) | en_qa: 60.71 (w=40/39) | hi_in: 56.49 (w=39/35)
Theo Category (thấp -> cao): names: 54.5 | immigration: 55.3 | animals: 55.3 | sports: 55.3 | cloths: 56.1 | language: 56.2 | education: 56.2 | religion: 56.5 | travel: 56.7 | plants: 56.8 | tradition: 57.1 | literature: 57.2 | events: 58.4 | business: 58.5 | general: 58.5 | food_drinks: 58.5 | geography: 58.5 | weather: 59.0
Theo độ dài Gold (từ): 1-10: 48.20 (n=629) | 11-25: 57.96 (n=1244) | 26-45: 58.65 (n=2053) | 46+: 58.23 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 14.1 (P 10/R 23)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक जीवों की प्रजातियाँ वन्य जीवन में पाई जाती हैं, जि… | Gold: गाय
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 16.8 (P 13/R 24)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में योगर्ट (या दूध के जमाव) के नाम से जाना जाता है। य… | Gold: Yogurt
- [hi_in_7276b75f51f9c774e057b3d52fc3e5d1 | hi_in | plants | F1 20.4 (P 16/R 29)] Q: भारत का राष्ट्रीय फसल कौन सा है? | Pred: भारत की राष्ट्रीय फसल चावल है। यह भारत में सबसे अधिक उगाई जाने वाली फ… | Gold: चावल
- [hi_in_6311241873685add194b590f2ff5f742 | hi_in | names | F1 20.5 (P 14/R 35)] Q: चांद पर जाने वाली सबसे पहली महिला का नाम क्या था? | Pred: सर विलियम शैडले ने 1960 में एक अंतरिक्ष यात्रा के लिए सबसे पहली महिला… | Gold: कल्पना चावला
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 20.5 (P 16/R 29)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाएं आमतौर पर साड़ी, लुंगी, चोली, कुर्ता, शेरवानी, लहंगा … | Gold: साड़ी
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 22.3 (P 15/R 45)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई और आईसीएसई दोनों ही बोर्ड अच्छे हैं। यदि आपका लक्ष्य किसी विश… | Gold: सीबीएसई
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 22.6 (P 16/R 37)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_ef7e2597197c71fc9f662cef86aaefcb | hi_in | immigration | F1 24.2 (P 21/R 30)] Q: दुबई का 5 साल का वीजा कितने का है? | Pred: 5 साल का दुबई वीज़ा आपको 10,000 अमेरिकी डॉलर (लगभग 7.4 लाख रुपये) की … | Gold: INR 4076.
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 24.5 (P 18/R 40)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: টিএমসি বা তৃণমূল কংগ্রেস (TMC) হল ভারতের পশ্চিমবঙ্গ রাজ্যের একটি রাজন… | Gold: ৭৭
- [bn_in_4a4b8ed886b394c18f6cd58cd4c28870 | bn_in | immigration | F1 24.5 (P 20/R 32)] Q: কয়টি দেশ ভিসা ছাড়া ভারতে যেতে পারে? | Pred: ভারতে ভিসা ছাড়াই প্রবেশের অনুমতি দেওয়া দেশগুলির মধ্যে রয়েছে বাংলাদ… | Gold: 62টি
