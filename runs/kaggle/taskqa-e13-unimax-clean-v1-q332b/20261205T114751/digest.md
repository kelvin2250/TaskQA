# Digest E13_unimax_clean_v1/q332b — 20261205T000138_E13_unimax_clean_v1_b29577ee
Giả thuyết: H1e Heavyweight Flagship Qwen3-32B BF16 (61GB trên 96GB RTX PRO 6000, non-thinking) + UniMax-32B Fast Clean PAA (~2.5h)
Overrides: {"MODEL_NAME": "Qwen/Qwen3-32B", "MODEL_HINT": "32b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00014, "EXEMPLAR_DROPOUT": 0.5, "SLICE_WEIGHTS": {"as_in": 3.0, "hi_in": 1.0, "bn_in": 0.8, "bn_bd": 0.7, "en_bd": 0.85, "en_qa": 0.7}} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 3.45h

**Dev 2B-All (Macro 4-lang): BS-F1 55.21** (`0.5521`) | BS-P 57.98 (`0.5798`) | BS-R 53.59 (`0.5359`) | R-1 26.91 (`0.2691`) | R-L 21.85 (`0.2185`) | METEOR 18.61 (`0.1861`) | BLEU 5.59 (`0.0559`) | Script 99.91% | Words pred/gold: 27.2/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 0.7736 | 55.21 | 57.98 | 53.59

Theo Ngôn ngữ: as (n=157): F1 54.61 [P 57.7/R 52.6, scr 100.0%] | bn (n=1883): F1 53.44 [P 54.6/R 53.6, scr 100.0%] | en (n=1820): F1 57.71 [P 60.4/R 55.9, scr 99.9%] | hi (n=1286): F1 55.10 [P 59.2/R 52.3, scr 99.8%]
Theo Vùng (lang_region): as_in: 54.61 (w=24/28) | bn_bd: 54.20 (w=26/32) | bn_in: 52.66 (w=24/21) | en_bd: 58.20 (w=32/41) | en_qa: 57.44 (w=30/39) | hi_in: 55.10 (w=27/35)
Theo Category (thấp -> cao): immigration: 52.2 | sports: 53.9 | animals: 54.1 | language: 54.5 | cloths: 54.5 | religion: 54.6 | education: 54.7 | names: 54.7 | tradition: 55.4 | plants: 55.4 | business: 55.7 | travel: 55.8 | food_drinks: 55.9 | events: 56.1 | general: 56.2 | weather: 56.5 | literature: 56.7 | geography: 58.2
Theo độ dài Gold (từ): 1-10: 54.74 (n=629) | 11-25: 56.52 (n=1244) | 26-45: 55.24 (n=2053) | 46+: 54.87 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 14.9 (P 10/R 29)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक कपड़े शाल, साड़ी, लहंगा, चोली, बन्ध्… | Gold: साड़ी
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 20.9 (P 15/R 33)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: भारत में चार प्रमुख बोर्ड हैं - CBSE, ICSE, NIOS और IB. | Gold: सीबीएसई
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 22.6 (P 19/R 28)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: भारत में शाकाहारी आबादी का सबसे ऊँचा प्रतिशत उत्तर प्रदेश में है। | Gold: गुजरात
- [hi_in_fe546d4fa190ec02eff087f861e944d4 | hi_in | food_drinks | F1 23.2 (P 21/R 27)] Q: इंडिया की नेशनल ड्रिंक कौन सी है? | Pred: भारत के लिए आधिकारिक रूप से कोई राष्ट्रीय पेय नहीं है। | Gold: चाय
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_ef7e2597197c71fc9f662cef86aaefcb | hi_in | immigration | F1 24.3 (P 21/R 29)] Q: दुबई का 5 साल का वीजा कितने का है? | Pred: दुबई में 5 साल का वीज़ा आवश्यक दस्तावेज़ और अन्य शर्तों के आधार पर भि… | Gold: INR 4076.
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 24.9 (P 20/R 33)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: ট্রাফিক ম্যানেজমেন্ট সিস্টেম (TMS) হল একটি সফ্টওয়্যার সিস্টেম যা আপন… | Gold: ৭৭
- [hi_in_204af4fa85f25fb58dc908d2993e949d | hi_in | tradition | F1 25.1 (P 22/R 30)] Q: नवरात्रि में कौन सा नृत्य किया जाता है? | Pred: देशभर में नवरात्रि के दौरान बड़ी संख्या में लोग आयोजित धार्मिक और सां… | Gold: गरबा
- [hi_in_6d630cba8cab3ff28d80cbcb645fa7c6 | hi_in | names | F1 25.5 (P 19/R 39)] Q: राष्ट्रीय सुरक्षा समिति का सलाहकार कौन है? | Pred: राष्ट्रीय सुरक्षा सलाहकार भारतीय संघ के एक उच्च पदस्थ और गुप्त सलाहका… | Gold: अजीत डोभाल
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.9 (P 24/R 29)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेज़ी में 'योगर्ट' कहते हैं। | Gold: Yogurt
