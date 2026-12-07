# Digest E13_unimax_clean_v1/w4x6sarvamm24b — 20261205T211207_E13_unimax_clean_v1_44163143
Giả thuyết: S8c Standalone Non-Qwen Contender #3: Sarvam-M-24B Dense Mistral Indic Specialist (23.6B MistralForCausalLM post-trained on hi/bn/as/en, fix_mistral_regex=True, 100% native CUDA SDPA, ~4.5h) + winning E13_unimax_clean_v1 + NEFTune s1337 under Engine v2.3
Overrides: {"MODEL_NAME": "sarvamai/sarvam-m", "MODEL_HINT": "sarvam-m", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00015, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 2.30h

**Dev 2B-All (Macro 4-lang): BS-F1 58.69** (`0.5869`) | BS-P 61.27 (`0.6127`) | BS-R 57.33 (`0.5733`) | R-1 32.57 (`0.3257`) | R-L 27.68 (`0.2768`) | METEOR 24.58 (`0.2458`) | BLEU 13.11 (`0.1311`) | Script 99.97% | Words pred/gold: 25.2/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.3696 | 58.69 | 61.27 | 57.33

Theo Ngôn ngữ: as (n=157): F1 59.41 [P 61.2/R 58.6, scr 100.0%] | bn (n=1883): F1 56.70 [P 58.5/R 56.5, scr 100.0%] | en (n=1820): F1 61.29 [P 63.6/R 59.8, scr 99.9%] | hi (n=1286): F1 57.34 [P 61.7/R 54.4, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.41 (w=26/28) | bn_bd: 57.21 (w=22/32) | bn_in: 56.18 (w=19/21) | en_bd: 61.10 (w=32/41) | en_qa: 61.40 (w=32/39) | hi_in: 57.34 (w=23/35)
Theo Category (thấp -> cao): immigration: 55.4 | animals: 56.8 | plants: 56.9 | religion: 56.9 | cloths: 57.1 | education: 57.2 | travel: 57.3 | language: 57.4 | tradition: 57.6 | sports: 58.1 | names: 58.9 | food_drinks: 59.7 | events: 59.8 | business: 59.9 | geography: 59.9 | general: 60.4 | weather: 60.5 | literature: 60.7
Theo độ dài Gold (từ): 1-10: 57.62 (n=629) | 11-25: 59.97 (n=1244) | 26-45: 58.57 (n=2053) | 46+: 57.61 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [bn_in_2d96030e238d4b6428836d52e90c231e | bn_in | events | F1 20.5 (P 14/R 38)] Q: পশ্চিমবঙ্গের বিজেপি বিধায়ক সংখ্যা কত? | Pred: পশ্চিমবঙ্গের রাজনৈতিক দলগুলি হল ভারতীয় জাতীয় কংগ্রেস, ভারতীয় জনতা … | Gold: ৭৭
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 20.9 (P 17/R 29)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का इंग्लिश शब्द है 'yogurt'। | Gold: Yogurt
- [bn_in_e756fe3108afd9c6a98da14b3c4a4569 | bn_in | immigration | F1 21.4 (P 17/R 29)] Q: ভিসার মেয়াদ বাড়াতে কতদিন লাগে? | Pred: আপনি আপনার ভিসা মেয়াদ শেষ হওয়ার আগে আপনার ভিসার মেয়াদ বাড়াতে আবেদ… | Gold: 8 সপ্তাহ
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 24.7 (P 19/R 34)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: सलवार कमीज, साड़ी, लहंगा चोली और अनारकली सूट | Gold: साड़ी
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 24.8 (P 23/R 28)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाई जाने वाली प्रजाति मछली है। | Gold: गाय
- [en_qa_98181d6c8737dcf5af4315b869bb2647 | en_qa | general | F1 25.5 (P 23/R 30)] Q: Who has the most petrol stations in the world? | Pred: As of 2023, the largest fueling station network in the world is opera… | Gold: , China
- [hi_in_12c23233ce43603a5316338858d8f952 | hi_in | names | F1 25.6 (P 30/R 22)] Q: उपराष्ट्रपति सुरक्षा सलाहकार कौन है? | Pred: अजीत डोवाल | Gold: 2021-09-06 को पुनःप्राप्त । ^ "आईएफएस अधिकारी आलोक प्रसाद को उप एनएसए…
- [hi_in_45dd651b2ad4ab823d30161fbe32b2d4 | hi_in | names | F1 26.4 (P 25/R 27)] Q: बॉक्सिंग का किंग कौन है? | Pred: विश्व के नंबर वन मुक्केबाज वियेटनाम के ले थान तोंग हैं। | Gold: Muhammad Ali
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 26.6 (P 32/R 23)] Q: दलित राष्ट्रपति कौन है? | Pred: रामू कृष्ण मिश्र | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 26.9 (P 17/R 62)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: এভারেস্ট পর্বত বা মাউন্ট এভারেস্ট (ইংরেজি: Mount Everest), যা নেপালে … | Gold: এভারেস্ট
