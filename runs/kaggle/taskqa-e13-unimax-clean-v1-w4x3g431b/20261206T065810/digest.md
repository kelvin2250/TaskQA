# Digest E13_unimax_clean_v1/w4x3g431b — 20261205T221353_E13_unimax_clean_v1_941b23f9
Giả thuyết: S8a Standalone Non-Qwen Contender #1: Google Gemma-4-31B-IT (30.7B dense, 140+ langs, 262k SentencePiece vocab) + winning E13_unimax_clean_v1 + NEFTune s1337 under Engine v2.3
Overrides: {"MODEL_NAME": "google/gemma-4-31B-it", "MODEL_HINT": "gemma-4-31b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00012, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 3.55h

**Dev 2B-All (Macro 4-lang): BS-F1 59.34** (`0.5934`) | BS-P 62.62 (`0.6262`) | BS-R 57.42 (`0.5742`) | R-1 33.32 (`0.3332`) | R-L 28.18 (`0.2818`) | METEOR 24.60 (`0.2460`) | BLEU 12.68 (`0.1268`) | Script 99.97% | Words pred/gold: 22.9/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.7698 | 59.34 | 62.62 | 57.42

Theo Ngôn ngữ: as (n=157): F1 60.21 [P 63.1/R 58.3, scr 100.0%] | bn (n=1883): F1 57.46 [P 59.6/R 57.1, scr 100.0%] | en (n=1820): F1 61.62 [P 64.8/R 59.5, scr 99.9%] | hi (n=1286): F1 58.06 [P 62.9/R 54.8, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.21 (w=22/28) | bn_bd: 58.32 (w=20/32) | bn_in: 56.59 (w=18/21) | en_bd: 61.56 (w=29/41) | en_qa: 61.65 (w=28/39) | hi_in: 58.06 (w=21/35)
Theo Category (thấp -> cao): immigration: 56.7 | cloths: 57.4 | animals: 57.6 | plants: 57.7 | sports: 58.0 | education: 58.1 | religion: 58.2 | language: 58.4 | names: 58.5 | travel: 58.9 | tradition: 58.9 | business: 59.4 | food_drinks: 59.8 | literature: 60.1 | general: 60.8 | geography: 61.2 | weather: 61.2 | events: 61.5
Theo độ dài Gold (từ): 1-10: 57.30 (n=629) | 11-25: 61.26 (n=1244) | 26-45: 59.21 (n=2053) | 46+: 57.92 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 17.0 (P 12/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक पाए जाने वाले जीव हैं- चींटी, मधुमक्खी, तितली, मकड… | Gold: गाय
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 24.8 (P 26/R 24)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: 2024 में विश्व शतरंज चैंपियनशिप का आयोजन भारत के चेन्नई में होगा। | Gold: डिंग लिरेन
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 25.0 (P 19/R 35)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: সর্বভারতীয় তৃণমূল কংগ্রেস (সংক্ষেপে: তৃণমূল কংগ্রেস বা টিএমসি) ভারতে… | Gold: ৭৭
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.4 (P 18/R 46)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी, सलवार कमीज और लहंगा चोली भारत में महिलाओं के लिए सबसे लोकप्रिय… | Gold: साड़ी
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 26.1 (P 25/R 27)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहते हैं। | Gold: Yogurt
- [en_bd_15b268a35edb5a4ba7796747d602e60f | en_bd | religion | F1 27.1 (P 28/R 26)] Q: Which city has the most Muslims? | Pred: Jakarta, Indonesia. | Gold: Dearborn has the largest Muslim population in the United States per c…
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 27.3 (P 35/R 22)] Q: दलित राष्ट्रपति कौन है? | Pred: राम नाथ कोविन्द | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_aaf9bef28f2ac8e076ab448260578a09 | hi_in | sports | F1 27.8 (P 32/R 25)] Q: दुनिया का सबसे अच्छा बैडमिंटन खिलाड़ी कौन है? | Pred: विक्टर एक्सलसन | Gold: बैडमिंटन में भारत की पहली ओलंपिक पदक विजेता साइना नेहवाल ने विश्व बैड…
- [hi_in_1478c3a7dd702af94943b166a9f30a5e | hi_in | cloths | F1 28.1 (P 32/R 25)] Q: साड़ी पहनने के कितने अलग अलग तरीके हैं? | Pred: साड़ी पहनने के 10 तरीके | Gold: 1 ओपन पल्‍लू साड़ी स्‍टाइल 2 साड़ी ऑन स्‍कर्ट ... 3 साड़ी विद जैकेट .…
