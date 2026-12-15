# Digest E20_m3_clean_bridge_lori/dt12-w6m3akru — 20261212T182929_E20_m3_clean_bridge_lori_cdaf8cb7
Giả thuyết: Dev-test reporting for frozen taskqa-e20-m3-clean-bridge-lori-w6m3akrus3407 Dev 58.5924; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00022, "SEED": 3407, "EVAL_DEV_TEST": true, "REFURB_TEACHER_ADAPTER": "w5x3_krutrim2_12b", "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.47h

**Dev 2B-All (Macro 4-lang): BS-F1 58.83** (`0.5883`) | BS-P 61.85 (`0.6185`) | BS-R 57.15 (`0.5715`) | R-1 32.71 (`0.3271`) | R-L 27.94 (`0.2794`) | METEOR 24.57 (`0.2457`) | BLEU 13.14 (`0.1314`) | Script 99.95% | Words pred/gold: 23.9/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1319 | 58.83 | 61.85 | 57.15

Theo Ngôn ngữ: as (n=157): F1 59.51 [P 62.0/R 58.0, scr 100.0%] | bn (n=1883): F1 57.18 [P 59.2/R 56.8, scr 99.9%] | en (n=1820): F1 61.55 [P 64.2/R 59.9, scr 99.8%] | hi (n=1286): F1 57.11 [P 62.0/R 53.9, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.51 (w=23/28) | bn_bd: 58.05 (w=20/32) | bn_in: 56.28 (w=19/21) | en_bd: 61.98 (w=31/41) | en_qa: 61.30 (w=30/39) | hi_in: 57.11 (w=21/35)
Theo Category (thấp -> cao): animals: 56.6 | cloths: 57.0 | travel: 57.0 | immigration: 57.3 | sports: 57.6 | language: 57.9 | plants: 58.0 | religion: 58.0 | names: 58.1 | education: 58.2 | tradition: 58.7 | business: 58.7 | events: 59.9 | general: 59.9 | food_drinks: 60.1 | weather: 60.4 | literature: 60.5 | geography: 60.9
Theo độ dài Gold (từ): 1-10: 57.54 (n=629) | 11-25: 60.20 (n=1244) | 26-45: 59.02 (n=2053) | 46+: 57.55 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 14.9 (P 11/R 24)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक पाए जाने वाले जानवर गौर, हाथी, बाघ, सांभर, चीतल, न… | Gold: गाय
- [hi_in_daa483ae9a4ce5f50c4b2cc30b1a5646 | hi_in | geography | F1 19.8 (P 24/R 17)] Q: भारत की सबसे पुरानी राजधानी कौन सी है? | Pred: कलकत्ता | Gold: ब्रिटिश राज के दौरान, 1911 तक, कलकत्ता भारत की राजधानी थी।
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_90367d384b214a0cc987a7b7efdaf202 | hi_in | events | F1 24.0 (P 38/R 18)] Q: भारत का सबसे बड़ा हस्तशिल्प मेला कौन सा है? | Pred: दिल्ली हाट | Gold: सूरजकुंड मेला अद्वितीय है क्योंकि यह भारत के हस्तशिल्प, हथकरघा और सां…
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 24.1 (P 31/R 20)] Q: बॉक्सिंग का राजा कौन है? | Pred: माइक टायसन | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 24.3 (P 23/R 26)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में दही (yogurt) कहते हैं। | Gold: Yogurt
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.0 (P 18/R 39)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: भारत में सबसे ज्यादा शाकाहारी राज्यों की बात करें तो इसमें पहला नंबर … | Gold: गुजरात
- [bn_in_e756fe3108afd9c6a98da14b3c4a4569 | bn_in | immigration | F1 25.1 (P 20/R 35)] Q: ভিসার মেয়াদ বাড়াতে কতদিন লাগে? | Pred: আপনি যদি মার্কিন যুক্তরাষ্ট্রে আপনার ভিসার মেয়াদ বাড়াতে চান, তাহলে … | Gold: 8 সপ্তাহ
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
