# Digest E22_m3b_distill_sft/dt11-w6m3bs1k — 20261212T192812_E22_m3b_distill_sft_cb20cb68
Giả thuyết: Dev-test reporting for frozen taskqa-e22-m3b-distill-sft-w6m3bs1krus5150 Dev 58.6095; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "DISTILL_TRAIN_FILE": "train_distill_31b.jsonl", "LEARNING_RATE": 0.00016, "SEED": 5150, "EVAL_DEV_TEST": true, "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.39h

**Dev 2B-All (Macro 4-lang): BS-F1 58.73** (`0.5873`) | BS-P 61.80 (`0.6180`) | BS-R 56.92 (`0.5692`) | R-1 32.58 (`0.3258`) | R-L 27.84 (`0.2784`) | METEOR 24.24 (`0.2424`) | BLEU 12.54 (`0.1254`) | Script 99.95% | Words pred/gold: 23.8/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1512 | 58.73 | 61.80 | 56.92

Theo Ngôn ngữ: as (n=157): F1 59.34 [P 62.0/R 57.5, scr 100.0%] | bn (n=1883): F1 57.34 [P 59.8/R 56.6, scr 99.9%] | en (n=1820): F1 61.27 [P 63.6/R 59.8, scr 99.8%] | hi (n=1286): F1 56.99 [P 61.7/R 53.8, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.34 (w=21/28) | bn_bd: 58.18 (w=20/32) | bn_in: 56.48 (w=18/21) | en_bd: 61.53 (w=32/41) | en_qa: 61.12 (w=30/39) | hi_in: 56.99 (w=21/35)
Theo Category (thấp -> cao): cloths: 56.1 | immigration: 56.9 | travel: 57.3 | animals: 57.4 | language: 57.5 | religion: 57.6 | plants: 57.9 | sports: 57.9 | education: 57.9 | names: 58.4 | tradition: 58.4 | business: 58.7 | general: 59.5 | weather: 59.7 | food_drinks: 59.8 | events: 60.5 | literature: 61.1 | geography: 61.2
Theo độ dài Gold (từ): 1-10: 57.92 (n=629) | 11-25: 60.69 (n=1244) | 26-45: 58.66 (n=2053) | 46+: 57.15 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 21.8 (P 21/R 23)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में दही या कर्ड कहा जाता है। | Gold: Yogurt
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 22.0 (P 19/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवर गौर या भारतीय बाइसन हैं। | Gold: गाय
- [hi_in_4e7db32a275a55b1648ea0a4ee4e95b6 | hi_in | food_drinks | F1 22.5 (P 29/R 18)] Q: फलों की रानी कौन है? | Pred: केला | Gold: 'मैंगोस्टीन' (Mangosteen) को फलों की रानी कहते हैं।
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 24.2 (P 17/R 44)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई (केंद्रीय माध्यमिक शिक्षा बोर्ड) भारत में सबसे लोकप्रिय और व्… | Gold: सीबीएसई
- [hi_in_c399a0858f66a709d79e087a85af5ed5 | hi_in | food_drinks | F1 24.6 (P 32/R 20)] Q: सबसे शुद्ध मिठाई कौन सी है? | Pred: खोया बर्फी | Gold: तो इसका जवाब है पेठा (Petha), ये एक ऐसी मिठाई है जिसे बनाते समय कोई भ…
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 24.9 (P 30/R 21)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रानी रुद्रमा देवी | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_c97e2a5ece5d5e21f10aff0340880c8d | hi_in | food_drinks | F1 26.1 (P 33/R 22)] Q: फल का रानी कौन है? | Pred: केला | Gold: मैंगोस्टीन को फलों की रानी कहा जाता है।
- [bn_bd_d973fbc43f184e861be73d3aab27b7a0 | bn_bd | travel | F1 27.1 (P 17/R 62)] Q: পৃথিবীর সবচেয়ে বড় পাহাড়ের নাম কি? | Pred: এভারেস্ট পর্বত (ইংরেজি: Mount Everest), যা নেপালে সগরমাথা (নেপালি: सग… | Gold: এভারেস্ট
