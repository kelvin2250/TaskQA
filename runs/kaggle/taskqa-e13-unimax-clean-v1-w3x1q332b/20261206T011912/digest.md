# Digest E13_unimax_clean_v1/w3x1q332b — 20261205T132159_E13_unimax_clean_v1_99ee03b4
Giả thuyết: S7 Clean Engine v2.3 Scaling Check on Qwen3-32B (default, 30h quota): full 1.0x UniMax-2B + restored v2.1 prompt/BM25 + folded native nn.Linear
Overrides: {"MODEL_NAME": "Qwen/Qwen3-32B", "MODEL_HINT": "32b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00014, "SEED": 42} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 5.63h

**Dev 2B-All (Macro 4-lang): BS-F1 58.35** (`0.5835`) | BS-P 61.54 (`0.6154`) | BS-R 56.42 (`0.5642`) | R-1 31.90 (`0.3190`) | R-L 27.33 (`0.2733`) | METEOR 23.29 (`0.2329`) | BLEU 11.60 (`0.1160`) | Script 99.96% | Words pred/gold: 23.3/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 0.6878 | 58.35 | 61.54 | 56.42

Theo Ngôn ngữ: as (n=157): F1 58.47 [P 61.6/R 56.4, scr 100.0%] | bn (n=1883): F1 57.02 [P 59.3/R 56.3, scr 99.9%] | en (n=1820): F1 61.43 [P 64.3/R 59.5, scr 99.9%] | hi (n=1286): F1 56.47 [P 61.0/R 53.4, scr 100.0%]
Theo Vùng (lang_region): as_in: 58.47 (w=21/28) | bn_bd: 58.03 (w=20/32) | bn_in: 55.99 (w=18/21) | en_bd: 61.37 (w=30/41) | en_qa: 61.47 (w=29/39) | hi_in: 56.47 (w=21/35)
Theo Category (thấp -> cao): immigration: 55.7 | animals: 56.6 | language: 56.8 | education: 57.2 | sports: 57.3 | religion: 57.3 | plants: 57.3 | cloths: 57.3 | travel: 57.9 | names: 58.0 | tradition: 58.3 | business: 58.5 | food_drinks: 59.7 | general: 59.9 | literature: 60.2 | weather: 60.3 | events: 60.5 | geography: 61.1
Theo độ dài Gold (từ): 1-10: 57.44 (n=629) | 11-25: 60.43 (n=1244) | 26-45: 58.57 (n=2053) | 46+: 56.90 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 21.0 (P 30/R 16)] Q: दलित राष्ट्रपति कौन है? | Pred: द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 22.5 (P 18/R 30)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का अंग्रेजी शब्द है 'योगर्ट'। | Gold: Yogurt
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [hi_in_b527cd4a05e1cfbd1fa78b98e9fec00a | hi_in | names | F1 23.4 (P 26/R 21)] Q: वर्तमान में भारत के विदेश मंत्री कौन है? | Pred: सबिता राय | Gold: वर्तमान विदेश मंत्री सुब्रह्मण्यम जयशंकर हैं, जो 30 मई 2019 को भारतीय…
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 23.8 (P 21/R 28)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाई जाने वाली चीज़ है बिल्लियाँ। | Gold: गाय
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_ba4aa5d2db68ff56a5b8f480dd337a54 | hi_in | literature | F1 24.4 (P 30/R 21)] Q: नारीवादी सिद्धांत के संस्थापक कौन हैं? | Pred: सिमोन दे बौवार | Gold: इतिहास नारीवादी सिद्धांत पहली बार 1794 में मैरी वोलस्टोनक्राफ्ट द्वार…
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_435cc326aedf303462287330171a8f56 | hi_in | events | F1 26.8 (P 30/R 24)] Q: 28 फरवरी को कौन सा त्यौहार आता है? | Pred: राष्ट्रीय विज्ञान दिवस | Gold: पंचांग के अनुसार आज फाल्गुन माह के कृष्ण पक्ष की चतुर्थी तिथि है। इस …
- [hi_in_76db765e5c6ad95ad54172831ebef584 | hi_in | sports | F1 27.2 (P 25/R 30)] Q: कबड्डी में बोनस किंग कौन है? | Pred: रोहित कुमार ने 2019 में एशिया कप कबड्डी टूर्नामेंट में भारत के लिए सब… | Gold: बोनस किंग असलम इनामदार
