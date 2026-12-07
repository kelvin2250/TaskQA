# Digest E13_unimax_clean_v1/w4x4q3527b — 20261206T032109_E13_unimax_clean_v1_c15eaf15
Giả thuyết: S8d Standalone Contender #4 (<9.2h verified from 55.17 smoke on acc4, 62.1GB peak VRAM): Qwen3.5-27B (201 langs, 248k vocab, Hybrid GatedDeltaNet+Attention) + E13_unimax_clean_v1 + NEFTune s1337
Overrides: {"MODEL_NAME": "Qwen/Qwen3.5-27B", "MODEL_HINT": "qwen3.5-27b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LORA_TARGETS": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"], "GEN_MAX_BATCH": 48, "GEN_TOKENS_PER_BATCH": 49152, "SLICE_WEIGHTS": {"as_in": 3.5, "hi_in": 1.2, "bn_in": 0.95, "bn_bd": 0.85, "en_bd": 1.0, "en_qa": 0.85}, "METHOD": "neftune", "LEARNING_RATE": 0.00014, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 4.80h

**Dev 2B-All (Macro 4-lang): BS-F1 58.75** (`0.5875`) | BS-P 61.51 (`0.6151`) | BS-R 57.23 (`0.5723`) | R-1 32.48 (`0.3248`) | R-L 27.70 (`0.2770`) | METEOR 24.29 (`0.2429`) | BLEU 12.88 (`0.1288`) | Script 99.95% | Words pred/gold: 24.6/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1471 | 58.75 | 61.51 | 57.23

Theo Ngôn ngữ: as (n=157): F1 59.31 [P 61.3/R 58.2, scr 100.0%] | bn (n=1883): F1 57.20 [P 59.2/R 56.8, scr 100.0%] | en (n=1820): F1 61.39 [P 63.9/R 59.9, scr 99.9%] | hi (n=1286): F1 57.10 [P 61.6/R 54.1, scr 99.9%]
Theo Vùng (lang_region): as_in: 59.31 (w=23/28) | bn_bd: 57.98 (w=20/32) | bn_in: 56.40 (w=19/21) | en_bd: 61.49 (w=32/41) | en_qa: 61.34 (w=31/39) | hi_in: 57.10 (w=22/35)
Theo Category (thấp -> cao): immigration: 56.4 | animals: 56.9 | cloths: 56.9 | language: 56.9 | sports: 57.1 | plants: 57.2 | travel: 57.8 | education: 57.9 | religion: 58.3 | names: 58.4 | business: 58.6 | tradition: 58.9 | food_drinks: 59.9 | events: 60.0 | weather: 60.1 | general: 60.2 | literature: 60.9 | geography: 61.1
Theo độ dài Gold (từ): 1-10: 57.09 (n=629) | 11-25: 60.54 (n=1244) | 26-45: 58.71 (n=2053) | 46+: 57.73 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_0608fdcef043bfa370889e0ce6b77042 | hi_in | business | F1 15.1 (P 20/R 12)] Q: भारत में सबसे ज्यादा कमाई करने वाला मूवी कौन सा है? | Pred: पठान | Gold: 'बाहुबली 2 द कंक्लूजन' साल 2022 में आई 'केजीएफ चैप्टर 2' ने 859.7 करो…
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 21.5 (P 19/R 25)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवरों में से एक हाथी है। | Gold: गाय
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 22.7 (P 19/R 29)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक कपड़े साड़ी, लहंगा चोली, सलवार कुर्त… | Gold: साड़ी
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 23.0 (P 18/R 31)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: ট্রান্সমিশন কন্ট্রোল প্রোটোকল (TCP) হল একটি নেটওয়ার্কিং প্রোটোকল যা … | Gold: ৭৭
- [bn_in_9ac3929c6f1805a348b46c3a721769ab | bn_in | food_drinks | F1 24.0 (P 18/R 38)] Q: ভারতের জাতীয় জিনিস কয়টি? | Pred: ভারতের জাতীয় প্রতীক, ভারতের জাতীয় পতাকা, ভারতের জাতীয় সঙ্গীত, ভারত… | Gold: 17টি
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_76db765e5c6ad95ad54172831ebef584 | hi_in | sports | F1 26.6 (P 27/R 26)] Q: कबड्डी में बोनस किंग कौन है? | Pred: प्रो कबड्डी 2023 में बोनस किंग का खिताब पंजाब किंग्स के रणवीर को मिल … | Gold: बोनस किंग असलम इनामदार
- [hi_in_435cc326aedf303462287330171a8f56 | hi_in | events | F1 26.8 (P 30/R 24)] Q: 28 फरवरी को कौन सा त्यौहार आता है? | Pred: राष्ट्रीय विज्ञान दिवस | Gold: पंचांग के अनुसार आज फाल्गुन माह के कृष्ण पक्ष की चतुर्थी तिथि है। इस …
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 26.8 (P 33/R 22)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: सुचेता कृपलानी | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 27.0 (P 25/R 29)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का इंग्लिश शब्द 'योगर्ट' है। | Gold: Yogurt
