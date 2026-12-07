# Digest E13_unimax_clean_v1/w4x5sarvam30b — 20261205T203816_E13_unimax_clean_v1_d74488fc
Giả thuyết: S8b Standalone Non-Qwen Contender #2: Sarvam-30B Sovereign Indic MoE (30B total / ~2.4B active, trained on as/bn/hi/en, 262k vocab, 1-sync sorted-token training patch) + winning E13_unimax_clean_v1 + NEFTune s1337 under Engine v2.3
Overrides: {"MODEL_NAME": "sarvamai/sarvam-30b", "MODEL_HINT": "sarvam-30b", "TRUST_REMOTE_CODE": true, "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LORA_TARGETS": ["query_key_value", "dense", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj"], "METHOD": "neftune", "LEARNING_RATE": 0.00016, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.86h

**Dev 2B-All (Macro 4-lang): BS-F1 54.75** (`0.5475`) | BS-P 57.58 (`0.5758`) | BS-R 53.21 (`0.5321`) | R-1 26.55 (`0.2655`) | R-L 21.80 (`0.2180`) | METEOR 17.81 (`0.1781`) | BLEU 5.60 (`0.0560`) | Script 99.94% | Words pred/gold: 21.5/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.9337 | 54.75 | 57.58 | 53.21

Theo Ngôn ngữ: as (n=157): F1 52.37 [P 54.0/R 51.8, scr 100.0%] | bn (n=1883): F1 55.12 [P 57.1/R 54.6, scr 99.9%] | en (n=1820): F1 57.11 [P 60.3/R 55.1, scr 99.9%] | hi (n=1286): F1 54.38 [P 59.0/R 51.3, scr 99.9%]
Theo Vùng (lang_region): as_in: 52.37 (w=21/28) | bn_bd: 55.55 (w=19/32) | bn_in: 54.68 (w=17/21) | en_bd: 57.12 (w=30/41) | en_qa: 57.11 (w=26/39) | hi_in: 54.38 (w=18/35)
Theo Category (thấp -> cao): immigration: 53.5 | cloths: 53.7 | religion: 54.6 | education: 54.7 | plants: 54.8 | animals: 54.9 | sports: 55.0 | language: 55.2 | names: 55.3 | tradition: 55.4 | travel: 55.8 | business: 55.9 | general: 56.2 | food_drinks: 56.3 | weather: 56.4 | events: 56.6 | literature: 56.8 | geography: 57.0
Theo độ dài Gold (từ): 1-10: 54.81 (n=629) | 11-25: 57.90 (n=1244) | 26-45: 55.31 (n=2053) | 46+: 53.96 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 19.0 (P 14/R 28)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक पोशाक साड़ी है, जो एक लंबी कपड़े की … | Gold: साड़ी
- [hi_in_fe546d4fa190ec02eff087f861e944d4 | hi_in | food_drinks | F1 20.6 (P 17/R 26)] Q: इंडिया की नेशनल ड्रिंक कौन सी है? | Pred: भारत में सबसे लोकप्रिय मादक पेय पदार्थों के रूप हैं: बीयर, वाइन और स्… | Gold: चाय
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 20.6 (P 17/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक पाए जाने वाले जीव हैं - बाघ, हाथी और गैंडे। | Gold: गाय
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 21.0 (P 30/R 16)] Q: दलित राष्ट्रपति कौन है? | Pred: द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 22.9 (P 17/R 34)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीआईएससीई बोर्ड को सबसे अच्छा माना जाता है क्योंकि यह छात्रों के लिए … | Gold: सीबीएसई
- [hi_in_bc3218bb5ba6f51a19e2561a60316e20 | hi_in | education | F1 22.9 (P 28/R 19)] Q: दुनिया की सबसे कठिन परीक्षा कौन सी है? | Pred: आईआईटी जेईई | Gold: दुनिया की सबसे कठिन परीक्षा चीन की गाओकाओ(Gaokao) एग्जाम को माना जाता…
- [hi_in_51d8f33300a77b36a40c4db9fcebe7f6 | hi_in | weather | F1 23.7 (P 25/R 23)] Q: दुनिया में सबसे पहले सूरज कहाँ डूबता है? | Pred: किरिबाती | Gold: जापान में, टोक्यो शहर में, सूरज सबसे पहले डूबता है। न्यूजीलैंड में, ऑ…
- [bn_in_04996fc9ee886a35f0c73ef70faf27a3 | bn_in | events | F1 24.6 (P 18/R 41)] Q: টিএমসি এর পূর্ণরূপ কি? | Pred: টিএমসি (ট্রান্সপোর্ট ফর মেইনটেন্যান্স অ্যান্ড কনস্ট্রাকশন) হল একটি ভা… | Gold: ৭৭
- [hi_in_03dd311779a29fec39a779e4147c80c3 | hi_in | sports | F1 25.3 (P 33/R 20)] Q: टेनिस से संबंधित कौन है? | Pred: टेनिस के खिलाड़ी | Gold: लिएंडर पेस, सानिया मिर्जा, रोहन बोपन्ना और महेश भूपति जैसे इंडियन टेन…
- [hi_in_a7ff1309411111b21331d7b3add0ea55 | hi_in | animals | F1 25.4 (P 32/R 21)] Q: मछलियों का राजा कौन सा है? | Pred: किंगफिशर | Gold: मछलियों का राजा रोहू मछली को कहा जाता है.
