# Digest E13_unimax_clean_v1/w5x2min314b — 20261206T180930_E13_unimax_clean_v1_d7bf20ca
Giả thuyết: Wave 5 14B Contender #2 Stage A (~2.3h on acc7): Mistral Ministral-3-14B-Instruct-2512-BF16 (exact 14.0B dense flagship, 131k Tekken) + E13_unimax_clean_v1 + NEFTune s1337
Overrides: {"MODEL_NAME": "mistralai/Ministral-3-14B-Instruct-2512-BF16", "MODEL_HINT": "ministral3-14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00016, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.48h

**Dev 2B-All (Macro 4-lang): BS-F1 58.68** (`0.5868`) | BS-P 61.33 (`0.6133`) | BS-R 57.25 (`0.5725`) | R-1 32.72 (`0.3272`) | R-L 27.69 (`0.2769`) | METEOR 24.63 (`0.2463`) | BLEU 12.68 (`0.1268`) | Script 99.99% | Words pred/gold: 25.5/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.3024 | 58.68 | 61.33 | 57.25

Theo Ngôn ngữ: as (n=157): F1 59.74 [P 61.7/R 58.7, scr 100.0%] | bn (n=1883): F1 56.64 [P 58.4/R 56.5, scr 100.0%] | en (n=1820): F1 60.96 [P 63.4/R 59.4, scr 99.9%] | hi (n=1286): F1 57.39 [P 61.8/R 54.5, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.74 (w=24/28) | bn_bd: 57.33 (w=22/32) | bn_in: 55.93 (w=20/21) | en_bd: 61.38 (w=32/41) | en_qa: 60.72 (w=31/39) | hi_in: 57.39 (w=24/35)
Theo Category (thấp -> cao): religion: 56.4 | immigration: 56.6 | sports: 56.7 | animals: 56.9 | language: 57.4 | cloths: 57.5 | education: 57.6 | plants: 57.8 | tradition: 58.1 | travel: 58.5 | names: 58.6 | food_drinks: 58.8 | business: 59.2 | general: 59.7 | weather: 59.9 | literature: 60.0 | events: 60.3 | geography: 60.5
Theo độ dài Gold (từ): 1-10: 57.23 (n=629) | 11-25: 60.03 (n=1244) | 26-45: 58.46 (n=2053) | 46+: 57.45 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.5 (P 33/R 18)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: सावित्रीबाई फुले | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_16748695a975f0f36dab87a8ef690d32 | hi_in | sports | F1 24.6 (P 28/R 22)] Q: वर्ल्ड नंबर 1 शतरंज खिलाड़ी कौन है? | Pred: डिंग लिरेन | Gold: भारतीय ग्रैंडमास्टर आर प्रज्ञानानंदा ने नॉर्वे शतरंज टूर्नामेंट में व…
- [bn_in_91549a75c8b893cacfde691f943bd726 | bn_in | names | F1 25.7 (P 20/R 37)] Q: কলকাতা কি বাংলাদেশের অংশ ছিল? | Pred: কলকাতা (বাংলা: কলিকাতা, উচ্চারিত [kɔlkatta] ), যা কোলকাতা নামেও পরিচি… | Gold: ছিল না।
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.8 (P 23/R 30)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक कपड़े साड़ी और सलवार सूट हैं। | Gold: साड़ी
- [hi_in_76db765e5c6ad95ad54172831ebef584 | hi_in | sports | F1 25.8 (P 23/R 30)] Q: कबड्डी में बोनस किंग कौन है? | Pred: कबड्डी में बोनस किंग का मतलब है कि जब एक टीम के पास 10 से अधिक खिलाड़… | Gold: बोनस किंग असलम इनामदार
- [en_qa_98181d6c8737dcf5af4315b869bb2647 | en_qa | general | F1 26.3 (P 24/R 29)] Q: Who has the most petrol stations in the world? | Pred: The company with the most petrol stations in the world is Shell, a Br… | Gold: , China
- [hi_in_9d5b0b4d3eca1306da410c596429e9c9 | hi_in | tradition | F1 26.4 (P 20/R 39)] Q: निम्नलिखित में से कौन एक लोकप्रिय नवरात्रि लोक नृत्य है? | Pred: नवरात्रि नृत्य, जिसे गजरा नृत्य के नाम से भी जाना जाता है, एक लोकप्रि… | Gold: गरबा
- [bn_in_9ac3929c6f1805a348b46c3a721769ab | bn_in | food_drinks | F1 26.8 (P 21/R 36)] Q: ভারতের জাতীয় জিনিস কয়টি? | Pred: ভারতের জাতীয় ফল আম, জাতীয় পাখি বনরাজ, জাতীয় ফুল কমল, জাতীয় গাছ বট… | Gold: 17টি
- [hi_in_f2cce85cb69cee7ba0d50ec7a317b0c2 | hi_in | religion | F1 26.8 (P 20/R 40)] Q: असम का मुख्य त्योहार कौन सा है? | Pred: असम में मनाए जाने वाले प्रमुख त्योहार हैं बिहू, बैशागू, अली-ऐ-लिगांग,… | Gold: बिहु
- [hi_in_61b0f796dabdc47fcb07f7278faeb139 | hi_in | tradition | F1 26.9 (P 38/R 21)] Q: शिल्प परंपराएं क्या है? | Pred: शिल्प परंपराएँ श | Gold: शिल्प शब्द का उपयोग सजावटी कलाओं के परिवार के भीतर कलात्मक प्रथाओं का…
