# Digest E23_m4_bgem3_retrobust/dt10-w6m4akru — 20261212T200119_E23_m4_bgem3_retrobust_68ab3a7e
Giả thuyết: Dev-test reporting for frozen taskqa-e23-m4-bgem3-retrobust-w6m4akrus4099 Dev 58.7737; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00016, "SEED": 4099, "EVAL_DEV_TEST": true, "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.45h

**Dev 2B-All (Macro 4-lang): BS-F1 59.00** (`0.5900`) | BS-P 61.73 (`0.6173`) | BS-R 57.49 (`0.5749`) | R-1 33.28 (`0.3328`) | R-L 28.40 (`0.2840`) | METEOR 25.17 (`0.2517`) | BLEU 13.08 (`0.1308`) | Script 99.96% | Words pred/gold: 24.6/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1367 | 59.00 | 61.73 | 57.49

Theo Ngôn ngữ: as (n=157): F1 59.02 [P 61.0/R 57.9, scr 100.0%] | bn (n=1883): F1 57.64 [P 59.6/R 57.3, scr 100.0%] | en (n=1820): F1 61.71 [P 64.2/R 60.2, scr 99.8%] | hi (n=1286): F1 57.63 [P 62.2/R 54.6, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.02 (w=23/28) | bn_bd: 58.77 (w=21/32) | bn_in: 56.48 (w=19/21) | en_bd: 61.79 (w=32/41) | en_qa: 61.66 (w=31/39) | hi_in: 57.63 (w=22/35)
Theo Category (thấp -> cao): animals: 56.4 | immigration: 56.7 | language: 57.2 | sports: 57.5 | cloths: 57.6 | education: 57.7 | plants: 57.7 | travel: 57.7 | religion: 58.5 | tradition: 59.0 | names: 59.6 | business: 59.6 | food_drinks: 60.3 | events: 60.7 | general: 60.7 | literature: 60.9 | weather: 61.0 | geography: 61.6
Theo độ dài Gold (từ): 1-10: 58.61 (n=629) | 11-25: 60.99 (n=1244) | 26-45: 58.96 (n=2053) | 46+: 57.75 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 21.6 (P 20/R 24)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही का इंग्लिश शब्द क्या है का उत्तर दही (Curd) है। | Gold: Yogurt
- [hi_in_ec84ae66f0fd9584f2d5beaccc851c6f | hi_in | sports | F1 22.8 (P 31/R 18)] Q: ओलंपिक स्वर्ण पदक जीतने वाले सबसे कम उम्र के खिलाड़ी कौन थे? | Pred: मार्जोरी गेस्ट्रिंग | Gold: टीम स्पर्धाओं में, ग्रीक जिमनास्ट दिमित्रियोस लाउंड्रास ओलंपिक पदक जी…
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 23.4 (P 21/R 26)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवर गौर हैं। | Gold: गाय
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_90367d384b214a0cc987a7b7efdaf202 | hi_in | events | F1 24.0 (P 38/R 18)] Q: भारत का सबसे बड़ा हस्तशिल्प मेला कौन सा है? | Pred: दिल्ली हाट | Gold: सूरजकुंड मेला अद्वितीय है क्योंकि यह भारत के हस्तशिल्प, हथकरघा और सां…
- [hi_in_16748695a975f0f36dab87a8ef690d32 | hi_in | sports | F1 24.6 (P 28/R 22)] Q: वर्ल्ड नंबर 1 शतरंज खिलाड़ी कौन है? | Pred: डिंग लिरेन | Gold: भारतीय ग्रैंडमास्टर आर प्रज्ञानानंदा ने नॉर्वे शतरंज टूर्नामेंट में व…
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 26.0 (P 20/R 36)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार सृजक है, जो देश की कुल कार्यबल… | Gold: चीनी उद्योग
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 26.2 (P 23/R 31)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: सबसे पहले पृथ्वी पर कौन सा पेड़ उगा था, इस बात का जवाब देना मुश्किल ह… | Gold: ओल्ड त्जिक्को (स्वीडन)
