# Digest E19_m2_stub_refurb_sft/dt13-w6m2akru — 20261212T201645_E19_m2_stub_refurb_sft_fd479fae
Giả thuyết: Dev-test reporting for frozen taskqa-e19-m2-stub-refurb-sft-w6m2akrus2027 Dev 58.4518; reject as a reproduction if Dev output or checkpoint differs, or if the 10392-item 2B package fails validation.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "REFURB_TEACHER_ADAPTER": "w5x3_krutrim2_12b", "LEARNING_RATE": 0.00016, "SEED": 2027, "EVAL_DEV_TEST": true, "SEAL_DEV_TEST": true, "RUN_MODE": "full"} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.53h

**Dev 2B-All (Macro 4-lang): BS-F1 59.02** (`0.5902`) | BS-P 62.05 (`0.6205`) | BS-R 57.28 (`0.5728`) | R-1 33.27 (`0.3327`) | R-L 28.39 (`0.2839`) | METEOR 24.98 (`0.2498`) | BLEU 13.07 (`0.1307`) | Script 99.96% | Words pred/gold: 24.2/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1511 | 59.02 | 62.05 | 57.28

Theo Ngôn ngữ: as (n=157): F1 59.72 [P 62.4/R 58.0, scr 100.0%] | bn (n=1883): F1 57.44 [P 59.7/R 57.0, scr 100.0%] | en (n=1820): F1 61.47 [P 63.9/R 59.9, scr 99.8%] | hi (n=1286): F1 57.44 [P 62.3/R 54.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.72 (w=22/28) | bn_bd: 58.27 (w=20/32) | bn_in: 56.60 (w=19/21) | en_bd: 61.73 (w=32/41) | en_qa: 61.32 (w=31/39) | hi_in: 57.44 (w=21/35)
Theo Category (thấp -> cao): animals: 56.6 | immigration: 57.0 | religion: 57.3 | cloths: 57.3 | sports: 57.4 | plants: 57.8 | education: 57.8 | travel: 58.2 | language: 58.4 | business: 58.6 | names: 59.1 | tradition: 59.5 | literature: 59.9 | general: 60.1 | food_drinks: 60.4 | events: 60.5 | weather: 60.5 | geography: 61.5
Theo độ dài Gold (từ): 1-10: 58.32 (n=629) | 11-25: 60.36 (n=1244) | 26-45: 58.97 (n=2053) | 46+: 57.74 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 19.6 (P 16/R 24)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जीवों में से एक है गौर या भारतीय ब… | Gold: गाय
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [hi_in_90367d384b214a0cc987a7b7efdaf202 | hi_in | events | F1 24.0 (P 38/R 18)] Q: भारत का सबसे बड़ा हस्तशिल्प मेला कौन सा है? | Pred: दिल्ली हाट | Gold: सूरजकुंड मेला अद्वितीय है क्योंकि यह भारत के हस्तशिल्प, हथकरघा और सां…
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 24.2 (P 26/R 22)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: सबसे पहले पेड़-पौधे 450 मिलियन वर्ष पहले आए थे। | Gold: ओल्ड त्जिक्को (स्वीडन)
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 25.1 (P 18/R 40)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी (कुछ इलाकों में सारी कहा जाता है) भारतीय स्त्री का मुख्य परिधान… | Gold: साड़ी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_4389bc84b83840c9da4b579a5aee8b93 | hi_in | food_drinks | F1 25.4 (P 23/R 28)] Q: दही का इंग्लिश शब्द क्या है? | Pred: दही को अंग्रेजी में Curd कहा जाता है। | Gold: Yogurt
- [hi_in_2d913756502205b87a6af245764fd44c | hi_in | education | F1 25.7 (P 18/R 46)] Q: भारत में कौन सा बोर्ड अच्छा है? | Pred: सीबीएसई बोर्ड भारत में सबसे लोकप्रिय और व्यापक रूप से मान्यता प्राप्त… | Gold: सीबीएसई
- [bn_bd_d6e25faae71d714a0167ea2a3c2c9a69 | bn_bd | general | F1 26.1 (P 19/R 40)] Q: কোনটি তথ্য অধিকার আইনের আওতামুক্ত বিষয় কয়টি? | Pred: তথ্য অধিকার আইন, ২০০৯ এর ধারা-৩২ অনুযায়ী নিম্নলিখিত বিষয়সমূহ তথ্য অ… | Gold: দেশের নিরাপত্তা বিষয়ক তথ্য
