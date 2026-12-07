# Digest E13_unimax_clean_v1/w3t4asbridge — 20261205T132232_E13_unimax_clean_v1_c85e0a46
Giả thuyết: S6b Qwen3-14B SFT s3407 mounting as_bridge_train.jsonl from W3-P0 (3.0x authentic as_in + ~1,400 unique Assamese bridge QA pairs) on acc7
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.0002, "SEED": 3407, "SYNTH_TRAIN_FILE": "as_bridge_train.jsonl", "SLICE_WEIGHTS": {"as_in": 3.0}} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 2.73h

**Dev 2B-All (Macro 4-lang): BS-F1 57.86** (`0.5786`) | BS-P 60.88 (`0.6088`) | BS-R 56.03 (`0.5603`) | R-1 31.25 (`0.3125`) | R-L 26.54 (`0.2654`) | METEOR 22.72 (`0.2272`) | BLEU 11.22 (`0.1122`) | Script 99.96% | Words pred/gold: 23.4/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 0.7174 | 57.86 | 60.88 | 56.03

Theo Ngôn ngữ: as (n=157): F1 57.89 [P 60.4/R 56.2, scr 100.0%] | bn (n=1883): F1 56.35 [P 58.7/R 55.5, scr 99.9%] | en (n=1820): F1 61.12 [P 63.8/R 59.4, scr 99.9%] | hi (n=1286): F1 56.07 [P 60.7/R 53.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 57.89 (w=22/28) | bn_bd: 57.27 (w=20/32) | bn_in: 55.41 (w=18/21) | en_bd: 61.41 (w=31/41) | en_qa: 60.95 (w=30/39) | hi_in: 56.07 (w=21/35)
Theo Category (thấp -> cao): immigration: 55.0 | language: 55.7 | education: 56.2 | cloths: 56.4 | animals: 56.7 | sports: 56.9 | religion: 57.0 | plants: 57.1 | names: 57.3 | travel: 57.9 | tradition: 58.1 | business: 58.3 | food_drinks: 59.3 | geography: 59.4 | general: 59.6 | events: 59.6 | weather: 59.7 | literature: 60.2
Theo độ dài Gold (từ): 1-10: 56.63 (n=629) | 11-25: 59.79 (n=1244) | 26-45: 58.02 (n=2053) | 46+: 56.90 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 15.6 (P 12/R 24)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक पाए जाने वाले जीवों में कृंतक, तितलियाँ, चिड़ियाँ,… | Gold: गाय
- [hi_in_0c62271f3de2e40bf29584d0446b53e6 | hi_in | language | F1 19.8 (P 22/R 18)] Q: दुनिया में सबसे अधिक भाषा विविधता वाला देश कौन सा है? | Pred: नीदरलैंड | Gold: पापुआ न्यू गिनी दुनिया का सबसे भाषाई विविधता वाला देश है।
- [hi_in_03dd311779a29fec39a779e4147c80c3 | hi_in | sports | F1 19.9 (P 29/R 15)] Q: टेनिस से संबंधित कौन है? | Pred: राजेश खट्टर | Gold: लिएंडर पेस, सानिया मिर्जा, रोहन बोपन्ना और महेश भूपति जैसे इंडियन टेन…
- [hi_in_3cd1adccf2a5d5c192a5e8b72b30db23 | hi_in | names | F1 21.0 (P 30/R 16)] Q: दलित राष्ट्रपति कौन है? | Pred: द्रौपदी मुर्मू | Gold: 1997 में, नारायणन को भारत के राष्ट्रपति के रूप में चुना गया, वह इस पद…
- [hi_in_3f51941b0d8d8c6522302b4f3ddd7a2f | hi_in | names | F1 23.8 (P 23/R 24)] Q: भारत की सबसे प्रसिद्ध महिला कौन है? | Pred: सरोजिनी नाइडू | Gold: भारत की पहली महिला प्रधान मंत्री इंदिरा गांधी देश की सबसे लोकप्रिय मह…
- [hi_in_460ded226943ae7f11652360ed8e4ff2 | hi_in | names | F1 23.8 (P 25/R 23)] Q: भारत की प्रथम महिला आईएएस ऑफिसर कौन थे? | Pred: रेणुका रे | Gold: भारत की पहली महिला आईएएस अधिकारी अन्ना राजम मल्होत्रा थीं।
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 24.1 (P 31/R 20)] Q: बॉक्सिंग का राजा कौन है? | Pred: माइक टायसन | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [bn_in_cfac7d049676421f6c47d14d46a01bbc | bn_in | names | F1 25.0 (P 16/R 63)] Q: বিশ্ব কবির নাম কি? | Pred: রবীন্দ্রনাথ ঠাকুর (১২ই মে, ১৮৬১ - ৭ই আগস্ট, ১৯৪১) ছিলেন একজন বাঙালি ক… | Gold: রবীন্দ্রনাথ
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_71258a9bcaea3c0fe87bdebc268ebc59 | hi_in | cloths | F1 26.2 (P 33/R 22)] Q: भारत में पहला फैशन डिजाइनर कौन है? | Pred: रजनी चोपड़ा | Gold: भारत के पहले फैशन डिजाइनर थे महात्मा गांधी
