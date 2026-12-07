# Digest E13_unimax_clean_v1/smokeg412b — 20261206T153001_E13_unimax_clean_v1_986517ec
Giả thuyết: Wave 5 Smoke Gate #1 (RTX PRO 6000): verify Google Gemma-4-12B-IT (Gemma4UnifiedForConditionalGeneration, 262k SentencePiece vocab, vision/audio embedder strip, softcap=30) + E13 NEFTune
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "google/gemma-4-12B-it", "MODEL_HINT": "gemma-4-12b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00014, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.00h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 54.09** (`0.5409`) | BS-P 54.96 (`0.5496`) | BS-R 54.06 (`0.5406`) | R-1 28.98 (`0.2898`) | R-L 24.01 (`0.2401`) | METEOR 22.26 (`0.2226`) | BLEU 11.48 (`0.1148`) | Script 100.00% | Words pred/gold: 34.3/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 2.8100 | 54.09 | 54.96 | 54.06

Theo Ngôn ngữ: as (n=12): F1 59.25 [P 59.8/R 59.2, scr 100.0%] | bn (n=12): F1 50.94 [P 55.1/R 48.1, scr 100.0%] | en (n=12): F1 55.74 [P 56.8/R 55.0, scr 100.0%] | hi (n=12): F1 50.41 [P 48.2/R 53.9, scr 100.0%]
Theo Vùng (lang_region): as_in: 59.25 (w=32/29) | bn_bd: 50.94 (w=32/63) | en_bd: 55.74 (w=40/48) | hi_in: 50.41 (w=34/25)
Theo Category (thấp -> cao): names: 49.0 | plants: 49.9 | immigration: 53.2 | literature: 63.6
Theo độ dài Gold (từ): 1-10: 42.77 (n=6) | 11-25: 59.80 (n=8) | 26-45: 57.22 (n=17) | 46+: 52.26 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 23.3 (P 18/R 32)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: 2021 में, भारत में 43.96 प्रतिशत कार्यबल कृषि में कार्यरत थे, जबकि कृ… | Gold: चीनी उद्योग
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 34.7 (P 27/R 48)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीज़ा की प्रक्रिया में केवल कुछ ही दिन लग सकते हैं, लेकिन 3 से 4 सप्त… | Gold: 30 दिन
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 36.2 (P 35/R 37)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Only for the purpose of official duty, business, investment and touri… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 38.0 (P 40/R 36)] Q: What is the property inheritance law in Bangladesh? | Pred: The property inheritance laws in Bangladesh: The law of inheritance i… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [as_in_e36c42002b79b6e08f101264fe5ec6e3 | as_in | plants | F1 39.6 (P 38/R 42)] Q: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Pred: (২০১৫ বনাম ২০১৯, শতাংশত) ভাৰতৰ ক্ষেত্ৰত যিমানদূৰলৈকে ডেচব’ৰ্ডত প্ৰকাশ… | Gold: প্ৰাণীজগতৰ বৈচিত্ৰ্যৰ ক্ষেত্ৰত অসমত ১০ প্ৰজাতিৰ প্ৰাইমেট, ৮২০ৰো অধিক …
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 39.7 (P 49/R 33)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: না, এক নামে পাসপোর্ট দিয়ে ইতালি যাওয়া যায় না। | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
- [as_in_300614f6af9d08ee4942d4766ca31836 | as_in | literature | F1 39.9 (P 35/R 46)] Q: অসমীয়া প্ৰযুক্তি কি? | Pred: অসমীয়া প্ৰযুক্তিৰ পৰিসংখ্যাত, অসমীয়া ভাষা আৰু সাহিত্যৰ ইতিহাস, সংস্… | Gold: প্ৰযুক্তি, প্ৰযুক্তি হৈছে অসমীয়া ভাষাত "প্ৰযুক্তি"ৰ শীৰ্ষ অনুবাদ।
- [bn_bd_931249fa0474869e68782e3929aad872 | bn_bd | immigration | F1 43.1 (P 45/R 41)] Q: আমেরিকার ভিসার জন্য কিভাবে আবেদন করব? | Pred: আপনি আমেরিকার ভিসার জন্য ঢাকার মার্কিন দূতাবাসে আবেদন করতে পারেন। আপন… | Gold: অনলাইন ভিসা আবেদন সম্পূর্ণ করুন অনলাইন অ-অভিবাসী ভিসা আবেদন, ফর্ম DS-…
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 43.7 (P 58/R 35)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকা যেতে প্রায় ২০ থেকে ৩০ ঘণ্টা সময় লাগে। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [hi_in_d87ac9438cd8db0555b5ea626845ad9f | hi_in | immigration | F1 44.3 (P 46/R 42)] Q: कनाडा जाने के लिए क्या क्या डॉक्यूमेंट चाहिए? | Pred: पासपोर्ट, पासपोर्ट आकार का फोटो। पहचान प्रमाण जैसे पासपोर्ट, ड्राइविं… | Gold: वैध पासपोर्ट के बिना, आप भारत या किसी अन्य भारत से कनाडा में प्रवास न…
