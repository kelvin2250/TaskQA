# Digest E13_unimax_clean_v1/smokeq314b — 20261204T133958_E13_unimax_clean_v1_93fedb27
Giả thuyết: Smoke Gate RTX PRO 6000: xác nhận Qwen3-14B (enable_thinking=False) + Engine v2 (CLEAN_TRAIN, UniMax-2B, AS_ORTHO_FIX)
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00015} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.01h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 54.13** (`0.5413`) | BS-P 56.53 (`0.5653`) | BS-R 52.87 (`0.5287`) | R-1 28.30 (`0.2830`) | R-L 24.69 (`0.2469`) | METEOR 22.27 (`0.2227`) | BLEU 10.79 (`0.1079`) | Script 100.00% | Words pred/gold: 27.7/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1222 | 54.13 | 56.53 | 52.87

Theo Ngôn ngữ: as (n=12): F1 58.02 [P 61.3/R 55.5, scr 100.0%] | bn (n=12): F1 47.86 [P 53.6/R 43.4, scr 100.0%] | en (n=12): F1 59.79 [P 61.8/R 58.6, scr 100.0%] | hi (n=12): F1 50.86 [P 49.4/R 54.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 58.02 (w=18/29) | bn_bd: 47.86 (w=26/63) | en_bd: 59.79 (w=40/48) | hi_in: 50.86 (w=27/25)
Theo Category (thấp -> cao): names: 43.4 | plants: 46.4 | immigration: 53.8 | literature: 63.7
Theo độ dài Gold (từ): 1-10: 48.01 (n=6) | 11-25: 60.76 (n=8) | 26-45: 54.01 (n=17) | 46+: 53.29 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 23.3 (P 18/R 32)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: 2021 में, भारत में 43.96 प्रतिशत कार्यबल कृषि में कार्यरत थे, जबकि कृ… | Gold: चीनी उद्योग
- [bn_bd_286d3c701158b2d994b1f104da8fb8cc | bn_bd | immigration | F1 35.4 (P 36/R 35)] Q: অন অ্যারাইভাল ভিসা কি? | Pred: আগমনের ভিসা (VOA) এবং ট্রানজিট ভিসা যুক্তরাজ্য এবং ইউরোপ, মার্কিন যুক… | Gold: অন অ্যারাভাল ভিসা হচ্ছে, এমন কিছু দেশে পৌছে ভিসা নেয়া, যে সব দেশে যে…
- [as_in_62d357170dd24dd2bd24e9b98e3c8bd3 | as_in | names | F1 35.6 (P 40/R 32)] Q: বল শব্দৰ অৰ্থ কি? | Pred: বল শব্দৰ অৰ্থ কি? | Gold: বল হৈছে এটা ভেক্টৰ পৰিমাণ, অৰ্থাৎ ইয়াৰ মাত্ৰা আৰু দিশ দুয়োটা থাকে। …
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.2 (P 29/R 47)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसों की आवश्यकता होती है। | Gold: 30 दिन
- [as_in_e36c42002b79b6e08f101264fe5ec6e3 | as_in | plants | F1 38.9 (P 42/R 36)] Q: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Pred: অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি এই দেশৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি এই দেশৰ জৈৱ … | Gold: প্ৰাণীজগতৰ বৈচিত্ৰ্যৰ ক্ষেত্ৰত অসমত ১০ প্ৰজাতিৰ প্ৰাইমেট, ৮২০ৰো অধিক …
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 39.5 (P 40/R 39)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: বাংলাদেশে পাসপোর্ট আবেদন ফরম ডাউনলোড করার জন্য আপনাকে প্রথমে বাংলাদেশ… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 39.7 (P 45/R 35)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মান ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত আ… | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 40.4 (P 34/R 49)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में एक मिश्रित स्वास्थ्य देखभाल प्रणाली है, जिसमें सार्वजनिक और … | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 42.5 (P 43/R 42)] Q: What is the property inheritance law in Bangladesh? | Pred: In Bangladesh, the property inheritance laws are governed by the Musl… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_d0303d7c8dd1c36123276f1837e2bbcb | bn_bd | immigration | F1 43.1 (P 45/R 41)] Q: ই পাসপোর্ট দিয়ে কি করা যায়? | Pred: এই ই-পাসপোর্ট চিহ্নটি ICAO ডক 9303 মেশিন রিডেবল ট্রাভেল ডকুমেন্ট স্পে… | Gold: ই-পাসপোর্টের সবচেয়ে বড় সুবিধা হচ্ছে এর মাধ্যমে ই-গেট ব্যবহার করে খু…
