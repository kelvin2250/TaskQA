# Digest E13_unimax_clean_v1/smokeq332b — 20261204T135400_E13_unimax_clean_v1_ccf2fd76
Giả thuyết: Smoke Gate RTX PRO 6000: xác nhận Qwen3-32B 61GB BF16 (enable_thinking=False) + Engine v2 không OOM
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "Qwen/Qwen3-32B", "MODEL_HINT": "32b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.0001} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.02h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 53.69** (`0.5369`) | BS-P 55.86 (`0.5586`) | BS-R 52.49 (`0.5249`) | R-1 26.17 (`0.2617`) | R-L 22.47 (`0.2247`) | METEOR 19.11 (`0.1911`) | BLEU 8.84 (`0.0884`) | Script 100.00% | Words pred/gold: 28.6/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 0.9255 | 53.69 | 55.86 | 52.49

Theo Ngôn ngữ: as (n=12): F1 62.25 [P 65.2/R 60.0, scr 100.0%] | bn (n=12): F1 45.86 [P 52.0/R 41.2, scr 100.0%] | en (n=12): F1 58.85 [P 59.0/R 59.2, scr 100.0%] | hi (n=12): F1 47.80 [P 47.2/R 49.6, scr 100.0%]
Theo Vùng (lang_region): as_in: 62.25 (w=18/29) | bn_bd: 45.86 (w=21/63) | en_bd: 58.85 (w=49/48) | hi_in: 47.80 (w=25/25)
Theo Category (thấp -> cao): immigration: 51.8 | names: 52.0 | plants: 53.5 | literature: 65.7
Theo độ dài Gold (từ): 1-10: 43.13 (n=6) | 11-25: 63.28 (n=8) | 26-45: 56.19 (n=17) | 46+: 50.40 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 23.3 (P 18/R 32)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: 2021 में, भारत में 43.96 प्रतिशत कार्यबल कृषि में कार्यरत थे, जबकि कृ… | Gold: चीनी उद्योग
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.2 (P 29/R 47)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसों की आवश्यकता होती है। | Gold: 30 दिन
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 39.7 (P 45/R 35)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মান ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত আ… | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 40.4 (P 34/R 49)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में एक मिश्रित स्वास्थ्य देखभाल प्रणाली है, जिसमें सार्वजनिक और … | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 40.8 (P 46/R 37)] Q: What happens if you overstay? | Pred: Overstaying your visa can lead to being placed in removal proceedings… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 41.0 (P 44/R 39)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: বাংলাদেশে পাসপোর্ট আবেদন ফরম ডাউনলোড করতে আপনি বাংলাদেশ পাসপোর্ট অফিস… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 41.3 (P 43/R 39)] Q: What is the property inheritance law in Bangladesh? | Pred: The property inheritance law in Bangladesh is governed by the Muslim … | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_f294d5212f5490331697c2b87113b872 | bn_bd | immigration | F1 42.2 (P 49/R 37)] Q: বাংলাদেশে eb2 ভিসার জন্য কিভাবে আবেদন করব? | Pred: বাংলাদেশের বাইরে থাকা ব্যক্তিরা আমেরিকার স্থায়ী বা স্থায়ী নয় বসবাস… | Gold: একটি EB-2 ভিসার জন্য আবেদন করার জন্য, আবেদনকারীকে প্রথমে ফর্ম I-140 ফ…
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 42.4 (P 55/R 35)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকা যেতে সাধারণত 15 থেকে 18 ঘন্টা সময় লাগে। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [bn_bd_931249fa0474869e68782e3929aad872 | bn_bd | immigration | F1 43.3 (P 45/R 42)] Q: আমেরিকার ভিসার জন্য কিভাবে আবেদন করব? | Pred: আপনি আমেরিকার ভিসা পেতে ঢাকার মার্কিন দূতাবাসে আবেদন করতে পারেন। আমের… | Gold: অনলাইন ভিসা আবেদন সম্পূর্ণ করুন অনলাইন অ-অভিবাসী ভিসা আবেদন, ফর্ম DS-…
