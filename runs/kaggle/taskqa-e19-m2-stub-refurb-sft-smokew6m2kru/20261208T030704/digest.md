# Digest E19_m2_stub_refurb_sft/smokew6m2kru — 20261207T200503_E19_m2_stub_refurb_sft_d308d8f6
Giả thuyết: Wave 6S Smoke Gate (acc6, RTX PRO 6000): verify M2 KEEP_SHORT_COMPLETE_EXEMPLARS + Fact-Locked Stub Refurbishment (BS-R>=0.90 & digit lock) + Hybrid RRF SFT on Krutrim-2-12B
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "REFURB_TEACHER_ADAPTER": "w5x3_krutrim2_12b", "LEARNING_RATE": 0.00016, "SEED": 2027} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.00h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 52.85** (`0.5285`) | BS-P 57.01 (`0.5701`) | BS-R 50.43 (`0.5043`) | R-1 25.33 (`0.2533`) | R-L 21.71 (`0.2171`) | METEOR 17.95 (`0.1795`) | BLEU 8.67 (`0.0867`) | Script 100.00% | Words pred/gold: 22.8/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.4148 | 52.85 | 57.01 | 50.43

Theo Ngôn ngữ: as (n=12): F1 64.52 [P 68.8/R 61.4, scr 100.0%] | bn (n=12): F1 49.29 [P 56.7/R 44.1, scr 100.0%] | en (n=12): F1 50.26 [P 55.5/R 46.5, scr 100.0%] | hi (n=12): F1 47.35 [P 47.0/R 49.7, scr 100.0%]
Theo Vùng (lang_region): as_in: 64.52 (w=22/29) | bn_bd: 49.29 (w=22/63) | en_bd: 50.26 (w=24/48) | hi_in: 47.35 (w=24/25)
Theo Category (thấp -> cao): names: 47.9 | immigration: 49.9 | plants: 60.1 | literature: 68.8
Theo độ dài Gold (từ): 1-10: 43.70 (n=6) | 11-25: 59.04 (n=8) | 26-45: 55.69 (n=17) | 46+: 50.34 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.0 (P 22/R 29)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: भारत में सबसे बड़ा रोजगार क्षेत्र कृषि है, जो 43.5% श्रमिकों को रोजगा… | Gold: चीनी उद्योग
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 34.2 (P 36/R 32)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में स्वास्थ्य देखभाल प्रणाली को तीन स्तरों में विभाजित किया गया … | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.2 (P 29/R 47)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसों की आवश्यकता होती है। | Gold: 30 दिन
- [bn_bd_af947a4bcbcc91f8baa4b7f75e2a9814 | bn_bd | immigration | F1 37.3 (P 47/R 31)] Q: জার্মানিতে কোন কাজের সুযোগ বেশি? | Pred: জার্মানিতে সবচেয়ে বেশি চাকরির সুযোগ রয়েছে এমন শিল্পগুলি হল: | Gold: জার্মানিতে আইটি এবং সফটওয়্যারের চাকরি আইটি সেক্টরে চাকরি পেতে, একজনে…
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 39.1 (P 40/R 38)] Q: What is the property inheritance law in Bangladesh? | Pred: The law of inheritance in Bangladesh is governed by the Muslim Person… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 39.8 (P 47/R 35)] Q: What happens if you overstay? | Pred: Overstaying your visa can lead to a fine, deportation or even a ban o… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 40.0 (P 51/R 33)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: এক নামে পাসপোর্ট দিয়ে ইতালি যাওয়া যায় না। | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 41.5 (P 56/R 33)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকা যেতে সময় লাগবে 13 ঘন্টা 45 মিনিট। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 42.8 (P 46/R 40)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: পাসপোর্ট আবেদন ফরম ডাউনলোড করতে, আপনি পাসপোর্ট অফিসের ওয়েবসাইটে যেতে… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [bn_bd_931249fa0474869e68782e3929aad872 | bn_bd | immigration | F1 44.4 (P 51/R 39)] Q: আমেরিকার ভিসার জন্য কিভাবে আবেদন করব? | Pred: আপনি যদি আমেরিকার ভিসার জন্য আবেদন করতে চান, তাহলে আপনাকে অবশ্যই একটি… | Gold: অনলাইন ভিসা আবেদন সম্পূর্ণ করুন অনলাইন অ-অভিবাসী ভিসা আবেদন, ফর্ম DS-…
