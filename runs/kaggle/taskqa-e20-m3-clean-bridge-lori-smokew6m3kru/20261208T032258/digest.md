# Digest E20_m3_clean_bridge_lori/smokew6m3kru — 20261207T202109_E20_m3_clean_bridge_lori_16505b03
Giả thuyết: Wave 6S Smoke Gate (acc4, RTX PRO 6000): verify M3 Clean hi_in->as_in (0% bn_in) + en_bd->bn_bd Bridge + LoRI (frozen orthogonal A, trainable B) on Krutrim-2-12B
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00022, "SEED": 3407, "REFURB_TEACHER_ADAPTER": "w5x3_krutrim2_12b"} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.00h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 51.31** (`0.5131`) | BS-P 56.38 (`0.5638`) | BS-R 47.99 (`0.4799`) | R-1 23.35 (`0.2335`) | R-L 19.14 (`0.1914`) | METEOR 15.16 (`0.1516`) | BLEU 6.66 (`0.0666`) | Script 100.00% | Words pred/gold: 19.0/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.3312 | 51.31 | 56.38 | 47.99

Theo Ngôn ngữ: as (n=12): F1 60.95 [P 65.2/R 57.8, scr 100.0%] | bn (n=12): F1 47.36 [P 57.5/R 41.0, scr 100.0%] | en (n=12): F1 51.78 [P 56.5/R 48.1, scr 100.0%] | hi (n=12): F1 45.14 [P 46.3/R 45.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.95 (w=18/29) | bn_bd: 47.36 (w=16/63) | en_bd: 51.78 (w=26/48) | hi_in: 45.14 (w=16/25)
Theo Category (thấp -> cao): immigration: 49.1 | names: 50.8 | plants: 53.3 | literature: 64.1
Theo độ dài Gold (từ): 1-10: 39.24 (n=6) | 11-25: 57.43 (n=8) | 26-45: 53.41 (n=17) | 46+: 50.58 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.8 (P 23/R 29)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: भारत में सबसे बड़ा रोजगार क्षेत्र कृषि है, जो 42 प्रतिशत श्रमिकों को … | Gold: चीनी उद्योग
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 31.4 (P 40/R 26)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মানি ভিসা-মুক্ত দেশগুলির তালিকা | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 34.2 (P 36/R 32)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में स्वास्थ्य देखभाल प्रणाली को तीन स्तरों में विभाजित किया गया … | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 34.3 (P 37/R 32)] Q: What is the property inheritance law in Bangladesh? | Pred: The law of inheritance in Bangladesh is governed by the Muslim Person… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 37.3 (P 31/R 47)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीजा जारी करने के लिए न्यूनतम तीन कार्य दिवसों की आवश्यकता होती है। | Gold: 30 दिन
- [hi_in_7d0fb161bcfa6b1cfd204a20cdb459a9 | hi_in | immigration | F1 38.2 (P 45/R 33)] Q: प्रवास के क्या फायदे हैं? | Pred: प्रवास के लाभों में शामिल हैं: | Gold: चूंकि प्रवास के कारण प्राप्तकर्ता क्षेत्र में पूंजी निवेश की दर बढ़ेग…
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 38.9 (P 54/R 31)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 39.8 (P 46/R 35)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: পাসপোর্টের জন্য আবেদন করতে আপনি অনলাইনে আবেদন করতে পারেন। | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [bn_bd_af947a4bcbcc91f8baa4b7f75e2a9814 | bn_bd | immigration | F1 40.1 (P 55/R 32)] Q: জার্মানিতে কোন কাজের সুযোগ বেশি? | Pred: জার্মানিতে সবচেয়ে বেশি চাকরির সুযোগ রয়েছে। | Gold: জার্মানিতে আইটি এবং সফটওয়্যারের চাকরি আইটি সেক্টরে চাকরি পেতে, একজনে…
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 40.4 (P 50/R 34)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: এক নামে পাসপোর্টের সঙ্গে ইতালি ভ্রমণ করা সম্ভব। | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
