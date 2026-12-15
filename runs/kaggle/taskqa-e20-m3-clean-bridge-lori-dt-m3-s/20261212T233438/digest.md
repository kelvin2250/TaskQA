# Digest E20_m3_clean_bridge_lori/dt-m3-s — 20261212T163145_E20_m3_clean_bridge_lori_a645abf7
Giả thuyết: Frozen-run Dev-test reporting. Stop on failed smoke, artifact mismatch, or incomplete four-language predictions.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.00022, "SEED": 3407, "EVAL_DEV_TEST": true, "REFURB_TEACHER_ADAPTER": "w5x3_krutrim2_12b", "RUN_MODE": "smoke", "SEAL_DEV_TEST": true} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.00h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 53.35** (`0.5335`) | BS-P 58.65 (`0.5865`) | BS-R 49.91 (`0.4991`) | R-1 26.56 (`0.2656`) | R-L 22.96 (`0.2296`) | METEOR 17.88 (`0.1788`) | BLEU 7.04 (`0.0704`) | Script 100.00% | Words pred/gold: 19.4/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.2788 | 53.35 | 58.65 | 49.91

Theo Ngôn ngữ: as (n=12): F1 63.54 [P 68.6/R 60.0, scr 100.0%] | bn (n=12): F1 49.53 [P 59.1/R 43.1, scr 100.0%] | en (n=12): F1 52.84 [P 58.6/R 48.7, scr 100.0%] | hi (n=12): F1 47.50 [P 48.4/R 47.9, scr 100.0%]
Theo Vùng (lang_region): as_in: 63.54 (w=17/29) | bn_bd: 49.53 (w=18/63) | en_bd: 52.84 (w=25/48) | hi_in: 47.50 (w=18/25)
Theo Category (thấp -> cao): names: 46.5 | immigration: 50.9 | plants: 61.1 | literature: 66.8
Theo độ dài Gold (từ): 1-10: 42.57 (n=6) | 11-25: 61.35 (n=8) | 26-45: 56.07 (n=17) | 46+: 50.68 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 33.3 (P 28/R 41)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र में 50% से अधिक श्रमिकों को रोजगार मिलता है। | Gold: चीनी उद्योग
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 34.7 (P 36/R 34)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में स्वास्थ्य देखभाल प्रणाली तीन स्तर पर की जाती है। | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 37.1 (P 29/R 50)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीजा की प्रक्रिया में केवल कुछ ही दिन लग सकते हैं, लेकिन यह 21 दिनों … | Gold: 30 दिन
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 38.1 (P 42/R 35)] Q: What is the property inheritance law in Bangladesh? | Pred: The law of inheritance in Bangladesh is governed by the Muslim Person… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 40.0 (P 51/R 33)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: এক নামে পাসপোর্ট দিয়ে ইতালি যাওয়া যায় না। | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
- [bn_bd_af947a4bcbcc91f8baa4b7f75e2a9814 | bn_bd | immigration | F1 40.1 (P 55/R 32)] Q: জার্মানিতে কোন কাজের সুযোগ বেশি? | Pred: জার্মানিতে সবচেয়ে বেশি চাকরির সুযোগ রয়েছে। | Gold: জার্মানিতে আইটি এবং সফটওয়্যারের চাকরি আইটি সেক্টরে চাকরি পেতে, একজনে…
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 41.5 (P 56/R 33)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকা যেতে সময় লাগবে 13 ঘন্টা 45 মিনিট। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [bn_bd_d0303d7c8dd1c36123276f1837e2bbcb | bn_bd | immigration | F1 41.6 (P 45/R 38)] Q: ই পাসপোর্ট দিয়ে কি করা যায়? | Pred: ই-পাসপোর্ট হল একটি মেশিন রিডেবল পাসপোর্ট (এমআরপি) যা একটি বায়োমেট্রি… | Gold: ই-পাসপোর্টের সবচেয়ে বড় সুবিধা হচ্ছে এর মাধ্যমে ই-গেট ব্যবহার করে খু…
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 43.0 (P 51/R 37)] Q: What happens if you overstay? | Pred: Overstaying your visa can lead to a fine, deportation or even a priso… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [as_in_62d357170dd24dd2bd24e9b98e3c8bd3 | as_in | names | F1 43.9 (P 52/R 38)] Q: বল শব্দৰ অৰ্থ কি? | Pred: বল শব্দৰ অৰ্থ হৈছে শক্তি। | Gold: বল হৈছে এটা ভেক্টৰ পৰিমাণ, অৰ্থাৎ ইয়াৰ মাত্ৰা আৰু দিশ দুয়োটা থাকে। …
