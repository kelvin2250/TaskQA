# Digest E25_m6_hc_dr_grpo/w6bm6bkrutrackb-dtsmoke — 20261212T163201_E25_m6_hc_dr_grpo_2ab8a9da
Giả thuyết: Frozen-run Dev-test reporting. Stop on failed smoke, artifact mismatch, or incomplete four-language predictions.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "INIT_MERGE_SPEC": {"name": "trackB_isoc_rank160_5way_raw", "adapters": ["w5x3_krutrim2_12b", "w6m2a_kru_s2027", "w6m3a_kru_s3407", "w6m4a_kru_s4099", "w6m3bs1_kru_s5150"], "method": "iso_c", "weights": [0.23, 0.2, 0.19, 0.19, 0.19], "norm_preserve": false, "lambda": 1.0}, "EVAL_DEV_TEST": true, "RUN_MODE": "smoke", "SEAL_DEV_TEST": true} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.05h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 56.50** (`0.5650`) | BS-P 58.48 (`0.5848`) | BS-R 55.94 (`0.5594`) | R-1 31.72 (`0.3172`) | R-L 26.39 (`0.2639`) | METEOR 24.23 (`0.2423`) | BLEU 12.83 (`0.1283`) | Script 100.00% | Words pred/gold: 32.0/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 |    -   | 56.50 | 58.48 | 55.94

Theo Ngôn ngữ: as (n=12): F1 65.45 [P 67.4/R 64.6, scr 100.0%] | bn (n=12): F1 51.45 [P 58.4/R 46.6, scr 100.0%] | en (n=12): F1 59.61 [P 60.7/R 59.1, scr 100.0%] | hi (n=12): F1 49.49 [P 47.5/R 53.4, scr 100.0%]
Theo Vùng (lang_region): as_in: 65.45 (w=28/29) | bn_bd: 51.45 (w=28/63) | en_bd: 59.61 (w=41/48) | hi_in: 49.49 (w=32/25)
Theo Category (thấp -> cao): names: 47.0 | immigration: 54.4 | plants: 62.6 | literature: 69.7
Theo độ dài Gold (từ): 1-10: 44.48 (n=6) | 11-25: 60.32 (n=8) | 26-45: 61.98 (n=17) | 46+: 53.47 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.2 (P 19/R 36)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार क्षेत्र है, जो देश की कुल कार्… | Gold: चीनी उद्योग
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.2 (P 29/R 47)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसों की आवश्यकता होती है। | Gold: 30 दिन
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 36.6 (P 43/R 32)] Q: What happens if you overstay? | Pred: Overstaying a visa can lead to serious consequences, including fines,… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 39.9 (P 40/R 40)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: পাসপোর্ট আবেদন ফরম ডাউনলোড করতে, আপনি বাংলাদেশ পাসপোর্ট অফিসের অফিসিয… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [bn_bd_af947a4bcbcc91f8baa4b7f75e2a9814 | bn_bd | immigration | F1 43.5 (P 51/R 38)] Q: জার্মানিতে কোন কাজের সুযোগ বেশি? | Pred: জার্মানিতে সবচেয়ে বেশি চাহিদা রয়েছে এমন কিছু পেশার মধ্যে রয়েছেঃ আই… | Gold: জার্মানিতে আইটি এবং সফটওয়্যারের চাকরি আইটি সেক্টরে চাকরি পেতে, একজনে…
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 43.8 (P 45/R 42)] Q: What is the property inheritance law in Bangladesh? | Pred: Inheritance law in Bangladesh is governed by the Muslim Personal Law … | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 43.9 (P 61/R 34)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকা যেতে সময় লাগে প্রায় 14 ঘন্টা। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [as_in_62d357170dd24dd2bd24e9b98e3c8bd3 | as_in | names | F1 43.9 (P 52/R 38)] Q: বল শব্দৰ অৰ্থ কি? | Pred: বল শব্দৰ অৰ্থ হৈছে শক্তি। | Gold: বল হৈছে এটা ভেক্টৰ পৰিমাণ, অৰ্থাৎ ইয়াৰ মাত্ৰা আৰু দিশ দুয়োটা থাকে। …
- [hi_in_196a53d88133643b2205fff45f0e474c | hi_in | immigration | F1 44.6 (P 48/R 42)] Q: वीजा पाने के लिए आपकी उम्र कितनी होनी चाहिए? | Pred: वीजा पाने के लिए कोई न्यूनतम आयु सीमा नहीं है। | Gold: 14 वर्ष से कम उम्र के बच्चों की ओर से आवेदन कर सकते हैं,
- [en_bd_b0af926add85125f24af47ad83af4ee0 | en_bd | immigration | F1 45.5 (P 51/R 41)] Q: Can a tourist visa be extended in Bangladesh? | Pred: Tourist visa can be extended for a maximum period of 6 months from th… | Gold: According to Visa Rules-2006 If any foreigner wants to extend his/her…
