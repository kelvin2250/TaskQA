# Digest E26_m7_pareto_genmbr/w6cm7trbanch-dtsmoke — 20261212T164420_E26_m7_pareto_genmbr_bc2f3e3e
Giả thuyết: Frozen-run Dev-test reporting. Stop on failed smoke, artifact mismatch, or incomplete four-language predictions.
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 16, "hi": 6, "bn": 6, "en": 5}, "MBR_GEN_SYNTH": false, "EVAL_DEV_TEST": true, "LOAD_ADAPTER": "", "MERGE_ADAPTERS": ["w5x3_krutrim2_12b", "w6m2a_kru_s2027", "w6m3a_kru_s3407", "w6m4a_kru_s4099", "w6m3bs1_kru_s5150"], "MERGE_WEIGHTS": [0.52, 0.14, 0.06, 0.14, 0.14], "MERGE_METHOD": "iso_c", "NORM_PRESERVE": false, "MERGE_LAMBDA": 1.0, "RUN_MODE": "smoke", "SEAL_DEV_TEST": true} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 0 | 0.00h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 58.94** (`0.5894`) | BS-P 60.58 (`0.6058`) | BS-R 58.25 (`0.5825`) | R-1 34.97 (`0.3497`) | R-L 29.07 (`0.2907`) | METEOR 26.70 (`0.2670`) | BLEU 14.50 (`0.1450`) | Script 100.00% | Words pred/gold: 31.8/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 58.94 | 60.58 | 58.25

Theo Ngôn ngữ: as (n=12): F1 68.91 [P 71.5/R 67.2, scr 100.0%] | bn (n=12): F1 52.02 [P 57.7/R 47.8, scr 100.0%] | en (n=12): F1 64.01 [P 64.2/R 64.3, scr 100.0%] | hi (n=12): F1 50.81 [P 48.8/R 53.6, scr 100.0%]
Theo Vùng (lang_region): as_in: 68.91 (w=24/29) | bn_bd: 52.02 (w=30/63) | en_bd: 64.01 (w=45/48) | hi_in: 50.81 (w=28/25)
Theo Category (thấp -> cao): names: 48.3 | immigration: 56.4 | plants: 60.7 | literature: 77.1
Theo độ dài Gold (từ): 1-10: 50.91 (n=6) | 11-25: 62.92 (n=8) | 26-45: 63.92 (n=17) | 46+: 54.91 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 34.8 (P 32/R 38)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे बड़ा रोजगार क्षेत्र है। | Gold: चीनी उद्योग
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.2 (P 29/R 47)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसों की आवश्यकता होती है। | Gold: 30 दिन
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 42.8 (P 45/R 41)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: পাসপোর্ট আবেদন ফরম ডাউনলোড করতে, আপনি বাংলাদেশ পাসপোর্ট অফিসের অফিসিয… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 43.6 (P 43/R 45)] Q: What is the property inheritance law in Bangladesh? | Pred: Inheritance law in Bangladesh is governed by the Muslim Personal Law … | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [as_in_62d357170dd24dd2bd24e9b98e3c8bd3 | as_in | names | F1 43.9 (P 52/R 38)] Q: বল শব্দৰ অৰ্থ কি? | Pred: বল শব্দৰ অৰ্থ হৈছে শক্তি। | Gold: বল হৈছে এটা ভেক্টৰ পৰিমাণ, অৰ্থাৎ ইয়াৰ মাত্ৰা আৰু দিশ দুয়োটা থাকে। …
- [bn_bd_af947a4bcbcc91f8baa4b7f75e2a9814 | bn_bd | immigration | F1 44.5 (P 54/R 38)] Q: জার্মানিতে কোন কাজের সুযোগ বেশি? | Pred: জার্মানিতে সবচেয়ে বেশি চাহিদা রয়েছে এমন কিছু পেশার মধ্যে রয়েছে ইঞ্… | Gold: জার্মানিতে আইটি এবং সফটওয়্যারের চাকরি আইটি সেক্টরে চাকরি পেতে, একজনে…
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 44.9 (P 62/R 35)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: ঢাকা থেকে নিউ ইয়র্ক যেতে প্রায় 15 ঘন্টা সময় লাগে। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 45.7 (P 51/R 42)] Q: What happens if you overstay? | Pred: Staying beyond the period of time authorized, by the Department of Ho… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [bn_bd_9a08d485c8278c3eebc35d08aedf2e80 | bn_bd | immigration | F1 46.7 (P 49/R 45)] Q: বাংলাদেশে পাসপোর্ট স্ট্যাটাস চেক? | Pred: আপনার ই পাসপোর্ট আবেদন প্রদত্ত হলে সেটি মোবাইলে এসএমএসের মাধ্যমে জানত… | Gold: আপনি www.dip.gov.bd-এ ক্লিক করে স্থিতি পরীক্ষা করতে পারেন , আপনাকে সে…
- [hi_in_a0b167cd091f7604dd6839523956f76f | hi_in | immigration | F1 47.1 (P 41/R 55)] Q: भारत में वीजा के लिए आवेदन करने में कितना पैसा लगता है? | Pred: भारत के लिए पर्यटक वीज़ा की लागत 100 डॉलर है और इसे एकल-प्रवेश या बहु… | Gold: $155 और $150 से $320 का खर्च आता है।
