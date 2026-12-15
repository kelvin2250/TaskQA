# Digest E26_m7_pareto_genmbr/frozen-ministral14b-s — 20261213T081436_E26_m7_pareto_genmbr_d884bb09
Giả thuyết: Frozen s1337 MBR v2 backbone comparison. Smoke gate: verify exact model and adapter, RTX PRO 6000, four-language coverage, both BGE components and Wikipedia index.
Overrides: {"MODEL_NAME": "mistralai/Ministral-3-14B-Instruct-2512-BF16", "MODEL_HINT": "ministral3-14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "taskqa-e13-unimax-clean-v1-w5x2min314b", "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 12, "hi": 5, "bn": 5, "en": 4}, "EVAL_DEV_TEST": false, "TRAIN": false, "MBR_GEN_SYNTH": false, "RUN_MODE": "smoke"} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 0 | 0.00h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 57.51** (`0.5751`) | BS-P 59.07 (`0.5907`) | BS-R 56.82 (`0.5682`) | R-1 32.44 (`0.3244`) | R-L 26.98 (`0.2698`) | METEOR 24.76 (`0.2476`) | BLEU 9.99 (`0.0999`) | Script 100.00% | Words pred/gold: 31.0/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 57.51 | 59.07 | 56.82

Theo Ngôn ngữ: as (n=12): F1 64.32 [P 66.8/R 62.5, scr 100.0%] | bn (n=12): F1 52.42 [P 56.9/R 49.0, scr 100.0%] | en (n=12): F1 62.06 [P 63.1/R 61.5, scr 100.0%] | hi (n=12): F1 51.25 [P 49.5/R 54.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 64.32 (w=23/29) | bn_bd: 52.42 (w=33/63) | en_bd: 62.06 (w=37/48) | hi_in: 51.25 (w=32/25)
Theo Category (thấp -> cao): names: 47.3 | immigration: 56.4 | plants: 56.5 | literature: 68.5
Theo độ dài Gold (từ): 1-10: 50.94 (n=6) | 11-25: 64.90 (n=8) | 26-45: 60.17 (n=17) | 46+: 53.69 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 30.0 (P 28/R 32)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: भारत में सबसे ज्यादा रोजगार देने वाला क्षेत्र कृषि है। | Gold: चीनी उद्योग
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 36.2 (P 35/R 37)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Only for the purpose of official duty, business, investment and touri… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.8 (P 28/R 52)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: 3 से 4 सप्ताह पहले आवेदन करें। हालाँकि वीज़ा की प्रक्रिया में केवल कु… | Gold: 30 दिन
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 42.3 (P 56/R 34)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকা যেতে গড়ে ১৫ ঘণ্টা ৩০ মিনিট সময় লাগে। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 44.4 (P 54/R 38)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মান ভিসা আপনি যদি জার্মানি পরিদর্শন করার পরিকল্পনা করেন, তাহলে আপ… | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [hi_in_a0b167cd091f7604dd6839523956f76f | hi_in | immigration | F1 46.0 (P 39/R 55)] Q: भारत में वीजा के लिए आवेदन करने में कितना पैसा लगता है? | Pred: भारत में वीज़ा आवेदन शुल्क भारत सरकार के लिए एकल-प्रवेश वीज़ा के लिए … | Gold: $155 और $150 से $320 का खर्च आता है।
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 46.2 (P 49/R 44)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: পাসপোর্ট ডাউনলোড করতে, পাসপোর্ট বিভাগের ওয়েবসাইটে যান এবং "অনলাইন সে… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [bn_bd_d0303d7c8dd1c36123276f1837e2bbcb | bn_bd | immigration | F1 46.2 (P 47/R 45)] Q: ই পাসপোর্ট দিয়ে কি করা যায়? | Pred: ই-পাসপোর্ট হল একটি পাসপোর্ট যার ভিতরে ডিজিটাল তথ্য রয়েছে এবং ডেটা পে… | Gold: ই-পাসপোর্টের সবচেয়ে বড় সুবিধা হচ্ছে এর মাধ্যমে ই-গেট ব্যবহার করে খু…
- [as_in_62d357170dd24dd2bd24e9b98e3c8bd3 | as_in | names | F1 46.3 (P 54/R 41)] Q: বল শব্দৰ অৰ্থ কি? | Pred: বল শব্দৰ অৰ্থ হৈছে বল বা শক্তি। | Gold: বল হৈছে এটা ভেক্টৰ পৰিমাণ, অৰ্থাৎ ইয়াৰ মাত্ৰা আৰু দিশ দুয়োটা থাকে। …
- [bn_bd_9a08d485c8278c3eebc35d08aedf2e80 | bn_bd | immigration | F1 46.7 (P 49/R 45)] Q: বাংলাদেশে পাসপোর্ট স্ট্যাটাস চেক? | Pred: আপনার ই পাসপোর্ট আবেদন প্রদত্ত হলে সেটি মোবাইলে এসএমএসের মাধ্যমে জানত… | Gold: আপনি www.dip.gov.bd-এ ক্লিক করে স্থিতি পরীক্ষা করতে পারেন , আপনাকে সে…
