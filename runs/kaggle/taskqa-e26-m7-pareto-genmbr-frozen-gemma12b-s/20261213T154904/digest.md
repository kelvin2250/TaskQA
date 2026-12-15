# Digest E26_m7_pareto_genmbr/frozen-gemma12b-s — 20261213T081340_E26_m7_pareto_genmbr_5245ffd7
Giả thuyết: Frozen s1337 MBR v2 backbone comparison. Smoke gate: verify exact model and adapter, RTX PRO 6000, four-language coverage, both BGE components and Wikipedia index.
Overrides: {"MODEL_NAME": "google/gemma-4-12B-it", "MODEL_HINT": "gemma-4-12b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "taskqa-e13-unimax-clean-v1-w5x1g412b", "EXEMPLAR_USE_BGE_M3": true, "RAG_PASSAGES_FILE": "wiki_cultural_4lang.jsonl", "RAG_TOP_K": 1, "RAG_MIN_SCORE": 16.0, "RAG_DEDUP_TOPO": true, "RAG_USE_BGE_RERANKER": true, "RAG_RERANK_MIN_PROB": 0.68, "GEN_MAX_BATCH": 96, "GEN_TOKENS_PER_BATCH": 114688, "SAMPLE_TOKENS_PER_BATCH": 81920, "SAMPLE_N_BY_LANG": {"as": 12, "hi": 5, "bn": 5, "en": 4}, "EVAL_DEV_TEST": false, "TRAIN": false, "MBR_GEN_SYNTH": false, "RUN_MODE": "smoke"} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 0 | 0.00h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 59.15** (`0.5915`) | BS-P 60.22 (`0.6022`) | BS-R 59.05 (`0.5905`) | R-1 34.39 (`0.3439`) | R-L 29.15 (`0.2915`) | METEOR 28.77 (`0.2877`) | BLEU 15.57 (`0.1557`) | Script 100.00% | Words pred/gold: 33.5/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 59.15 | 60.22 | 59.05

Theo Ngôn ngữ: as (n=12): F1 65.48 [P 65.0/R 66.5, scr 100.0%] | bn (n=12): F1 54.92 [P 59.6/R 52.0, scr 100.0%] | en (n=12): F1 63.20 [P 64.6/R 62.4, scr 100.0%] | hi (n=12): F1 52.99 [P 51.6/R 55.4, scr 100.0%]
Theo Vùng (lang_region): as_in: 65.48 (w=29/29) | bn_bd: 54.92 (w=34/63) | en_bd: 63.20 (w=39/48) | hi_in: 52.99 (w=31/25)
Theo Category (thấp -> cao): names: 48.5 | plants: 52.2 | immigration: 57.8 | literature: 74.4
Theo độ dài Gold (từ): 1-10: 51.60 (n=6) | 11-25: 62.35 (n=8) | 26-45: 62.80 (n=17) | 46+: 56.66 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 35.6 (P 31/R 43)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: भारत में सबसे अधिक रोजगार देने वाला उद्योग कृषि है। | Gold: चीनी उद्योग
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 36.7 (P 39/R 34)] Q: What is the property inheritance law in Bangladesh? | Pred: The law of inheritance in Bangladesh is governed by the Muslim Person… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 40.0 (P 51/R 33)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: এক নামে পাসপোর্ট দিয়ে ইতালি যাওয়া যায় না। | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 40.5 (P 34/R 49)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीजा प्रोसेसिंग में आमतौर पर 3-5 कार्य दिवस लगते हैं। | Gold: 30 दिन
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 43.8 (P 58/R 35)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে আমেরিকায় পৌঁছাতে প্রায় 20-24 ঘণ্টা সময় লাগে। | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [bn_bd_d0303d7c8dd1c36123276f1837e2bbcb | bn_bd | immigration | F1 45.6 (P 45/R 46)] Q: ই পাসপোর্ট দিয়ে কি করা যায়? | Pred: ই-পাসপোর্ট হল একটি মেশিন রিডেবল পাসপোর্ট যা আন্তর্জাতিক বেসামরিক এভিয… | Gold: ই-পাসপোর্টের সবচেয়ে বড় সুবিধা হচ্ছে এর মাধ্যমে ই-গেট ব্যবহার করে খু…
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 46.8 (P 57/R 40)] Q: What happens if you overstay? | Pred: If you overstay your visa in the United States, you will be considere… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 46.9 (P 43/R 51)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Visa on Arrival (VOA) in Bangladesh is for citizens of 39 countries. … | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [en_bd_5c02ec6f0dd2369bcdbdb18c6c647564 | en_bd | immigration | F1 47.1 (P 49/R 46)] Q: How do I extend an expired visa? | Pred: The extension period shall be equal to the duration of the basic visa… | Gold: A request for an extension of stay (EOS) is generally filed on a Peti…
- [hi_in_196a53d88133643b2205fff45f0e474c | hi_in | immigration | F1 47.2 (P 53/R 43)] Q: वीजा पाने के लिए आपकी उम्र कितनी होनी चाहिए? | Pred: वीजा के लिए न्यूनतम आयु 18 वर्ष है। | Gold: 14 वर्ष से कम उम्र के बच्चों की ओर से आवेदन कर सकते हैं,
