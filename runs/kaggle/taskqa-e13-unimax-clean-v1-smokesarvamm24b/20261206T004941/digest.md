# Digest E13_unimax_clean_v1/smokesarvamm24b — 20261205T174700_E13_unimax_clean_v1_98819034
Giả thuyết: Wave 4 Multi-Architecture Smoke Gate #3 (RTX PRO 6000 96GB): verify Sarvam-M-24B Dense Mistral Indic Specialist (MistralForCausalLM 23.6B, 3-part symlink assembly, fix_mistral_regex=True, 100% native SDPA) + Engine v2.3 E13 NEFTune
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "sarvamai/sarvam-m", "MODEL_HINT": "sarvam-m", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00015, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.01h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 50.54** (`0.5054`) | BS-P 50.46 (`0.5046`) | BS-R 52.05 (`0.5205`) | R-1 22.26 (`0.2226`) | R-L 17.43 (`0.1743`) | METEOR 17.41 (`0.1741`) | BLEU 9.02 (`0.0902`) | Script 95.83% | Words pred/gold: 48.0/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.8847 | 50.54 | 50.46 | 52.05

Theo Ngôn ngữ: as (n=12): F1 57.16 [P 58.7/R 56.9, scr 100.0%] | bn (n=12): F1 49.52 [P 53.6/R 46.8, scr 100.0%] | en (n=12): F1 47.12 [P 46.1/R 49.2, scr 83.3%] | hi (n=12): F1 48.36 [P 43.5/R 55.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 57.16 (w=23/29) | bn_bd: 49.52 (w=49/63) | en_bd: 47.12 (w=47/48) | hi_in: 48.36 (w=72/25)
Theo Category (thấp -> cao): plants: 44.5 | immigration: 49.0 | names: 52.2 | literature: 62.6
Theo độ dài Gold (từ): 1-10: 40.75 (n=6) | 11-25: 59.54 (n=8) | 26-45: 48.94 (n=17) | 46+: 51.36 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 24.3 (P 20/R 30)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: जैसे-जैसे अर्थव्यवस्था विकसित होती है, कृषि में काम करने वाले भारतीयो… | Gold: चीनी उद्योग
- [en_bd_15c728a4ea1b22141cd81c0b4a0902c6 | en_bd | immigration | F1 28.2 (P 22/R 40)] Q: What is proof of employment for US visa application? | Pred: Proof of employment के लिए आपको अपने वर्तमान नियोक्ता से एक पत्र प्रा… | Gold: This can include evidence of current employment or self-employment, r…
- [en_bd_a9902c2ca913cccc439a3dba6ceb19ac | en_bd | immigration | F1 28.4 (P 26/R 31)] Q: Is dual citizenship allowed in Bangladesh? | Pred: According্তে বাংলাদেশের সংবিধানের অনুচ্ছেদ 2B, কোনও বাংলাদেশি নাগরিক … | Gold: According to Clause (2) of Article 2B of the Bangladesh Citizenship (…
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 32.6 (P 26/R 44)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: विशेष मामलों को छोड़कर वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसो… | Gold: 30 दिन
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 35.2 (P 39/R 32)] Q: What is the property inheritance law in Bangladesh? | Pred: Inheritance laws in Bangladesh are governed by the Succession Act of … | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [as_in_159bf694f42596d3a321232da2971f1c | as_in | plants | F1 35.4 (P 37/R 34)] Q: পৰিবেশ সংৰক্ষণৰ বাবে ব্যৱসায় কেন দায়ী class 11? | Pred: পৰিবেশ সংৰক্ষণৰ বাবে ব্যৱসায় কেন দায়ী class ১১ | Gold: উত্তৰঃ বিভিন্ন ব্যৱসায়িক কাম যেনে উৎপাদন, পৰিবহণ আৰু সামগ্ৰীৰ ব্যৱহা…
- [as_in_300614f6af9d08ee4942d4766ca31836 | as_in | literature | F1 39.0 (P 33/R 47)] Q: অসমীয়া প্ৰযুক্তি কি? | Pred: অসমীয়া প্ৰযুক্তি হৈছে অসমৰ আপাততীয়াৰ কৃষি, মাছ চাষ, বনজীৱন, খাদ্য আ… | Gold: প্ৰযুক্তি, প্ৰযুক্তি হৈছে অসমীয়া ভাষাত "প্ৰযুক্তি"ৰ শীৰ্ষ অনুবাদ।
- [en_bd_8573ad2fc7608e5c38ec4493361cea1b | en_bd | immigration | F1 39.3 (P 35/R 45)] Q: Is no visa required on arrival in Bangladesh? | Pred: A: Yes, citizens of the following countries can enter Bangladesh with… | Gold: Foreign citizens (except SAARC countries) of Bangladeshi origin along…
- [as_in_e36c42002b79b6e08f101264fe5ec6e3 | as_in | plants | F1 40.1 (P 49/R 34)] Q: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Pred: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Gold: প্ৰাণীজগতৰ বৈচিত্ৰ্যৰ ক্ষেত্ৰত অসমত ১০ প্ৰজাতিৰ প্ৰাইমেট, ৮২০ৰো অধিক …
- [hi_in_196a53d88133643b2205fff45f0e474c | hi_in | immigration | F1 41.0 (P 35/R 50)] Q: वीजा पाने के लिए आपकी उम्र कितनी होनी चाहिए? | Pred: अठारह साल के ऊपर हो जाने के बाद ही देश या विदेश में नौकरी कर सकते हो।… | Gold: 14 वर्ष से कम उम्र के बच्चों की ओर से आवेदन कर सकते हैं,
