# Digest E21_m3b_distill_export/w6m3bg431b — 20261207T223430_E21_m3b_distill_export_caafcaaf
Giả thuyết: Track B (M3b) Teacher Export on acc7: Gemma-4-31B W4-X3 generates gold-verified (Layer-9 BS-F1>=0.62, BS-R>=0.64, 100% digit lock) consensus targets STRICTLY on train_all (0% dev/dev_test)
Overrides: {"MODEL_NAME": "google/gemma-4-31B-it", "MODEL_HINT": "gemma-4-31b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LOAD_ADAPTER": "w4x3_gemma4_31b", "DISTILL_MAX_ITEMS": 6200, "DISTILL_AS_K": 3, "GEN_MAX_BATCH": 48, "GEN_TOKENS_PER_BATCH": 49152, "SAMPLE_TOKENS_PER_BATCH": 24576} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 0 | 0.00h

**Dev 2B-All (Macro 4-lang): BS-F1 58.66** (`0.5866`) | BS-P 60.97 (`0.6097`) | BS-R 57.50 (`0.5750`) | R-1 33.71 (`0.3371`) | R-L 28.86 (`0.2886`) | METEOR 26.30 (`0.2630`) | BLEU 13.94 (`0.1394`) | Script 100.00% | Words pred/gold: 27.9/40.8 (n=64)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
0 |    -   | 58.66 | 60.97 | 57.50

Theo Ngôn ngữ: as (n=16): F1 63.82 [P 65.8/R 62.5, scr 100.0%] | bn (n=16): F1 57.20 [P 62.9/R 53.1, scr 100.0%] | en (n=16): F1 61.27 [P 64.4/R 59.1, scr 100.0%] | hi (n=16): F1 52.34 [P 50.8/R 55.3, scr 100.0%]
Theo Vùng (lang_region): as_in: 63.82 (w=26/29) | bn_bd: 57.20 (w=27/59) | en_bd: 61.27 (w=33/50) | hi_in: 52.34 (w=26/25)
Theo Category (thấp -> cao): names: 47.4 | immigration: 57.6 | plants: 59.6 | literature: 70.1
Theo độ dài Gold (từ): 1-10: 43.80 (n=7) | 11-25: 67.36 (n=10) | 26-45: 61.99 (n=27) | 46+: 55.00 (n=20)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 33.2 (P 25/R 48)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीज़ा की प्रक्रिया में केवल कुछ ही दिन लग सकते हैं, लेकिन कभी-कभी इसम… | Gold: 30 दिन
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 34.1 (P 30/R 40)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कृषि क्षेत्र भारत में सबसे अधिक रोजगार प्रदान करता है। | Gold: चीनी उद्योग
- [hi_in_ef7e2597197c71fc9f662cef86aaefcb | hi_in | immigration | F1 34.4 (P 32/R 36)] Q: दुबई का 5 साल का वीजा कितने का है? | Pred: दुबई 5 साल का वीजा शुल्क AED 1,000 (लगभग INR 22,684) है। | Gold: INR 4076.
- [hi_in_d87ac9438cd8db0555b5ea626845ad9f | hi_in | immigration | F1 35.5 (P 37/R 34)] Q: कनाडा जाने के लिए क्या क्या डॉक्यूमेंट चाहिए? | Pred: पासपोर्ट वीजा आवेदन पत्र फोटो वित्तीय प्रमाण प्रवेश अनुमति पत्र (LOA) | Gold: वैध पासपोर्ट के बिना, आप भारत या किसी अन्य भारत से कनाडा में प्रवास न…
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 36.2 (P 35/R 37)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Only for the purpose of official duty, business, investment and touri… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 37.9 (P 39/R 37)] Q: What is the property inheritance law in Bangladesh? | Pred: The law of inheritance in Bangladesh is based on the Sharia Law for M… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_ed08096adf049cebefa7634a090167ba | bn_bd | immigration | F1 43.3 (P 50/R 38)] Q: ইউরোপ ভিসা কত টাকা? | Pred: ইউরোপের ভিসা ফি কত? ইউরোপিয়ান ইউনিয়নের (ইইউ) সদস্য দেশগুলোর জন্য ভি… | Gold: ইউরোপে কাজের ভিসা পাওয়ার জন্য নিম্নলিখিত খরচ করতে হয়: ১. পাসপোর্ট -…
- [en_bd_b0af926add85125f24af47ad83af4ee0 | en_bd | immigration | F1 43.4 (P 49/R 39)] Q: Can a tourist visa be extended in Bangladesh? | Pred: The tourist visa can be extended for a maximum of 90 days. | Gold: According to Visa Rules-2006 If any foreigner wants to extend his/her…
- [bn_bd_4382322253b0ca96f40fccf7d44a928a | bn_bd | immigration | F1 44.4 (P 58/R 36)] Q: বাংলাদেশ থেকে আমেরিকা যেতে কত সময় লাগে? | Pred: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে ফ্লাইটে কত সময় লাগে? বাংলাদেশ থে… | Gold: বাংলাদেশ থেকে মার্কিন যুক্তরাষ্ট্রে সমুদ্রের মালবাহী মালামাল যাইহোক, …
- [as_in_fe4bdb18ca42865b3bffed3074028330 | as_in | names | F1 44.6 (P 42/R 48)] Q: অসমৰ প্ৰধান সংস্কৃতি কি? | Pred: অসমৰ জনসাধাৰণ মংগোলয়ড, ভাৰত-বাৰ্মিজ, ভাৰত-ইৰাণী আৰু আৰিয়ান আদি বিভি… | Gold: সত্ৰীয়া নৃত্য অসমৰ ধৰ্মীয় আৰু সাংস্কৃতিক গাঁথনিৰ ভেটি সত্ৰীয়া সংস্…
