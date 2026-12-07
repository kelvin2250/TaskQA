# Digest E4_lora_as_up/smoke14b — 20261204T122849_E4_lora_as_up_66149752
Giả thuyết: Smoke Gate trên RTX PRO 6000 (96GB): xác nhận mount Kaggle Model Qwen2.5-14B-Instruct BF16 + LoRA VRAM guard
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "Qwen/Qwen2.5-14B-Instruct", "MODEL_HINT": "14b-instruct"} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 2 | 0.02h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 52.63** (`0.5263`) | BS-P 53.56 (`0.5356`) | BS-R 52.61 (`0.5261`) | R-1 25.49 (`0.2549`) | R-L 21.58 (`0.2158`) | METEOR 19.42 (`0.1942`) | BLEU 7.79 (`0.0779`) | Script 100.00% | Words pred/gold: 32.8/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.0561 |   -   |   -   |   -  
2 | 1.1405 | 52.63 | 53.56 | 52.61

Theo Ngôn ngữ: as (n=12): F1 55.19 [P 55.8/R 54.9, scr 100.0%] | bn (n=12): F1 47.98 [P 52.1/R 45.0, scr 100.0%] | en (n=12): F1 59.16 [P 59.3/R 59.7, scr 100.0%] | hi (n=12): F1 48.21 [P 47.0/R 50.8, scr 100.0%]
Theo Vùng (lang_region): as_in: 55.19 (w=22/29) | bn_bd: 47.98 (w=27/63) | en_bd: 59.16 (w=51/48) | hi_in: 48.21 (w=31/25)
Theo Category (thấp -> cao): plants: 45.4 | names: 47.0 | immigration: 52.7 | literature: 57.5
Theo độ dài Gold (từ): 1-10: 44.35 (n=6) | 11-25: 61.85 (n=8) | 26-45: 52.27 (n=17) | 46+: 51.59 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 34.3 (P 26/R 49)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीजा प्रक्रिया के लिए अधिकतम 15 दिन लग सकते हैं। इसके बाद आवेदक को वी… | Gold: 30 दिन
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 34.4 (P 27/R 47)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: इंटरनेट बिजनेस, एप्प डेवलपमेंट, आईटी और इंटरनेट सेवाओं के अन्य उद्योग… | Gold: चीनी उद्योग
- [bn_bd_286d3c701158b2d994b1f104da8fb8cc | bn_bd | immigration | F1 35.4 (P 36/R 35)] Q: অন অ্যারাইভাল ভিসা কি? | Pred: আগমনের ভিসা (VOA) এবং ট্রানজিট ভিসা যুক্তরাজ্য এবং ইউরোপ, মার্কিন যুক… | Gold: অন অ্যারাভাল ভিসা হচ্ছে, এমন কিছু দেশে পৌছে ভিসা নেয়া, যে সব দেশে যে…
- [hi_in_a0b167cd091f7604dd6839523956f76f | hi_in | immigration | F1 35.7 (P 34/R 38)] Q: भारत में वीजा के लिए आवेदन करने में कितना पैसा लगता है? | Pred: भारत के अन्य देशों के लिए वीजा के लिए आवेदन करने का शुल्क विभिन्न है।… | Gold: $155 और $150 से $320 का खर्च आता है।
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 38.5 (P 31/R 50)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Visa on Arrival facility is available at all international airports a… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 39.0 (P 34/R 46)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में स्वास्थ्य देखभाल प्रणाली तीन स्तरों पर की जाती है - ग्रामीण,… | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 39.1 (P 40/R 38)] Q: What is the property inheritance law in Bangladesh? | Pred: The law of inheritance in Bangladesh is governed by the Muslim Family… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_f294d5212f5490331697c2b87113b872 | bn_bd | immigration | F1 39.4 (P 41/R 38)] Q: বাংলাদেশে eb2 ভিসার জন্য কিভাবে আবেদন করব? | Pred: আপনি বাংলাদেশে এবিসি এন্ড কোম্পানি লিমিটেড (এবিসি এন্ড কোম্পানি) দ্বা… | Gold: একটি EB-2 ভিসার জন্য আবেদন করার জন্য, আবেদনকারীকে প্রথমে ফর্ম I-140 ফ…
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 39.7 (P 45/R 35)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মান ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত আ… | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [hi_in_196a53d88133643b2205fff45f0e474c | hi_in | immigration | F1 40.3 (P 41/R 40)] Q: वीजा पाने के लिए आपकी उम्र कितनी होनी चाहिए? | Pred: वीजा पाने के लिए आपकी उम्र कितनी होनी चाहिए इसका निर्धारण वीजा के लिए… | Gold: 14 वर्ष से कम उम्र के बच्चों की ओर से आवेदन कर सकते हैं,
