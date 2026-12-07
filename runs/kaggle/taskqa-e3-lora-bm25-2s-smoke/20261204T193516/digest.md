# Digest E3_lora_bm25_2s/smoke — 20261204T122452_E3_lora_bm25_2s_0bc9e2b0
Giả thuyết: Pre-flight smoke verification v2 (GRAD_CKPT=True, MICRO_TOKENS=8192 on RTX PRO 6000)
Overrides: {"RUN_MODE": "smoke"} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 2 | 0.01h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 51.78** (`0.5178`) | BS-P 53.60 (`0.5360`) | BS-R 51.00 (`0.5100`) | R-1 25.31 (`0.2531`) | R-L 21.61 (`0.2161`) | METEOR 19.40 (`0.1940`) | BLEU 9.26 (`0.0926`) | Script 100.00% | Words pred/gold: 28.3/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.2316 |   -   |   -   |   -  
2 | 1.0091 | 51.78 | 53.60 | 51.00

Theo Ngôn ngữ: as (n=12): F1 55.86 [P 58.3/R 53.9, scr 100.0%] | bn (n=12): F1 46.92 [P 51.7/R 43.4, scr 100.0%] | en (n=12): F1 55.52 [P 58.0/R 53.8, scr 100.0%] | hi (n=12): F1 48.82 [P 46.4/R 53.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 55.86 (w=21/29) | bn_bd: 46.92 (w=29/63) | en_bd: 55.52 (w=35/48) | hi_in: 48.82 (w=29/25)
Theo Category (thấp -> cao): names: 43.6 | plants: 46.6 | immigration: 51.5 | literature: 59.1
Theo độ dài Gold (từ): 1-10: 47.49 (n=6) | 11-25: 56.79 (n=8) | 26-45: 54.20 (n=17) | 46+: 48.52 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [bn_bd_f294d5212f5490331697c2b87113b872 | bn_bd | immigration | F1 28.3 (P 31/R 26)] Q: বাংলাদেশে eb2 ভিসার জন্য কিভাবে আবেদন করব? | Pred: বাংলাদেশে এবং বাংলাদেশের বাইরে থেকে এবং এবং এবং এবং এবং এবং এবং এবং এ… | Gold: একটি EB-2 ভিসার জন্য আবেদন করার জন্য, আবেদনকারীকে প্রথমে ফর্ম I-140 ফ…
- [as_in_62d357170dd24dd2bd24e9b98e3c8bd3 | as_in | names | F1 34.7 (P 37/R 33)] Q: বল শব্দৰ অৰ্থ কি? | Pred: অসমীয়া শব্দৰ অৰ্থ কি? | Gold: বল হৈছে এটা ভেক্টৰ পৰিমাণ, অৰ্থাৎ ইয়াৰ মাত্ৰা আৰু দিশ দুয়োটা থাকে। …
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 35.9 (P 39/R 33)] Q: What is the property inheritance law in Bangladesh? | Pred: The property inheritance law in Bangladesh: Inheritance of property i… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 36.2 (P 35/R 37)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Only for the purpose of official duty, business, investment and touri… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.8 (P 28/R 52)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: 3 से 4 सप्ताह पहले आवेदन करें। हालाँकि वीज़ा की प्रक्रिया में केवल कु… | Gold: 30 दिन
- [hi_in_196a53d88133643b2205fff45f0e474c | hi_in | immigration | F1 38.2 (P 40/R 37)] Q: वीजा पाने के लिए आपकी उम्र कितनी होनी चाहिए? | Pred: स्टूडेंट वीज़ा की कोई आयु सीमा नहीं है | Gold: 14 वर्ष से कम उम्र के बच्चों की ओर से आवेदन कर सकते हैं,
- [as_in_e36c42002b79b6e08f101264fe5ec6e3 | as_in | plants | F1 39.6 (P 43/R 37)] Q: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Pred: ২০২২ চনত অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি এই প্ৰকাশ পাইছে: অসমৰ জৈৱ বৈচিত্ৰ… | Gold: প্ৰাণীজগতৰ বৈচিত্ৰ্যৰ ক্ষেত্ৰত অসমত ১০ প্ৰজাতিৰ প্ৰাইমেট, ৮২০ৰো অধিক …
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 39.7 (P 45/R 35)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মানি ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত … | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 40.3 (P 45/R 37)] Q: What happens if you overstay? | Pred: Staying beyond the period of time authorized, by the Department of Im… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 40.6 (P 36/R 46)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में चार स्तर की स्वास्थ्य देखभाल प्रणाली है। यह उपचार, रोग दूरकर… | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
