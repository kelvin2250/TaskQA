# Digest E4_lora_as_up/smoke — 20261204T122558_E4_lora_as_up_b898a2cb
Giả thuyết: Smoke Gate trên RTX PRO 6000 (96GB): xác nhận Qwen2.5-7B offline + bộ chấm Layer-9 BERTScore & csebuetnlp normalizer
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "Qwen/Qwen2.5-7B-Instruct", "MODEL_HINT": "qwen25-7b-instruct"} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 2 | 0.01h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 51.09** (`0.5109`) | BS-P 52.23 (`0.5223`) | BS-R 50.91 (`0.5091`) | R-1 22.64 (`0.2264`) | R-L 18.60 (`0.1860`) | METEOR 17.61 (`0.1761`) | BLEU 6.89 (`0.0689`) | Script 100.00% | Words pred/gold: 29.1/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1398 |   -   |   -   |   -  
2 | 1.2689 | 51.09 | 52.23 | 50.91

Theo Ngôn ngữ: as (n=12): F1 51.31 [P 52.2/R 50.9, scr 100.0%] | bn (n=12): F1 45.13 [P 48.5/R 42.5, scr 100.0%] | en (n=12): F1 56.22 [P 58.5/R 54.4, scr 100.0%] | hi (n=12): F1 51.71 [P 49.7/R 55.8, scr 100.0%]
Theo Vùng (lang_region): as_in: 51.31 (w=25/29) | bn_bd: 45.13 (w=29/63) | en_bd: 56.22 (w=33/48) | hi_in: 51.71 (w=30/25)
Theo Category (thấp -> cao): names: 43.4 | plants: 45.2 | literature: 50.9 | immigration: 52.0
Theo độ dài Gold (từ): 1-10: 49.38 (n=6) | 11-25: 55.30 (n=8) | 26-45: 52.83 (n=17) | 46+: 47.98 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [bn_bd_f294d5212f5490331697c2b87113b872 | bn_bd | immigration | F1 29.1 (P 31/R 27)] Q: বাংলাদেশে eb2 ভিসার জন্য কিভাবে আবেদন করব? | Pred: বাংলাদেশে এবং বাংলাদেশের বাইরে থেকে এবং একই সাথে এবং একই সাথে এবং এবং… | Gold: একটি EB-2 ভিসার জন্য আবেদন করার জন্য, আবেদনকারীকে প্রথমে ফর্ম I-140 ফ…
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.8 (P 28/R 52)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: 3 से 4 सप्ताह पहले आवेदन करें। हालाँकि वीज़ा की प्रक्रिया में केवल कु… | Gold: 30 दिन
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 37.2 (P 32/R 44)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: स्वास्थ्य देखभाल के चार स्तर शाहरी राज्य राष्ट्रीय विश्वविद्यालयीय और… | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 38.8 (P 47/R 33)] Q: What happens if you overstay? | Pred: If you overstay your visa, you can be fined and deported. You might a… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [as_in_62d357170dd24dd2bd24e9b98e3c8bd3 | as_in | names | F1 39.0 (P 39/R 39)] Q: বল শব্দৰ অৰ্থ কি? | Pred: বল শব্দৰ অৰ্থ কোনো কথাৰ মূল বা প্ৰাচীন অৰ্থ কোনো কথাৰ মূল বা প্ৰাচীন … | Gold: বল হৈছে এটা ভেক্টৰ পৰিমাণ, অৰ্থাৎ ইয়াৰ মাত্ৰা আৰু দিশ দুয়োটা থাকে। …
- [as_in_e36c42002b79b6e08f101264fe5ec6e3 | as_in | plants | F1 39.6 (P 43/R 37)] Q: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Pred: ২০২২ চনত অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি এই প্ৰকাশ পাইছে: অসমৰ জৈৱ বৈচিত্ৰ… | Gold: প্ৰাণীজগতৰ বৈচিত্ৰ্যৰ ক্ষেত্ৰত অসমত ১০ প্ৰজাতিৰ প্ৰাইমেট, ৮২০ৰো অধিক …
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 39.7 (P 45/R 35)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মান ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত আ… | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 40.1 (P 41/R 39)] Q: What is the property inheritance law in Bangladesh? | Pred: The property inheritance law in Bangladesh: Inheritance of property i… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_ec2085b75d80e8051456c1ec4ec27d71 | bn_bd | immigration | F1 41.5 (P 49/R 36)] Q: পাসপোর্ট ডেলিভারি ট্র্যাকিং? | Pred: পাসপোর্ট ডেলিভারি ট্র্যাকিং একটি অনলাইন সিস্টেম যা আপনার পাসপোর্ট ডেল… | Gold: আপনি যদি আপনার পাসপোর্টের জন্য ব্যক্তিগতভাবে বা ডাকযোগে আবেদন করেন, আ…
- [en_bd_8573ad2fc7608e5c38ec4493361cea1b | en_bd | immigration | F1 42.3 (P 47/R 38)] Q: Is no visa required on arrival in Bangladesh? | Pred: No, it is not. You need to apply for a visa before your arrival. | Gold: Foreign citizens (except SAARC countries) of Bangladeshi origin along…
