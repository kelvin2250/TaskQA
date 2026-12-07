# Digest E13_unimax_clean_v1/smokeg431b — 20261205T155814_E13_unimax_clean_v1_b4b74ec5
Giả thuyết: Wave 4 Multi-Architecture Smoke Gate #1 (RTX PRO 6000 96GB): verify ungated Apache-2.0 Gemma-4-31B-IT (262k SentencePiece vocab, vision/audio tower strip, softcap=30.0) + Engine v2.3 E13 NEFTune
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "google/gemma-4-31B-it", "MODEL_HINT": "gemma-4-31b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00012, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.01h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 52.58** (`0.5258`) | BS-P 53.55 (`0.5355`) | BS-R 52.70 (`0.5270`) | R-1 27.08 (`0.2708`) | R-L 22.43 (`0.2243`) | METEOR 21.72 (`0.2172`) | BLEU 11.89 (`0.1189`) | Script 100.00% | Words pred/gold: 33.0/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 3.0990 | 52.58 | 53.55 | 52.70

Theo Ngôn ngữ: as (n=12): F1 53.24 [P 54.7/R 52.3, scr 100.0%] | bn (n=12): F1 48.91 [P 53.2/R 45.8, scr 100.0%] | en (n=12): F1 58.48 [P 59.9/R 57.5, scr 100.0%] | hi (n=12): F1 49.69 [P 46.4/R 55.2, scr 100.0%]
Theo Vùng (lang_region): as_in: 53.24 (w=22/29) | bn_bd: 48.91 (w=31/63) | en_bd: 58.48 (w=42/48) | hi_in: 49.69 (w=38/25)
Theo Category (thấp -> cao): plants: 42.6 | names: 46.7 | immigration: 52.1 | literature: 62.2
Theo độ dài Gold (từ): 1-10: 41.93 (n=6) | 11-25: 56.21 (n=8) | 26-45: 54.13 (n=17) | 46+: 53.08 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 23.3 (P 18/R 32)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: 2021 में, भारत में 43.96 प्रतिशत कार्यबल कृषि में कार्यरत थे, जबकि कृ… | Gold: चीनी उद्योग
- [as_in_069603c8a26282077850bc0b613a46e5 | as_in | literature | F1 30.9 (P 33/R 29)] Q: অসম সাহিত্য সভাৰ প্ৰথম মহিলা সভাপতি কে নিৰ্বাচিত হৈছিল? | Pred: পদ্মনাথ গোহাঁই বৰুৱা de-facto | Gold: ১৯৫৭ চনত পদ্মশ্ৰী বঁটা আৰু ১৯৬৮ চনত সাহিত্য অকাডেমী বঁটা লাভ কৰে কবিত…
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 32.6 (P 26/R 44)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: विशेष मामलों को छोड़कर वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसो… | Gold: 30 दिन
- [as_in_159bf694f42596d3a321232da2971f1c | as_in | plants | F1 35.1 (P 35/R 35)] Q: পৰিবেশ সংৰক্ষণৰ বাবে ব্যৱসায় কেন দায়ী class 11? | Pred: পৰিবেশ সংৰক্ষণৰ বাবে ব্যৱসায় কেন দায়ী class ১১? | Gold: উত্তৰঃ বিভিন্ন ব্যৱসায়িক কাম যেনে উৎপাদন, পৰিবহণ আৰু সামগ্ৰীৰ ব্যৱহা…
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 36.0 (P 37/R 35)] Q: What is the property inheritance law in Bangladesh? | Pred: The property inheritance laws in Bangladesh: Grabbing lands under the… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_286d3c701158b2d994b1f104da8fb8cc | bn_bd | immigration | F1 36.1 (P 34/R 38)] Q: অন অ্যারাইভাল ভিসা কি? | Pred: আগমনের ভিসা (VOA) এবং ট্রানজিট ভিসা যুক্তরাজ্য এবং ইউরোপ, মার্কিন যুক… | Gold: অন অ্যারাভাল ভিসা হচ্ছে, এমন কিছু দেশে পৌছে ভিসা নেয়া, যে সব দেশে যে…
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 36.2 (P 35/R 37)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Only for the purpose of official duty, business, investment and touri… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 36.5 (P 42/R 32)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: A: বর্তমানে ১৯০টি দেশ ভিসা ছাড়াই ভ্রমণ করতে পারেন ইতালির নাগরিকরা। | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 39.2 (P 41/R 38)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: অনলাইন আবেদন করার পর আপনি আপনার আবেদনের কপিটি ডাউনলোড করতে পারবেন। তব… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [as_in_300614f6af9d08ee4942d4766ca31836 | as_in | literature | F1 40.4 (P 38/R 43)] Q: অসমীয়া প্ৰযুক্তি কি? | Pred: A: বৈজ্ঞানিক আৰু প্ৰযুক্তিগত বিকাশে সমাজ আৰু পৰিৱেশৰ ওপৰত যথেষ্ট প্ৰভ… | Gold: প্ৰযুক্তি, প্ৰযুক্তি হৈছে অসমীয়া ভাষাত "প্ৰযুক্তি"ৰ শীৰ্ষ অনুবাদ।
