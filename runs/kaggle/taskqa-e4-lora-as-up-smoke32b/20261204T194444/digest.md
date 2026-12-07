# Digest E4_lora_as_up/smoke32b — 20261204T123452_E4_lora_as_up_65ea9b2b
Giả thuyết: Smoke Gate trên RTX PRO 6000 (96GB): xác nhận mount Kaggle Model Qwen2.5-32B-Instruct BF16 (~65GB) + grad_ckpt không OOM
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "Qwen/Qwen2.5-32B-Instruct", "MODEL_HINT": "32b-instruct"} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 2 | 0.03h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 52.39** (`0.5239`) | BS-P 53.99 (`0.5399`) | BS-R 51.75 (`0.5175`) | R-1 25.07 (`0.2507`) | R-L 20.11 (`0.2011`) | METEOR 18.40 (`0.1840`) | BLEU 6.63 (`0.0663`) | Script 100.00% | Words pred/gold: 30.9/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.0464 |   -   |   -   |   -  
2 | 1.1151 | 52.39 | 53.99 | 51.75

Theo Ngôn ngữ: as (n=12): F1 56.41 [P 59.5/R 54.2, scr 100.0%] | bn (n=12): F1 49.58 [P 54.3/R 46.3, scr 100.0%] | en (n=12): F1 53.81 [P 54.2/R 53.8, scr 100.0%] | hi (n=12): F1 49.76 [P 48.0/R 52.7, scr 100.0%]
Theo Vùng (lang_region): as_in: 56.41 (w=22/29) | bn_bd: 49.58 (w=26/63) | en_bd: 53.81 (w=43/48) | hi_in: 49.76 (w=33/25)
Theo Category (thấp -> cao): plants: 44.3 | names: 46.9 | immigration: 52.0 | literature: 60.6
Theo độ dài Gold (từ): 1-10: 42.44 (n=6) | 11-25: 60.90 (n=8) | 26-45: 53.68 (n=17) | 46+: 50.61 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [bn_bd_286d3c701158b2d994b1f104da8fb8cc | bn_bd | immigration | F1 35.4 (P 36/R 35)] Q: অন অ্যারাইভাল ভিসা কি? | Pred: আগমনের ভিসা (VOA) এবং ট্রানজিট ভিসা যুক্তরাজ্য এবং ইউরোপ, মার্কিন যুক… | Gold: অন অ্যারাভাল ভিসা হচ্ছে, এমন কিছু দেশে পৌছে ভিসা নেয়া, যে সব দেশে যে…
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 36.2 (P 35/R 37)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Only for the purpose of official duty, business, investment and touri… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 36.8 (P 28/R 52)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: 3 से 4 सप्ताह पहले आवेदन करें। हालाँकि वीज़ा की प्रक्रिया में केवल कु… | Gold: 30 दिन
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 37.4 (P 32/R 45)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: कैरियर और आईटी सेक्टर भारत में सबसे ज्यादा रोजगार देते हैं । | Gold: चीनी उद्योग
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 38.5 (P 39/R 38)] Q: What is the property inheritance law in Bangladesh? | Pred: Inheritance laws in Bangladesh are governed by personal laws based on… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 39.7 (P 45/R 35)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মান ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত আ… | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 42.4 (P 37/R 49)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में स्वास्थ्य देखभाल तीन स्तरों पर की जाती है - प्राथमिक, माध्यम… | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [as_in_300614f6af9d08ee4942d4766ca31836 | as_in | literature | F1 43.3 (P 43/R 43)] Q: অসমীয়া প্ৰযুক্তি কি? | Pred: অসমীয়া প্ৰযুক্তি এই পৰিভাৱণা অসমীয়া ভাষাৰ পৰা আহে। এই পৰিভাৱণা অসমী… | Gold: প্ৰযুক্তি, প্ৰযুক্তি হৈছে অসমীয়া ভাষাত "প্ৰযুক্তি"ৰ শীৰ্ষ অনুবাদ।
- [as_in_e36c42002b79b6e08f101264fe5ec6e3 | as_in | plants | F1 43.7 (P 51/R 38)] Q: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Pred: অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি এই সময়ত কৰুণ আছে। অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থ… | Gold: প্ৰাণীজগতৰ বৈচিত্ৰ্যৰ ক্ষেত্ৰত অসমত ১০ প্ৰজাতিৰ প্ৰাইমেট, ৮২০ৰো অধিক …
- [as_in_159bf694f42596d3a321232da2971f1c | as_in | plants | F1 44.2 (P 45/R 44)] Q: পৰিবেশ সংৰক্ষণৰ বাবে ব্যৱসায় কেন দায়ী class 11? | Pred: ব্যৱসায়ীসকলে পৰিৱেশ সংৰক্ষণৰ বাবে দায়ী কাৰণ তেওঁলোকে পৰিৱেশৰ সম্পদ … | Gold: উত্তৰঃ বিভিন্ন ব্যৱসায়িক কাম যেনে উৎপাদন, পৰিবহণ আৰু সামগ্ৰীৰ ব্যৱহা…
