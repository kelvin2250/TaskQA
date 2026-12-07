# Digest E13_unimax_clean_v1/smokeq3527b — 20261205T182540_E13_unimax_clean_v1_17b30f11
Giả thuyết: Wave 4 Multi-Architecture Smoke & Latency Gate #4 (RTX PRO 6000 96GB): benchmark Qwen3.5-27B (201 langs, Hybrid DeltaNet+Attention) step time on Kaggle offline container without flash-linear-attention/causal_conv1d before enabling W4-X4
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "Qwen/Qwen3.5-27B", "MODEL_HINT": "qwen3.5-27b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LORA_TARGETS": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"], "METHOD": "neftune", "LEARNING_RATE": 0.00014, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.01h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 55.17** (`0.5517`) | BS-P 55.54 (`0.5554`) | BS-R 56.03 (`0.5603`) | R-1 29.07 (`0.2907`) | R-L 24.01 (`0.2401`) | METEOR 24.02 (`0.2402`) | BLEU 12.72 (`0.1272`) | Script 100.00% | Words pred/gold: 43.1/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.4732 | 55.17 | 55.54 | 56.03

Theo Ngôn ngữ: as (n=12): F1 60.96 [P 62.8/R 59.7, scr 100.0%] | bn (n=12): F1 50.27 [P 52.0/R 49.8, scr 100.0%] | en (n=12): F1 58.54 [P 60.1/R 57.6, scr 100.0%] | hi (n=12): F1 50.91 [P 47.2/R 57.0, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.96 (w=26/29) | bn_bd: 50.27 (w=48/63) | en_bd: 58.54 (w=46/48) | hi_in: 50.91 (w=52/25)
Theo Category (thấp -> cao): plants: 49.2 | names: 50.5 | immigration: 53.8 | literature: 68.3
Theo độ dài Gold (từ): 1-10: 43.61 (n=6) | 11-25: 61.98 (n=8) | 26-45: 57.16 (n=17) | 46+: 54.06 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 23.3 (P 18/R 32)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: 2021 में, भारत में 43.96 प्रतिशत कार्यबल कृषि में कार्यरत थे, जबकि कृ… | Gold: चीनी उद्योग
- [bn_bd_ec2085b75d80e8051456c1ec4ec27d71 | bn_bd | immigration | F1 30.5 (P 42/R 24)] Q: পাসপোর্ট ডেলিভারি ট্র্যাকিং? | Pred: পাসপোর্ট ডেলিভারি ট্র্যাকিং? | Gold: আপনি যদি আপনার পাসপোর্টের জন্য ব্যক্তিগতভাবে বা ডাকযোগে আবেদন করেন, আ…
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 32.6 (P 26/R 44)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: विशेष मामलों को छोड़कर वीज़ा जारी करने के लिए न्यूनतम तीन कार्य दिवसो… | Gold: 30 दिन
- [en_bd_db597eeca24517c304c77437f00d656b | en_bd | immigration | F1 36.2 (P 35/R 37)] Q: Can I get a visa on arrival in Bangladesh? | Pred: Only for the purpose of official duty, business, investment and touri… | Gold: You may be able to apply for a visa on arrival at Dhaka airport. You …
- [bn_bd_286d3c701158b2d994b1f104da8fb8cc | bn_bd | immigration | F1 36.6 (P 35/R 38)] Q: অন অ্যারাইভাল ভিসা কি? | Pred: অন এরাইভাল ভিসা (VOA) এবং ট্রানজিট ভিসা যুক্তরাজ্য এবং ইউরোপ, মার্কিন… | Gold: অন অ্যারাভাল ভিসা হচ্ছে, এমন কিছু দেশে পৌছে ভিসা নেয়া, যে সব দেশে যে…
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 40.4 (P 44/R 37)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: না, এক নামে পাসপোর্ট দিয়ে ইতালি যাওয়া যায় না। এক নামে পাসপোর্ট হলো… | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
- [as_in_e36c42002b79b6e08f101264fe5ec6e3 | as_in | plants | F1 40.5 (P 48/R 35)] Q: বৰ্তমান অসমৰ জৈৱ বৈচিত্ৰ্যৰ স্থিতি কি? | Pred: অসমৰ জৈৱ বৈচিত্ৰ্যৰ পৰিস্থিতি অত্যন্ত সংবেদনশীল। | Gold: প্ৰাণীজগতৰ বৈচিত্ৰ্যৰ ক্ষেত্ৰত অসমত ১০ প্ৰজাতিৰ প্ৰাইমেট, ৮২০ৰো অধিক …
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 41.1 (P 45/R 38)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মানি ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত … | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [hi_in_cd284396ca79aed1c9691e3535d84e76 | hi_in | immigration | F1 42.2 (P 33/R 58)] Q: भारत में स्वास्थ्य देखभाल कितने स्तर पर की जाती है? | Pred: भारत में स्वास्थ्य देखभाल तीन स्तरों पर की जाती है: प्राथमिक, माध्यमि… | Gold: प्राथमिक, माध्यमिक, तृतीयक और चतुर्धातुक
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 43.6 (P 43/R 44)] Q: What is the property inheritance law in Bangladesh? | Pred: The property inheritance law in Bangladesh is governed by the Muslim … | Gold: If the intestate's father is dead, but the intestate's mother is livi…
