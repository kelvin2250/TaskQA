# Digest E13_unimax_clean_v1/smokesarvam30b — 20261205T165356_E13_unimax_clean_v1_9f44f4f1
Giả thuyết: Wave 4 Multi-Architecture Smoke Gate #2 (RTX PRO 6000 96GB): verify Sarvam-30B Sovereign Indic MoE (22 Indian langs incl. as/bn/hi + en, 262k vocab, 1-sync sorted-token training dispatch, prefill VRAM guard) + Engine v2.3 E13 NEFTune
Overrides: {"RUN_MODE": "smoke", "MODEL_NAME": "sarvamai/sarvam-30b", "MODEL_HINT": "sarvam-30b", "TRUST_REMOTE_CODE": true, "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LORA_TARGETS": ["query_key_value", "dense", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj"], "METHOD": "neftune", "LEARNING_RATE": 0.00016, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: smoke | subtask: 2B | epoch 1 | 0.01h
**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**

**Dev 2B-All (Macro 4-lang): BS-F1 51.12** (`0.5112`) | BS-P 52.10 (`0.5210`) | BS-R 51.35 (`0.5135`) | R-1 22.44 (`0.2244`) | R-L 16.75 (`0.1675`) | METEOR 14.66 (`0.1466`) | BLEU 3.76 (`0.0376`) | Script 100.00% | Words pred/gold: 33.4/41.3 (n=48)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 2.3272 | 51.12 | 52.10 | 51.35

Theo Ngôn ngữ: as (n=12): F1 48.78 [P 49.1/R 49.8, scr 100.0%] | bn (n=12): F1 49.57 [P 54.0/R 46.0, scr 100.0%] | en (n=12): F1 54.82 [P 56.2/R 54.7, scr 100.0%] | hi (n=12): F1 51.29 [P 49.1/R 54.8, scr 100.0%]
Theo Vùng (lang_region): as_in: 48.78 (w=24/29) | bn_bd: 49.57 (w=28/63) | en_bd: 54.82 (w=53/48) | hi_in: 51.29 (w=29/25)
Theo Category (thấp -> cao): names: 47.8 | plants: 50.1 | literature: 50.5 | immigration: 51.5
Theo độ dài Gold (từ): 1-10: 45.44 (n=6) | 11-25: 50.33 (n=8) | 26-45: 52.29 (n=17) | 46+: 52.31 (n=17)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_df4922dc5cdf12899cbd8931063250ca | hi_in | immigration | F1 25.1 (P 21/R 31)] Q: भारत में कौन सा उद्योग सबसे ज्यादा रोजगार देता है? | Pred: 2019 में, भारत के कुल कार्यबल का 43.5% हिस्सा कृषि क्षेत्र से जुड़ा थ… | Gold: चीनी उद्योग
- [as_in_63d012a851fea12020cce7bb9dba4460 | as_in | immigration | F1 36.3 (P 45/R 30)] Q: অসমৰ মাটি কি প্ৰকাৰৰ? | Pred: অসমৰ মাটি কিমান প্ৰকাৰে? | Gold: অসমৰ মাটিক মোটামুটিকৈ চাৰিটা মূল গোটত ভাগ কৰিব পাৰি, যেনে- জলজ মাটি, …
- [hi_in_1c7a67d1ed2ff36925bad5e92ed134ea | hi_in | immigration | F1 39.3 (P 34/R 47)] Q: वीजा मिलने में कितने दिन लगते हैं? | Pred: वीजा प्रोसेसिंग में आमतौर पर 3 से अधिक सप्ताह लगते हैं। | Gold: 30 दिन
- [bn_bd_8c29ea179b65926d62d925befdd254f8 | bn_bd | immigration | F1 40.3 (P 50/R 34)] Q: জার্মানি ভিসা লাগবে কি? | Pred: জার্মানি ভিসা বিভিন্ন আমলাতান্ত্রিক প্রক্রিয়ার সাপেক্ষে এবং সাধারণত … | Gold: একটি ইইউ দেশের নাগরিক হিসাবে, আপনি চলাফেরার স্বাধীনতার অধিকারী এবং জা…
- [en_bd_eb4e853d1561da62b736fad283f2633d | en_bd | immigration | F1 41.3 (P 44/R 39)] Q: What happens if you overstay? | Pred: Overstaying your visa beyond the authorized period of time is a viola… | Gold: If an alien is determined to be "unlawfully present" under I.N.A. 212…
- [en_bd_0d4db27e633f3ed104496e419fdb388b | en_bd | immigration | F1 42.8 (P 41/R 44)] Q: What is the property inheritance law in Bangladesh? | Pred: The property inheritance law in Bangladesh: The laws of succession an… | Gold: If the intestate's father is dead, but the intestate's mother is livi…
- [bn_bd_8532f33a42e0fa7e406f1094387335e1 | bn_bd | immigration | F1 43.8 (P 49/R 40)] Q: এক নামে পাসপোর্ট কি ইতালি যাওয়া যায়? | Pred: এক নামে পাসপোর্ট দিয়ে ইতালি ভ্রমণ করা সম্ভব নয় কারণ ইতালির নাগরিকত্… | Gold: ইতালি যেতে আপনার পাসপোর্টে উল্লেখিত নাম আপনার ভ্রমণের নামের সাথে মিল …
- [bn_bd_931249fa0474869e68782e3929aad872 | bn_bd | immigration | F1 43.8 (P 45/R 42)] Q: আমেরিকার ভিসার জন্য কিভাবে আবেদন করব? | Pred: আপনি ইউ.এস এম্বাসির ওয়েবসাইটে আবেদন করতে পারেন অথবা নিকটস্থ ভিএফএস গ… | Gold: অনলাইন ভিসা আবেদন সম্পূর্ণ করুন অনলাইন অ-অভিবাসী ভিসা আবেদন, ফর্ম DS-…
- [bn_bd_220a120360cb132477aa9916c2a79ca6 | bn_bd | immigration | F1 44.0 (P 47/R 42)] Q: বাংলাদেশে পাসপোর্ট আবেদন ফরম কিভাবে ডাউনলোড করব? | Pred: আপনি বাংলাদেশ ডাক বিভাগ (বি.ডি) ওয়েবসাইটে আপনার পাসপোর্ট আবেদন ফরম ড… | Gold: নিম্নলিখিত লিঙ্কটি ব্যবহার করুন http://www.passport.gov.bd [মুদ্রণযোগ…
- [as_in_300614f6af9d08ee4942d4766ca31836 | as_in | literature | F1 44.5 (P 39/R 51)] Q: অসমীয়া প্ৰযুক্তি কি? | Pred: অসমীয়া প্ৰযুক্তি হ’ল অসমত বিকশিত আৰু ব্যৱহৃত কম্পিউটাৰ ছফ্টৱেৰে (ছচি… | Gold: প্ৰযুক্তি, প্ৰযুক্তি হৈছে অসমীয়া ভাষাত "প্ৰযুক্তি"ৰ শীৰ্ষ অনুবাদ।
