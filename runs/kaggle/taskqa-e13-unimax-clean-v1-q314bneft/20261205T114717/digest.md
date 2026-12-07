# Digest E13_unimax_clean_v1/q314bneft — 20261204T191556_E13_unimax_clean_v1_2b24ad4c
Giả thuyết: H2c NEFTune + Seed 1337 trên Qwen3-14B: kiểm định chống overfit và tạo checkpoint đa dạng cho KnOTS-TIES DeltaW Merge
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.0002, "METHOD": "neftune", "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 2.65h

**Dev 2B-All (Macro 4-lang): BS-F1 57.60** (`0.5760`) | BS-P 59.37 (`0.5937`) | BS-R 56.82 (`0.5682`) | R-1 30.92 (`0.3092`) | R-L 26.03 (`0.2603`) | METEOR 23.53 (`0.2353`) | BLEU 12.57 (`0.1257`) | Script 99.97% | Words pred/gold: 30.0/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 0.7253 | 57.60 | 59.37 | 56.82

Theo Ngôn ngữ: as (n=157): F1 58.36 [P 60.1/R 57.4, scr 100.0%] | bn (n=1883): F1 55.47 [P 55.9/R 56.4, scr 100.0%] | en (n=1820): F1 60.54 [P 61.9/R 59.8, scr 99.9%] | hi (n=1286): F1 56.02 [P 59.5/R 53.7, scr 99.9%]
Theo Vùng (lang_region): as_in: 58.36 (w=27/28) | bn_bd: 56.10 (w=27/32) | bn_in: 54.81 (w=26/21) | en_bd: 60.85 (w=36/41) | en_qa: 60.36 (w=35/39) | hi_in: 56.02 (w=28/35)
Theo Category (thấp -> cao): immigration: 54.8 | cloths: 55.0 | sports: 55.0 | animals: 55.8 | plants: 56.3 | religion: 56.3 | education: 56.4 | language: 56.4 | tradition: 57.5 | names: 57.8 | travel: 57.8 | business: 58.2 | weather: 58.4 | food_drinks: 58.5 | literature: 58.7 | general: 59.1 | geography: 59.4 | events: 59.5
Theo độ dài Gold (từ): 1-10: 54.54 (n=629) | 11-25: 58.85 (n=1244) | 26-45: 57.77 (n=2053) | 46+: 57.14 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 16.3 (P 11/R 30)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं द्वारा पहने जाने वाले प्रमुख कपड़े चादर, शलवार, साड़… | Gold: साड़ी
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 18.5 (P 12/R 39)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक आम जानवरों में घोड़ा, ऊँट, गाय, भेड़, बकरी, बैल, ख… | Gold: गाय
- [bn_bd_aa295b86413ccff98762dbb84a64601c | bn_bd | plants | F1 19.1 (P 14/R 32)] Q: বৃক্ষরোপন দিবস কত তারিখ? | Pred: বৃক্ষরোপন দিবস বা বৃক্ষ উৎসব বা বৃক্ষ দিবস বা বৃক্ষ উৎসব বা বৃক্ষ দিব… | Gold: ৫ জুন
- [hi_in_c78042825a75c550a6242ad69e5a8351 | hi_in | sports | F1 23.4 (P 37/R 17)] Q: बॉक्सिंग का राजा कौन है? | Pred: मुहम्मद अली | Gold: विजेंदर सिंह ओलंपिक पदक जीतने वाले पहले भारतीय मुक्केबाज हैं। इन्होंन…
- [bn_in_5c6e51264aca4655e44cc1a7a86785ab | bn_in | sports | F1 24.4 (P 22/R 27)] Q: ইস্ট বেঙ্গল ক্লাবের বয়স কত? | Pred: ইস্ট বেঙ্গল ক্লাব বা ইস্টবেঙ্গল ক্লাব বা ইস্টবেঙ্গল ক্লাব বা ইস্ট বেঙ… | Gold: 1920 সালের 1 আগস্ট পূর্ব বাংলা প্রতিষ্ঠিত হয়। এটি প্রথমে শুধুমাত্র প…
- [bn_in_9ac3929c6f1805a348b46c3a721769ab | bn_in | food_drinks | F1 24.5 (P 19/R 33)] Q: ভারতের জাতীয় জিনিস কয়টি? | Pred: ভারতের জাতীয় খাবার হল দাল চাপাটি। এটি একটি সাধারণ খাবার যা ভারতের বি… | Gold: 17টি
- [hi_in_20543372f84d80781ae6676c69c44763 | hi_in | religion | F1 25.0 (P 26/R 24)] Q: धन की देवी कौन है? | Pred: इस विषय पर सटीक जानकारी उपलब्ध नहीं है। | Gold: लक्ष्मी
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_b2dbcdf593b3ad12139c938b3040ce37 | hi_in | language | F1 25.7 (P 27/R 25)] Q: भारत में सूचना और संचार प्रौद्योगिकी के जनक कौन है? | Pred: विनोद धूलिया | Gold: राजीव गांधी भारत में सूचना प्रौद्योगिकी और दूरसंचार क्रांति के जनक थे।
- [hi_in_71258a9bcaea3c0fe87bdebc268ebc59 | hi_in | cloths | F1 26.2 (P 33/R 22)] Q: भारत में पहला फैशन डिजाइनर कौन है? | Pred: रजनी चोपड़ा | Gold: भारत के पहले फैशन डिजाइनर थे महात्मा गांधी
