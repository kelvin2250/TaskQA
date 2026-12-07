# Digest E13_unimax_clean_v1/w5x3kru212b — 20261206T171656_E13_unimax_clean_v1_5b9d6ec4
Giả thuyết: Wave 5 Sovereign Indic Contender #3 Stage A (~2.1h on acc6): Ola Krutrim-2-12B-Instruct (12.2B Indic specialist trained on as/bn/hi/en) + E13_unimax_clean_v1 + NEFTune s1337
Overrides: {"MODEL_NAME": "krutrim-ai-labs/Krutrim-2-instruct", "MODEL_HINT": "krutrim2-12b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00016, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.40h

**Dev 2B-All (Macro 4-lang): BS-F1 58.96** (`0.5896`) | BS-P 61.87 (`0.6187`) | BS-R 57.32 (`0.5732`) | R-1 32.99 (`0.3299`) | R-L 28.02 (`0.2802`) | METEOR 24.66 (`0.2466`) | BLEU 12.79 (`0.1279`) | Script 99.95% | Words pred/gold: 24.4/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.1621 | 58.96 | 61.87 | 57.32

Theo Ngôn ngữ: as (n=157): F1 60.23 [P 62.6/R 58.8, scr 100.0%] | bn (n=1883): F1 57.06 [P 59.3/R 56.5, scr 99.9%] | en (n=1820): F1 61.03 [P 63.2/R 59.7, scr 99.8%] | hi (n=1286): F1 57.50 [P 62.3/R 54.3, scr 100.0%]
Theo Vùng (lang_region): as_in: 60.23 (w=23/28) | bn_bd: 57.79 (w=20/32) | bn_in: 56.32 (w=19/21) | en_bd: 61.52 (w=33/41) | en_qa: 60.75 (w=31/39) | hi_in: 57.50 (w=22/35)
Theo Category (thấp -> cao): immigration: 56.4 | animals: 57.1 | cloths: 57.3 | plants: 57.4 | sports: 57.6 | religion: 57.6 | language: 57.7 | travel: 57.7 | education: 58.2 | names: 58.5 | business: 58.6 | tradition: 58.7 | food_drinks: 59.7 | weather: 59.9 | general: 60.0 | events: 60.3 | geography: 60.3 | literature: 60.4
Theo độ dài Gold (từ): 1-10: 58.01 (n=629) | 11-25: 60.36 (n=1244) | 26-45: 58.65 (n=2053) | 46+: 57.33 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 21.4 (P 18/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जानवर गौर (भारतीय बाइसन) हैं। | Gold: गाय
- [bn_in_61768d07efc31123682d6e3983908669 | bn_in | immigration | F1 21.8 (P 17/R 29)] Q: বিয়ের কতদিন পর গ্রীন কার্ড পাওয়া যায়? | Pred: আপনি যদি আপনার গ্রিন কার্ডের আবেদন জমা দেওয়ার আগে বিয়ে করেন, তাহলে … | Gold: 9.3 মাস
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 21.8 (P 14/R 46)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: साड़ी, लहंगा, शलवार कमीज, सलवार सूट, कुर्ती और पायजामा, साड़ी, ब्लाउज… | Gold: साड़ी
- [hi_in_edaed0da2d1183d453fd68361ca471b8 | hi_in | names | F1 22.0 (P 26/R 19)] Q: किशोर कुमार की पत्नी कितनी है? | Pred: चार | Gold: Kishore Kumar ने एक-दो नहीं बल्कि चार शादियां की थी।
- [bn_in_b768406c831f687bf7a9dce4d3de48fc | bn_in | literature | F1 23.1 (P 16/R 39)] Q: বঙ্কিমচন্দ্রের গ্রন্থ সংখ্যা কত? | Pred: বঙ্কিমচন্দ্র চট্টোপাধ্যায়ের রচিত গ্রন্থাবলী হলো: দুর্গেশনন্দিনী (১৮৬… | Gold: ১৫টি উপন্যাস লিখেছিলেন
- [hi_in_f2b39de2fef221802f67f07d4fa91dd3 | hi_in | sports | F1 23.2 (P 18/R 31)] Q: 2024 में वर्तमान शतरंज विश्व चैंपियनशिप कौन है? | Pred: नॉर्वे के मैग्नस कार्लसन ने दुनिया के शीर्ष क्रम के शास्त्रीय शतरंज ख… | Gold: डिंग लिरेन
- [hi_in_a3da0a37cb71803bf666d0bdc28d1824 | hi_in | names | F1 23.8 (P 31/R 19)] Q: भारत की प्रथम महिला का क्या नाम है? | Pred: रजिया सुल्तान | Gold: भारत की प्रथम महिला, जानिए नाम पहली महिला डॉक्टर आनंदी गोपाल जोशी से …
- [bn_in_cfac7d049676421f6c47d14d46a01bbc | bn_in | names | F1 25.8 (P 16/R 64)] Q: বিশ্ব কবির নাম কি? | Pred: রবীন্দ্রনাথ ঠাকুর (৭ মে, ১৮৬১ - ৭ আগস্ট, ১৯৪১; ২৫ বৈশাখ, ১২৬৮ - ২২ শ্… | Gold: রবীন্দ্রনাথ
- [hi_in_142b0e866a4d272b88258a9c14f604eb | hi_in | names | F1 26.3 (P 29/R 24)] Q: शोएब मलिक की कितनी शादियां हुई? | Pred: तीसरी | Gold: शोएब की तीसरी शादी पाकिस्तानी एक्ट्रेस सना जावेद से हुई है।
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 27.1 (P 19/R 45)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: राजस्थान में सबसे ज्यादा शाकाहारी हैं | Gold: गुजरात
