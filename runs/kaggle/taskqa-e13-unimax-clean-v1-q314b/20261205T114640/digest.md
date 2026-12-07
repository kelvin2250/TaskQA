# Digest E13_unimax_clean_v1/q314b — 20261204T181009_E13_unimax_clean_v1_7064533a
Giả thuyết: H1d Backbone Upgrade Qwen2.5-14B -> Qwen3-14B (119 ngôn ngữ, 36T tokens, non-thinking) + UniMax-2B Clean PAA
Overrides: {"MODEL_NAME": "Qwen/Qwen3-14B", "MODEL_HINT": "14b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "LEARNING_RATE": 0.0002} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 2.53h

**Dev 2B-All (Macro 4-lang): BS-F1 57.26** (`0.5726`) | BS-P 59.82 (`0.5982`) | BS-R 55.79 (`0.5579`) | R-1 30.77 (`0.3077`) | R-L 26.19 (`0.2619`) | METEOR 22.52 (`0.2252`) | BLEU 11.34 (`0.1134`) | Script 99.97% | Words pred/gold: 25.7/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 0.7405 | 57.26 | 59.82 | 55.79

Theo Ngôn ngữ: as (n=157): F1 57.08 [P 59.4/R 55.6, scr 100.0%] | bn (n=1883): F1 55.40 [P 56.9/R 55.2, scr 100.0%] | en (n=1820): F1 60.72 [P 63.1/R 59.2, scr 99.9%] | hi (n=1286): F1 55.85 [P 59.8/R 53.2, scr 99.9%]
Theo Vùng (lang_region): as_in: 57.08 (w=21/28) | bn_bd: 56.29 (w=22/32) | bn_in: 54.49 (w=21/21) | en_bd: 61.15 (w=33/41) | en_qa: 60.49 (w=31/39) | hi_in: 55.85 (w=24/35)
Theo Category (thấp -> cao): immigration: 54.3 | cloths: 55.1 | sports: 55.7 | language: 55.8 | education: 55.9 | animals: 56.0 | plants: 56.0 | religion: 56.5 | tradition: 57.3 | names: 57.4 | business: 57.6 | travel: 57.9 | literature: 58.3 | weather: 58.6 | food_drinks: 58.7 | general: 59.1 | geography: 59.6 | events: 60.7
Theo độ dài Gold (từ): 1-10: 56.06 (n=629) | 11-25: 59.19 (n=1244) | 26-45: 57.38 (n=2053) | 46+: 56.51 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 20.2 (P 17/R 25)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक पोशाकें शाड़ी , सलवार सूट , लेहंगा औ… | Gold: साड़ी
- [hi_in_aaf9bef28f2ac8e076ab448260578a09 | hi_in | sports | F1 23.0 (P 25/R 21)] Q: दुनिया का सबसे अच्छा बैडमिंटन खिलाड़ी कौन है? | Pred: लिन डाह-मिंग | Gold: बैडमिंटन में भारत की पहली ओलंपिक पदक विजेता साइना नेहवाल ने विश्व बैड…
- [bn_bd_aa295b86413ccff98762dbb84a64601c | bn_bd | plants | F1 24.4 (P 19/R 34)] Q: বৃক্ষরোপন দিবস কত তারিখ? | Pred: বৃক্ষরোপন দিবস বা বিশ্ব বৃক্ষ দিবস বা বিশ্ব বৃক্ষ দিবস বা বিশ্ব বৃক্ষ… | Gold: ৫ জুন
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 24.7 (P 23/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे अधिक आबादी वाला जानवर गधा है। | Gold: गाय
- [hi_in_de42a86038146893bf7b7d0732c896a9 | hi_in | food_drinks | F1 25.2 (P 18/R 42)] Q: भारत में सबसे ज्यादा शाकाहारी किस राज्य में है? | Pred: हरियाणा और राजस्‍थान ऐसे राज्‍य हैं, जहां सबसे ज्‍यादा शा काहारी रहते… | Gold: गुजरात
- [hi_in_0f8902298751fb091fa5411a9330cd7c | hi_in | literature | F1 26.3 (P 27/R 26)] Q: विश्व की सबसे प्रसिद्ध कविता कौन सी है? | Pred: "स्पेंडिंग टाइम विद फ्रेंड्स" | Gold: ऋषि वेदव्यास द्वारा रचित और गणेश द्वारा लिपिबद्ध की गयी महाभारत विश्व…
- [bn_in_9ac3929c6f1805a348b46c3a721769ab | bn_in | food_drinks | F1 26.4 (P 22/R 34)] Q: ভারতের জাতীয় জিনিস কয়টি? | Pred: ভারতের জাতীয় ফুটবল দল ভারতীয় ফুটবল দল হল ভারতের জাতীয় ফুটবল দল। ভা… | Gold: 17টি
- [bn_in_52e36da32b3cd6063b729dc1b229b8f5 | bn_in | names | F1 27.6 (P 32/R 24)] Q: বিশ্বের সেরা কবি কে? | Pred: বিশ্বের সেরা কবি হিসেবে বিবেকানন্দকে বিবেচনা করা হয়। | Gold: ইতালি: দান্তে আলিগিয়েরি যুক্তরাজ্য: উইলিয়াম শেকসপিয়র গ্রিক: হোমার …
- [hi_in_ef7e2597197c71fc9f662cef86aaefcb | hi_in | immigration | F1 27.8 (P 26/R 30)] Q: दुबई का 5 साल का वीजा कितने का है? | Pred: दुबई में 5 साल का वीज़ा 10,000 अमेरिकी डॉलर से शुरू होता है। | Gold: INR 4076.
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 27.8 (P 25/R 31)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: पहला पेड़ जिसे फाइलोडेंड्रोन ग्रैंडिस्ट्रम के नाम से जाना जाता है, जो… | Gold: ओल्ड त्जिक्को (स्वीडन)
