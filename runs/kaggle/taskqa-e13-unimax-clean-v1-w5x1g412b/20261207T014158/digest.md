# Digest E13_unimax_clean_v1/w5x1g412b — 20261206T180000_E13_unimax_clean_v1_e33ed945
Giả thuyết: Wave 5 Midweight Contender #1 Stage A (~2.0h on default): Google Gemma-4-12B-IT (12.0B dense, 262k SentencePiece, 2.93 tok/w on Assamese) + E13_unimax_clean_v1 + NEFTune s1337
Overrides: {"MODEL_NAME": "google/gemma-4-12B-it", "MODEL_HINT": "gemma-4-12b-it", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false}, "METHOD": "neftune", "LEARNING_RATE": 0.00014, "SEED": 1337} | GPU: NvidiaRtxPro6000 | mode: full | subtask: 2B | epoch 1 | 1.59h

**Dev 2B-All (Macro 4-lang): BS-F1 58.43** (`0.5843`) | BS-P 61.62 (`0.6162`) | BS-R 56.52 (`0.5652`) | R-1 31.94 (`0.3194`) | R-L 26.97 (`0.2697`) | METEOR 23.30 (`0.2330`) | BLEU 11.41 (`0.1141`) | Script 99.84% | Words pred/gold: 23.0/33.3 (n=5146)

Epoch | train_loss | Dev BS-F1 | BS-P | BS-R
1 | 1.9059 | 58.43 | 61.62 | 56.52

Theo Ngôn ngữ: as (n=157): F1 57.99 [P 60.8/R 56.1, scr 100.0%] | bn (n=1883): F1 57.35 [P 59.4/R 56.9, scr 100.0%] | en (n=1820): F1 60.53 [P 63.6/R 58.4, scr 99.3%] | hi (n=1286): F1 57.84 [P 62.7/R 54.6, scr 100.0%]
Theo Vùng (lang_region): as_in: 57.99 (w=22/28) | bn_bd: 58.18 (w=20/32) | bn_in: 56.49 (w=19/21) | en_bd: 61.15 (w=30/41) | en_qa: 60.18 (w=28/39) | hi_in: 57.84 (w=20/35)
Theo Category (thấp -> cao): immigration: 56.5 | cloths: 56.8 | names: 56.9 | plants: 57.0 | animals: 57.4 | religion: 57.6 | sports: 57.6 | education: 57.7 | language: 58.0 | travel: 58.7 | food_drinks: 58.8 | tradition: 58.9 | business: 59.3 | general: 59.7 | weather: 60.5 | literature: 60.6 | events: 60.8 | geography: 60.9
Theo độ dài Gold (từ): 1-10: 57.46 (n=629) | 11-25: 60.63 (n=1244) | 26-45: 58.55 (n=2053) | 46+: 57.28 (n=1220)

10 câu Dev BS-F1 thấp nhất:
- [en_qa_5c411c22c42cddadc28365e767c96faf | en_qa | sports | F1 15.7 (P 13/R 19)] Q: How many official marathons are there? | Pred: . | Gold: More than 800 marathons are organised every year, but only six have t…
- [hi_in_c18f49f5e46e84faa2aa38e66098d3b5 | hi_in | animals | F1 18.3 (P 14/R 27)] Q: भारत में सबसे ज्यादा कौन सा जीव पाया जाता है? | Pred: भारत में सबसे ज्यादा पाए जाने वाले जीव हैं - चूहे, गिलहरी, सांप, छिपक… | Gold: गाय
- [en_qa_86e422576e6ef4008d3eeded2f96495e | en_qa | sports | F1 18.4 (P 24/R 15)] Q: What club does Akram Afif play for? | Pred: . | Gold: plays as a left winger for Qatar Stars League club Al Sadd and the Qa…
- [en_qa_f930a757167c83b35ce77c3ac7118d58 | en_qa | general | F1 18.4 (P 16/R 21)] Q: Who is the Qatar soccer coach? | Pred: . | Gold: The QFA has named Spanish coach Marquez Lopez as Queiroz's successor.
- [en_qa_08aa4e7d68bbfff3efd13b172c5c6d4e | en_qa | food_drinks | F1 19.9 (P 20/R 20)] Q: How much is camel milk in Qatar? | Pred: . | Gold: The camel milk is currently being sold in several flavors. Plain come…
- [en_qa_f14370a279a81550803d43cfa829e6dd | en_qa | food_drinks | F1 20.7 (P 21/R 21)] Q: Does Qatar serve alcohol in the economy? | Pred: . | Gold: Qatar Airways Alcohol in Economy As mentioned, yes, they do. Even tho…
- [en_qa_0c8813a34b9b952f1fde8584eeeec0e7 | en_qa | business | F1 20.8 (P 22/R 20)] Q: Do businesses pay tax in Qatar? | Pred: . | Gold: Unless specifically exempt from tax, an entity will be taxable in Qat…
- [en_qa_dfeeb03b1cbfd6f6fe341cbb3cb65a66 | en_qa | general | F1 22.6 (P 30/R 18)] Q: Can we buy apartment in Qatar? | Pred: . | Gold: As an expat, you can buy a freehold or leasehold property through a m…
- [hi_in_797544c2397d6ff4270bac6ad12dded0 | hi_in | cloths | F1 22.6 (P 19/R 28)] Q: भारत में महिलाओं द्वारा पहने जाने वाले मुख्य कपड़े कौन से हैं? | Pred: भारत में महिलाओं के लिए पारंपरिक कपड़े साड़ी, सलवार कमीज और लहंगा चोल… | Gold: साड़ी
- [hi_in_5f4b3f6dc62c2554a1be263972adbc39 | hi_in | plants | F1 23.4 (P 23/R 24)] Q: सबसे पहले कौन सा पेड़ आया था? | Pred: वैज्ञानिकों का मानना है कि पृथ्वी पर सबसे पहले उगने वाले पेड़-पौधे 35… | Gold: ओल्ड त्जिक्को (स्वीडन)
