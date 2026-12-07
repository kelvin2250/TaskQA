# Compare A=E13_unimax_clean_v1/q314bneft vs B=E13_unimax_clean_v1/q332b (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)
Macro BS-F1 (2B-All): 57.60 (`0.5760`) → 55.21 (`0.5521`) | **Δ = -2.38 (`-0.0238`)**
Macro BS-P / BS-R:   P 59.37→57.98 (-1.39) | R 56.82→53.59 (-3.23)
Stratified Paired Bootstrap 95% CI (B=2000, 4 langs, n=5146): **[-2.98, -1.82]** (`[-0.0298, -0.0182]`) | p=1.0000 → **NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)**
Theo Ngôn ngữ (mỗi lang = 25% Macro): as: F1 58.36→54.61 (-3.75, ΔP -2.5/ΔR -4.8) | bn: F1 55.47→53.44 (-2.03, ΔP -1.3/ΔR -2.9) | en: F1 60.54→57.71 (-2.82, ΔP -1.5/ΔR -3.9) | hi: F1 56.02→55.10 (-0.92, ΔP -0.3/ΔR -1.4)
Theo Vùng: as_in 58.36→54.61 (-3.75) | bn_bd 56.10→54.20 (-1.91) | bn_in 54.81→52.66 (-2.16) | en_bd 60.85→58.20 (-2.65) | en_qa 60.36→57.44 (-2.92) | hi_in 56.02→55.10 (-0.92)
Theo Category (Δ giảm dần): cloths -0.46 | plants -0.90 | sports -1.17 | geography -1.18 | education -1.67 | animals -1.72 | religion -1.74 | weather -1.88 | literature -1.94 | language -1.95 | travel -1.97 | tradition -2.17 | business -2.52 | food_drinks -2.54 | immigration -2.60 | general -2.92 | names -3.05 | events -3.38
Config khác nhau: EXEMPLAR_DROPOUT: 0.35→0.5, EXEMPLAR_MIN_BM25: 5.0→12.0, GEN_MAX_BATCH: 56→32, GEN_TOKENS_PER_BATCH: 57344→32768, LEARNING_RATE: 0.0002→0.00014, MAX_NEW_TOKENS: 320→384, MAX_NEW_TOKENS_BY_LANG: {'en': 136, 'hi': 288, 'bn': 352, 'as': 352}→{'en': 120, 'hi': 304, 'bn': 384, 'as': 384}, METHOD: 'neftune'→'base', MICRO_TOKENS: 12288→6144, MODEL_HINT: '14b'→'32b', SAMPLE_TOKENS_PER_BATCH: 28672→16384, SEED: 1337→42, SLICE_WEIGHTS: {}→{'as_in': 3.0, 'hi_in': 1.0, 'bn_in': 0.8, 'bn_bd': 0.7, 'en_bd': 0.85, 'en_qa': 0.7}

So từng câu (|ΔBS-F1| ≥ 15): B tăng 200 câu, B giảm 485 câu / 5146 câu chung

B tốt hơn (top 6):
- [hi_in_c0e1f8da283ab51caf72a1219c350e47 business Δ+47.7] Q: भारतीय प्रतिस्पर्धा आयोग के वर्तमान अध्यक्ष कौन हैं? | A: श्रीमती रवनीत कौर 23 मई 2023 को अध्यक्ष के रूप मे… | B: श्रीमती रवनीत कौर | Gold: श्रीमती रवनीत कौर
- [bn_in_5c6e51264aca4655e44cc1a7a86785ab sports Δ+37.4] Q: ইস্ট বেঙ্গল ক্লাবের বয়স কত? | A: ইস্ট বেঙ্গল ক্লাব বা ইস্টবেঙ্গল ক্লাব বা ইস্টবেঙ্… | B: এই ক্লাবটি 1920 সালে প্রতিষ্ঠিত হয়েছিল। | Gold: 1920 সালের 1 আগস্ট পূর্ব বাংলা প্রতিষ্ঠিত হয়। এট…
- [bn_in_2bfdc6e8698255ee88bb9bb2c7ed0a97 animals Δ+36.1] Q: গাধা কি গৃহপালিত পশু? | A: গাধা হল একটি গৃহপালিত প্রাণী যা প্রাচীন ইউরোপ থেক… | B: গাধা একটি গৃহপালিত পশু। | Gold: গাধা একটি গৃহপালিত অশ্বারোহী।
- [bn_bd_bcaa287777cafcdee4ddc7defac612c5 sports Δ+35.5] Q: সবচেয়ে জনপ্রিয় খেলার নাম কি? | A: আনুমানিক ২৫০ মিলিয়ন খেলোয়াড় ২০০ টির ও বেশি দেশ… | B: ফুটবল বিশ্বের সবচেয়ে জনপ্রিয় খেলা। | Gold: ক্রিকেট দেশের সবচেয়ে জনপ্রিয় খেলা।
- [en_qa_7113a578193bb1661b6288d199a0f2a7 animals Δ+35.5] Q: What is the main animal in Qatar? | A: The national animal of Qatar is the Oryx, which i… | B: The Arabian Oryx is the national animal of Qatar. | Gold: Arabian Oryx is the national animal of Qatar.
- [en_qa_75af3e067752a79fe97cf709d9346758 general Δ+35.1] Q: How many rooms does Sheraton Doha have? | A: Sheraton Doha Hotel & Convention Centre is locate… | B: The hotel features 369 guestrooms and 10 suites. | Gold: The hotel has 371 rooms, 9 restaurants, and 26 co…

B tệ hơn (top 6):
- [hi_in_6d630cba8cab3ff28d80cbcb645fa7c6 names Δ-74.5] Q: राष्ट्रीय सुरक्षा समिति का सलाहकार कौन है? | A: अजीत डोभाल | B: राष्ट्रीय सुरक्षा सलाहकार भारतीय संघ के एक उच्च प… | Gold: अजीत डोभाल
- [en_qa_5daf7b16a16571d380095ba69ea9e9e5 food_drinks Δ-66.2] Q: Which city has the best cafés in the world? | A: Melbourne, Australia No list of best coffee citie… | B: Melbourne, Australia. ... Vienna, Austria. ... Co… | Gold: Melbourne, Australia No list of best coffee citie…
- [bn_bd_9f4f190559d8f0e95d805dec3ed6d307 sports Δ-66.2] Q: বউচি খেলা কি? | A: বউচি বাংলাদেশের একটি গ্রামীণ ও ঐতিহ্যবাহী খেলা। ব… | B: এই বিষয়ে নির্দিষ্ট তথ্য পাওয়া যায়নি। | Gold: বউচি বাংলাদেশের একটি গ্রামীণ ও ঐতিহ্যবাহী খেলা। ব…
- [en_qa_73914b0d31be932d63eed1d38bec9e28 general Δ-64.7] Q: How long does it take to visit the National Museum of Qatar? | A: The pass we got is valid for 3 days so its depend… | B: The museum has a total area of 40,000 square metr… | Gold: The pass we got is valid for 3 days so its depend…
- [bn_bd_9d3c8eb4d0fb090b2b6b6d8fef051e4f travel Δ-64.1] Q: বিশ্বের বৃহত্তম সমুদ্র সৈকত কোন দেশে আছে? | A: প্রাইয়া ডো ক্যাসিনো বিচ, ব্রাজিল বিশ্বের দীর্ঘতম… | B: সমুদ্র সৈকতগুলি বিশ্বজুড়ে ছড়িয়ে আছে, যেমন ফ্লো… | Gold: প্রাইয়া ডো ক্যাসিনো বিচ, ব্রাজিল বিশ্বের দীর্ঘতম…
- [bn_bd_e79b440fed3a67d13486f206717418ce names Δ-60.2] Q: Khanacademy org নামক ওয়েবসাইটটির প্রতিষ্ঠাতা কে? | A: বাংলাদেশি বংশোদ্ভূত সালমান খানের হাতে ২০০৬ সালে প… | B: সালমান খান হলেন একজন বাংলাদেশি বংশোদ্ভূত মার্কিন … | Gold: বাংলাদেশি বংশোদ্ভূত সালমান খানের হাতে ২০০৬ সালে প…
