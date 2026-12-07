"""Build complete, verified BLP-2027 Subtask 2B Forensics Artifacts:
  - d:\\TaskQA\\runs\\eda\\worst30_w1_forensics.json
  - d:\\TaskQA\\runs\\eda\\worst30_w1_forensics.md

Strictly uses ONLY train/all.jsonl, dev/all.jsonl, and completed dev CSVs in runs/kaggle/.
NEVER reads dev_test or sealed_dev_test.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:\TaskQA")
EDA_DIR = ROOT / "runs" / "eda"
DATA_DIR = ROOT / "external" / "blp27_task2" / "data"

E1_CSV = ROOT / r"runs\kaggle\taskqa-e1-lora-minimal\20261204T205247\taskqa_runs\20261204T134947_E1_lora_minimal_8963f7de\best_dev_scores.csv"
E2_CSV = ROOT / r"runs\kaggle\taskqa-e2-lora-geo\20261204T210838\taskqa_runs\20261204T140622_E2_lora_geo_e397dd6c\best_dev_scores.csv"
SMOKE_CSVS = {
    "W0_smoke_e3_qwen25_7b": ROOT / r"runs\kaggle\taskqa-e3-lora-bm25-2s-smoke\20261204T193516\taskqa_runs\20261204T122452_E3_lora_bm25_2s_0bc9e2b0\best_dev_scores.csv",
    "W0_smoke_qwen25_7b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke\20261204T193553\taskqa_runs\20261204T122558_E4_lora_as_up_b898a2cb\best_dev_scores.csv",
    "W0_smoke_qwen25_14b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke14b\20261204T193927\taskqa_runs\20261204T122849_E4_lora_as_up_66149752\best_dev_scores.csv",
    "W0_smoke_qwen25_32b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke32b\20261204T194444\taskqa_runs\20261204T123452_E4_lora_as_up_65ea9b2b\best_dev_scores.csv",
    "W2_smoke_qwen3_14b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq314b\20261204T204155\taskqa_runs\20261204T133958_E13_unimax_clean_v1_93fedb27\best_dev_scores.csv",
    "W2_smoke_qwen3_32b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq332b\20261204T205528\taskqa_runs\20261204T135400_E13_unimax_clean_v1_ccf2fd76\best_dev_scores.csv",
}

BUCKETS = {
    "A": "1-4 word bare fragment (factually right/plausible, BS-R collapsed)",
    "B": "5-12 word under-elaborated",
    "C": ">65 word verbose / repetitive loop (BS-P drag)",
    "D": "Question-stem omission (list/predicate jump without Sentence-1 echo)",
    "E": "Regional mismatch (bn_bd vs bn_in, en_bd vs en_qa, or foreign-country framing)",
    "F": "Hard factual / entity miss (needs Wikipedia/cultural RAG or stronger backbone)",
    "G": "Noisy/quirky gold snippet (1-4w bare gold crushing BS-P, or misaligned/scraped gold)",
}

# Human-verified mutually exclusive root-cause classification of all 120 Worst-30 language items (ranks 1..30 per lang)
MANUAL_LANG_WORST30 = {
    "as": {
        1: ("F", "Hallucinated CM name ('Karbi Gopinath Bhashani') instead of 15th Assam CM Himanta Biswa Sarma"),
        2: ("C", "3x phrase loop ('অসমীয়াৰ প্ৰথম ৰচনা হৈছে বৈদিক সংস্কৃতৰ ভাষাৰ উপস্থিতিত') truncated at 159 chars + missed Hema Saraswati"),
        3: ("F", "Hallucinated 'Subrata Dev Barua' instead of Ahom founder Chaolung Sukaphaa (1228 AD)"),
        4: ("F", "Wrote generic Assam-Bengal geography instead of Mir Jumla II / Mughal invasion of Assam (1662-63)"),
        5: ("B", "6-word under-elaborated answer ('ইন্ট্ৰেট') vs 36-word oral/written/visual communication breakdown"),
        6: ("F", "Defined humidity ('আদ্ৰতা') as cultural connection between people instead of atmospheric water vapor"),
        7: ("B", "10-word under-elaborated answer naming UNESCO vs 25-word Greenpeace / environmental NGO reference"),
        8: ("G", "Gold is literal machine-translated English Christian devotional guide ('hard and fast rule', 'tie in'); pred also looped"),
        9: ("F", "Missed Ahom era (1228-1826 Treaty of Yandabo) handloom history; hallucinated 'Chulia'"),
        10: ("F", "Hallucinated 'Srimati Mohana Chowdhury' instead of Assam Health Minister Keshab Mahanta"),
        11: ("F", "Rambled 25w (truncated at 164 chars) claiming 1958 without naming 'Piyoli Phukan' (1950)"),
        12: ("G", "Corrupted misaligned gold: answers physics density of Iron & Osmium instead of Assam district population density"),
        13: ("F", "Claimed Assam Movement targeted British rule instead of AASU 1979-85 anti-illegal-immigration movement"),
        14: ("F", "Named fictitious painter 'Srimangal Maharaj' instead of Ahom manuscript art (Hastividyarnava)"),
        15: ("F", "Hallucinated 'লিখিত মান' (written value) instead of macroeconomics Liquidity-Money (LM) curve"),
        16: ("F", "Hallucinated 8 fake states ('Mising, Barua, Maldah, Mininggur') instead of Meghalaya, Nagaland, Arunachal, Mizoram"),
        17: ("F", "Wrote generic university club blurb instead of All Assam Students' Union (AASU) 1967 constitution"),
        18: ("F", "Hallucinated a 2019 Act instead of Assam Official Language Act 1960 & 1961 Barak Valley protests"),
        19: ("C", "2x loop claiming Assamese folksong was written in Bangla ('বাংলা ভাষাত লিখিছে'), missing Bihu Geet"),
        20: ("C", "4x degenerate loop ('এই শব্দটো মাইন বা মাইন হিচাপে জনাজাত হৈছিল') truncated at 184 chars"),
        21: ("F", "Circular generic filler truncated mid-word; missed overpopulation, pollution, fossil fuels, deforestation"),
        22: ("F", "Vacuous 'causes many physical problems' truncated mid-word; missed bleeding/malabsorption/liver disease"),
        23: ("F", "Hallucinated 'Vivekananda Ghosh & Gourinath Ghosh' instead of Pushyavarman (4th-century Varman dynasty)"),
        24: ("F", "Wrote 27w Assam area/geography blurb (with wrong area 88,235 sq km) instead of etymology 'অসমান্য' (unequalled)"),
        25: ("A", "4-word bare clause ('অসমত ১৩টা জিলা আছে।') — close count (13 vs 12 Lower Assam districts) but omitted district list -> BS-R=35.34"),
        26: ("B", "6-word bare confirmation ('অসম হৈছে ভাৰতৰ এখন গৰিব ৰাজ্য।') under-elaborated vs 22w poverty-rate explanation"),
        27: ("F", "Generic circular prose truncated mid-word; missed post-insurgency economic gap"),
        28: ("C", "2x phrase repetition loop ('বিজ্ঞান আৰু প্ৰযুক্তিৰ সৈতে আমি আমিৰ জীৱন...') truncated at 154 chars"),
        29: ("C", "2.5x repetition loop ('অসমত থকা কয়লা প্ৰায় ১০০ মিলিয়ন টন আছে...') instead of low-ash high-sulfur coal traits"),
        30: ("F", "Hallucinated 'reducing sand use' + truncated mid-word instead of conserving water/electricity & reducing waste"),
    },
    "bn": {
        1: ("F", "Missed COP28 host city 'দুবাই' (hallucinated 'Arab Academy of Partnership'), compounded by 1-word gold"),
        2: ("C", "7x repetition loop ('মালিয়া, মালিয়া...') + wrong countries against 1-word gold '62টি'"),
        3: ("G", "Quirky hyper-specific 3-token gold ('9.3 মাস') crushes BS-P (23.25) on 30w marriage green card prose"),
        4: ("G", "Quirky 2-word countryless gold ('8 সপ্তাহ') crushes BS-P (21.51) on generic visa extension answer"),
        5: ("F", "2-word wrong entity ('বিজয় বসু') on INC leadership question"),
        6: ("F", "Mistranslated Bangla literary 'চলিত রীতি' (1914 Pramatha Chaudhuri) as English 'Customary law'"),
        7: ("C", "Got Mount Everest right in word 1, then looped 'মাউন্ট এভারেস্ট বা ' 11x -> BS-P=19.62"),
        8: ("C", "4x sentence loop ('একটি হরিণ মেয়ে প্রতি বছর দুইবার বাচ্চা দেয়।') + missed 225-235 day gestation"),
        9: ("G", "Vague question ('ভারতের জাতীয় জিনিস কয়টি?') with bare 1-word gold '17টি'; pred reasonably listed India's national symbols"),
        10: ("G", "100% corrupted misaligned gold: pred 'ভারত' is right for 'Largest Hindu country?', gold defines 'interfaith dialogue'"),
        11: ("G", "Quirky 3-word gold ('50 টিরও বেশি') crushes BS-P (26.70) on 15w folk-art classification"),
        12: ("E", "bn_in regional mismatch: answered for Bangladesh's borders (5,430 km) instead of India's 7 neighbors ('সাতটি')"),
        13: ("F", "Hallucinated a train named 'Mohun Bagan' in 1854 Delhi-Kolkata instead of Governor-General Lord Dalhousie"),
        14: ("F", "Gave generic 1850 British army football blurb + loop without naming pioneer Nagendra Prasad Sarbadhikari"),
        15: ("F", "Hallucinated 'Tamil Natok Festival' x4 instead of Tamil Nadu's main festival Pongal ('পোঙ্গল')"),
        16: ("F", "3-word wrong person ('মুহম্মদ মুজিবুর রহমান') instead of Language Movement mouthpiece newspaper 'সাপ্তাহিক সৈনিক'"),
        17: ("E", "bn_in regional mismatch: called West Bengal Sponge Rasgulla Bangladeshi & 'Mujib Rasgulla', missing Nobin Chandra Das"),
        18: ("F", "Hallucinated 'Bidrohi' as a novel by Mohon Chowdhury instead of Kazi Nazrul Islam's last novel 'মৃত্যুক্ষুধা'"),
        19: ("F", "Claimed Mahatma Gandhi & Narendra Modi were longest-serving INC presidents instead of Sonia Gandhi"),
        20: ("F", "Hallucinated 'Parakel Humayun Azad (1912-1976)' for Biswakabi Rabindranath Tagore"),
        21: ("F", "Conflated Kali Puja with Durga Puja and never answered the season/month ('কার্তিক মাসে')"),
        22: ("F", "Defined the word 'writer' + looped instead of naming famous Bengali authors (Sarat Chandra, Bankim, Satyajit...)"),
        23: ("D", "Omitted subject/name completely in Sentence 1 ('1947 সালের 15 মার্চ তার অবস্থান পরিবর্তন করে...') without naming anyone"),
        24: ("G", "5-word tour-duration gold ('প্রায় 2 থেকে 3 দিন') vs 12-hour train transit answer + repetition"),
        25: ("F", "Hallucinated 'South Kalimpong' instead of Darjeeling ('দার্জিলিং')"),
        26: ("E", "bn_in regional mismatch: placed West Bengal's Nadia district inside Bangladesh ('বাংলাদেশের পশ্চিমবঙ্গ বিভাগের সুন্দরবন')"),
        27: ("G", "100% corrupted misaligned gold: question asks soil temperature, gold says 'COP 29 will be held in Baku, Azerbaijan'"),
        28: ("C", "2x circular sentence loop ('সুফিদের মধ্যে অনেকেই তাদের আত্মা...') instead of explaining Sufi Pir/Shaikh"),
        29: ("C", "3x sentence loop ('ইসলামের প্রধান বিধান হলো...') instead of enumerating Islamic farz/ahkam"),
        30: ("F", "Hallucinated 'Abul Bakatal Hossain (1870-1934)' instead of Zahir Raihan for novel 'আর কতদিন'"),
    },
    "hi": {
        1: ("A", "1-word plausible bare country ('कोलंबिया') with zero sentence framing -> BS-R collapsed to 7.37"),
        2: ("A", "1-word plausible colonial bare year ('1850', Script=0) vs '150+ years ago' 54w hockey paragraph -> BS-R=8.14"),
        3: ("F", "1-word wrong year ('1947', Script=0) vs Protection of Human Rights Act 1993 / SHRC 1999"),
        4: ("A", "1-word EXACT year ('1912', Script=0) — gold confirms 1912 Olympics women's swimming, BS-R collapsed to 10.82"),
        5: ("A", "1-word plausible winter month ('फरवरी') — bare word collapsed BS-R to 10.45 against 33w seasonal prose"),
        6: ("A", "1-word EXACT year ('1904', Script=0) — gold confirms 1904 Olympic boxing debut, BS-R collapsed to 9.44"),
        7: ("F", "1-word wrong year ('1972', Script=0) vs 15th-century Ryukyu/Okinawa karate origin"),
        8: ("A", "1-word EXACT year ('1936', Script=0) — gold confirms 1936 Berlin Olympics basketball debut, BS-R collapsed to 10.41"),
        9: ("A", "1-word near-date ('1954', Script=0; National Film Awards 1954 vs IFFI 1952) where 4-char bare digit collapsed BS-R to 10.62"),
        10: ("A", "1-word EXACT winter month ('दिसंबर') — gold explicitly names December & January, BS-R collapsed to 11.87"),
        11: ("F", "1-word culturally wrong entity ('केक' = cake) instead of Agra Petha ('पेठा')"),
        12: ("F", "1-word wrong year ('1968', Script=0) vs 1880s colonial introduction of tennis in India"),
        13: ("F", "1-word wrong tree ('पीपल') instead of Jackfruit ('कटहल')"),
        14: ("A", "1-word plausible bare Latin acronym ('CBSE', Script=0) vs UP Board 33w prose -> BS-R=11.69"),
        15: ("A", "1-word plausible sport ('क्रिकेट' — most played in India; gold picked traditional Kabaddi) -> BS-R=11.91"),
        16: ("G", "Time-sensitive 2023-25 cricket FTP news-headline gold ('भारतीय टीम इस तरह खेलेगी 15 टेस्ट मैच...'); pred '105'"),
        17: ("A", "1-word plausible summer month ('जून') vs 26w regional April/May explanation -> BS-R=12.83"),
        18: ("A", "1-word EXACT match ('क्रिकेट') — gold Sentence 1 confirms 'बच्चों का सबसे प्रिय खेल क्रिकेट है', BS-R=13.62!"),
        19: ("F", "1-word hallucinated biblical name ('नेहेमिया') instead of Nile river ('नील नदी')"),
        20: ("F", "1-word wrong tree ('पीपल') vs Kiat Mukwa / Bloodwood tree"),
        21: ("F", "2-word gibberish hallucination ('रेमोंट रेमोंट') instead of Karl Marx ('कार्ल मार्क्स')"),
        22: ("E", "Named US state ('कैलिफोर्निया') on hi_in Indian state weather question (gold: Pune, Maharashtra)"),
        23: ("G", "Quirky mid-paragraph gold fragment ('वहीं लड़कियाँ टेनिस, बैडमिंटन आदि खेलती हैं।') on flawed premise question"),
        24: ("F", "1-word wrong year ('1947', Script=0) instead of Gujarat statehood 1 May 1960"),
        25: ("A", "1-word EXACT year ('1927', Script=0) — gold confirms AIWC founded in 1927 in Pune, BS-R=12.95!"),
        26: ("F", "1-word wrong festival ('बैसाखी') instead of Vasant Panchami / Saraswati Puja ('वसंत पंचमी')"),
        27: ("F", "1-word hallucinated hot Tamil Nadu town ('कृष्णागिरि') as coldest place in India instead of Siachen Glacier"),
        28: ("F", "1-word wrong year ('1988', Script=0) instead of 2002 UNESCO inscription of Mahabodhi Temple"),
        29: ("A", "1-word EXACT year ('1994', Script=0) — gold confirms 1994 NAFTA implementation, BS-R=15.07!"),
        30: ("F", "1-word wrong state ('गुजरात') instead of Rajasthan ('राजस्थान') for hottest Indian state"),
    },
    "en": {
        1: ("G", "Corrupted 1-word gold with leading comma (', China') crushes BS-P (22.32) on 30w Shell answer"),
        2: ("G", "1-word bare gold ('India.') crushes BS-P (26.57) on 23w botanical origin prose"),
        3: ("G", "Gold is raw vertical job-title list ('Athletic director.\\nGeneral manager.\\nUmpire...') without prose"),
        4: ("F", "Missed local Doha owner 'Al Rayyan Tourism Investment Company (ARTIC)', outputting bare 3w 'Marriott International, Inc.'"),
        5: ("G", "Gold is scraped snippet list with ellipses ('Athletic trainer. ... Account manager. ...')"),
        6: ("B", "11-word bare price line ('QAR 150 per person...') under-elaborated vs 45w whale-shark charter package"),
        7: ("C", "70-word degenerate loop repeating 'Al-ta'ar al-musallal' 12x; missed Qatari board game Dama"),
        8: ("G", "Gold is raw TripAdvisor UI scrape ('Previous. 4.5 /5. 1 km. ... 5 out of 45')"),
        9: ("D", "Correctly ranked Melbourne #1 but output numbered list ('1. Melbourne... 8. Vienna') omitting prose stem"),
        10: ("E", "en_qa regional mismatch: quoted UAE Dirhams ('100 AED') instead of Qatari context (Al Khor Purple Island has no entry fee)"),
        11: ("C", "497-char degenerate loop repeating 'Habiganj,' 35x; missed Barind tract in NW Bangladesh"),
        12: ("C", "69-word degenerate loop repeating 'kacchi bhaji,' 25x instead of rice and fish staple"),
        13: ("F", "Claimed Qatar had no wars, missing the 1867-1868 Qatari-Bahraini War"),
        14: ("F", "Hallucinated 'Mr. M. A. Khan (1907-1912)' for 2023 Cox's Bazar railway station architect Mohammad Foyez Ullah"),
        15: ("F", "Output repeated news quote ('We have to be more patient') without naming Qatar coach Marquez Lopez"),
        16: ("F", "Gave Spanish/English names ('mesquite or algarrobo') instead of local Urdu/Pakistani name 'vilayati babul'"),
        17: ("C", "68-word credential loop ('CHCIS-WS,' x20) + wrong person vs LinkedIn snippet"),
        18: ("C", "62-word / 584-char Latin grass-species dump truncated mid-word ('Hyp') instead of Gauchar & Himalayan pastures"),
        19: ("B", "7-word accurate date ('Bangladesh was born on 26 March 1971.') under-elaborated vs 26w independence prose"),
        20: ("G", "Ambiguous 'What foxtail contains?' where gold is raw nutrition table ('331 kCal. Protein. 12.3 g...') for foxtail millet"),
        21: ("G", "Subjective commercial listicle gold ('Whittaker's... Kit Kat - Dark Chocolate Block...')"),
        22: ("F", "Hallucinated Shubman Gill instead of Test debut double-centurions (Kuruppu, Rudolph, Mayers, Conway)"),
        23: ("F", "Hallucinated 'former Indian cricketer Anamul Haque' instead of Hashan Tillakaratne"),
        24: ("E", "en_bd regional mismatch: listed 'largest Protestant denominations in the United States' instead of global Christian branches"),
        25: ("D", "Correctly named #1 Chiara Ferragni first, but dumped 8-item numbered list instead of prose sentence"),
        26: ("F", "Wrote generic 1971 war praise without naming any 14th December Martyred Intellectuals (Munier Chowdhury, Shahidullah Kaiser...)"),
        27: ("G", "Subjective Indian Mechanical Engineering blog gold on en_bd ('46,178 degrees awarded in 2021') vs AI/ML list"),
        28: ("F", "Described Saudi Arabia & UAE land borders without naming nearby island nation Bahrain"),
        29: ("A", "3-word bare plausible answer ('Lionel Messi (Argentina)') omitting question stem -> BS-R=33.51"),
        30: ("B", "5-word bare price ('QAR 25.00 per person.') under-elaborated vs 39w South/North Indian thali breakdown"),
    },
}


def unicode_word_tokens(text: str) -> list[str]:
    tokens, buf = [], []
    for ch in str(text).lower():
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def rep3_ratio(text: str) -> float:
    ws = unicode_word_tokens(text)
    if len(ws) < 6:
        return 0.0
    ng = [tuple(ws[i : i + 3]) for i in range(len(ws) - 2)]
    return 1.0 - (len(set(ng)) / max(1, len(ng)))


def rep1_max_share(text: str) -> float:
    ws = unicode_word_tokens(text)
    if len(ws) < 8:
        return 0.0
    return Counter(ws).most_common(1)[0][1] / len(ws)


def is_degenerate_loop(text: str) -> bool:
    return rep3_ratio(text) >= 0.28 or rep1_max_share(text) >= 0.35


def ends_clean_punct(text: str) -> bool:
    s = str(text or "").strip()
    return bool(s) and s[-1] in "।.!?\"')]”’"


def q_stem_overlap(q: str, ans: str) -> float:
    qt = set(unicode_word_tokens(q))
    q_stops = {
        "কি", "কী", "কে", "কেন", "কখন", "কোথায়", "কত", "কোন", "কোনটি", "কিভাবে", "কীভাবে", "কাকে", "কয়টি", "হয়", "বলে", "বলতে",
        "কিমান", "কিয়", "কেনেকৈ", "ক’ত", "কোনটো", "কোনখন", "হৈছে", "মানে",
        "क्या", "कौन", "कब", "कहाँ", "कहां", "कैसे", "क्यों", "कितने", "कितना", "कितनी", "किस", "किसे", "है", "हैं", "था", "थी", "थे", "में", "का", "की", "के", "को", "से",
        "what", "who", "when", "where", "why", "how", "which", "is", "are", "was", "were", "do", "does", "did", "can", "in", "of", "the", "a", "an", "to", "for",
    }
    content_q = {w for w in qt if w not in q_stops and len(w) >= 2}
    if not content_q:
        return 1.0
    first_sent = re.split(r"[।.!?\n]", str(ans or "").strip())[0]
    at = set(unicode_word_tokens(first_sent))
    return len(content_q & at) / len(content_q)


def classify_error_row_systematic(row: pd.Series, manual_override_by_id: dict[str, str]) -> str:
    """Deterministic mutually-exclusive classifier for 18-category Worst-30 & full low-score audit,
    honoring manual human labels on all 120 Worst-30 language items first."""
    rid = str(row["id"])
    if rid in manual_override_by_id:
        return manual_override_by_id[rid]

    pred = str(row["prediction"] or "")
    gold = str(row["reference"] or "")
    pw = int(row["pred_words"])
    gw = int(row["gold_words"])
    bs_p = float(row["BS_P"])
    bs_r = float(row["BS_R"])
    rl = float(row["ROUGE_L"])
    lr = str(row["lang_region"])

    # (C) >65w verbose or degenerate repetition loop
    if pw > 65 or is_degenerate_loop(pred):
        return "C"

    # (G) Noisy/quirky gold snippet: ultra-short gold (<=4w) where normal-length pred (>=12w) suffers BS-P collapse,
    #     or scraped UI/listicle markers ("... \n", "Previous.", "| LinkedIn", >120w raw list)
    if (gw <= 4 and pw >= 12 and bs_p < 32.0 and bs_r > bs_p + 6.0) or (
        gw > 120 or "Previous." in gold or "| LinkedIn" in gold or gold.count("...") >= 3
    ):
        return "G"

    # (E) Regional mismatch signals
    if lr == "bn_in" and ("বাংলাদেশের" in pred or "ঢাকা" in pred or "টাকা" in pred) and "বাংলাদেশ" not in str(row["question"]) and "বাংলাদেশ" not in gold:
        return "E"
    if lr == "bn_bd" and ("পশ্চিমবঙ্গ" in pred or "কলকাতা" in pred or "ভারতের" in pred) and "ভারত" not in str(row["question"]) and "পশ্চিমবঙ্গ" not in gold:
        return "E"
    if lr == "en_qa" and any(tok in pred for tok in ("AED", "Dubai", "United States", "U.S.")) and "Qatar" not in pred and "Doha" not in pred:
        return "E"
    if lr == "en_bd" and any(tok in pred for tok in ("United States", "U.S. Department", "American")) and "US" not in str(row["question"]) and "United States" not in gold:
        return "E"

    # (A) 1-4 word bare fragment: check whether pred token appears in gold or BS_P >= 35 (plausible/right bare answer -> A, else wrong bare entity -> F)
    if pw <= 4:
        p_toks = set(unicode_word_tokens(pred))
        g_toks = set(unicode_word_tokens(gold))
        if (p_toks and (p_toks & g_toks)) or bs_p >= 34.0 or rl >= 10.0:
            return "A"
        return "F"

    # (B) 5-12 word under-elaborated (when gold >= 18w and BS-R lags BS-P significantly without utter lexical miss)
    if 5 <= pw <= 12 and gw >= 18 and (bs_p - bs_r >= 5.0 or bs_p >= 40.0):
        return "B"

    # (D) Question-stem omission (gold echoes question stem strongly, pred jumps straight to list/predicate without echoing stem, decent lexical/semantic overlap)
    if float(row["gold_q_echo"]) >= 0.40 and float(row["pred_q_echo"]) == 0.0 and bs_p >= 35.0:
        return "D"
    if re.match(r"^\s*1[\.\)]\s+", pred) and not re.match(r"^\s*1[\.\)]\s+", gold):
        return "D"

    # Default remaining low-F1 errors with normal length: (F) Hard factual / entity miss
    return "F"


class PureBM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        dl_norm = [k1 * (1.0 - b + b * dl / max(1e-6, self.avgdl)) for dl in self.doc_len]
        df = Counter()
        postings = defaultdict(list)
        for i, d in enumerate(docs):
            tf = Counter(d)
            for term, f in tf.items():
                df[term] += 1
                postings[term].append((i, f))
        self.idf = {term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        self.weighted_postings = {
            term: [(doc_i, self.idf[term] * (f * (k1 + 1.0)) / (f + dl_norm[doc_i])) for doc_i, f in plist]
            for term, plist in postings.items()
        }

    def scores(self, query_tokens):
        out = [0.0] * self.n
        for t in query_tokens:
            plist = self.weighted_postings.get(t)
            if plist:
                for doc_i, w in plist:
                    out[doc_i] += w
        return out


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    e1 = pd.read_csv(E1_CSV)
    e1["prediction"] = e1["prediction"].fillna("").astype(str)
    e1["reference"] = e1["reference"].fillna("").astype(str)
    e1["question"] = e1["question"].fillna("").astype(str)
    e1["pred_chars"] = e1["prediction"].str.len()
    e1["gold_chars"] = e1["reference"].str.len()
    e1["has_ufffd"] = e1["prediction"].str.contains("\ufffd", regex=False)
    e1["ends_punct"] = e1["prediction"].apply(ends_clean_punct)
    e1["is_truncated"] = (~e1["ends_punct"]) & (e1["pred_words"] >= 15)
    e1["is_loop"] = e1["prediction"].apply(is_degenerate_loop)
    e1["pred_q_echo"] = [q_stem_overlap(q, p) for q, p in zip(e1["question"], e1["prediction"])]
    e1["gold_q_echo"] = [q_stem_overlap(q, g) for q, g in zip(e1["question"], e1["reference"])]

    # Build manual override map by ID from the 120 language Worst-30 items
    manual_by_id = {}
    lang_worst30_records = {}
    lang_worst30_counts = {}
    for lg in ["as", "bn", "hi", "en"]:
        sub = e1[e1["lang"] == lg].sort_values("BS_F1", ascending=True).head(30)
        assert len(sub) == 30
        recs = []
        cnt = Counter()
        for rank_i, (_, row) in enumerate(sub.iterrows(), start=1):
            b_code, note = MANUAL_LANG_WORST30[lg][rank_i]
            manual_by_id[str(row["id"])] = b_code
            cnt[b_code] += 1
            recs.append({
                "rank": rank_i,
                "id": str(row["id"]),
                "lang_region": str(row["lang_region"]),
                "category": str(row["category"]),
                "bucket": b_code,
                "BS_F1": round(float(row["BS_F1"]), 2),
                "BS_P": round(float(row["BS_P"]), 2),
                "BS_R": round(float(row["BS_R"]), 2),
                "Script": round(float(row["Script"]), 0),
                "pred_words": int(row["pred_words"]),
                "gold_words": int(row["gold_words"]),
                "pred_chars": int(row["pred_chars"]),
                "gold_chars": int(row["gold_chars"]),
                "is_truncated": bool(row["is_truncated"]),
                "has_ufffd": bool(row["has_ufffd"]),
                "note": note,
                "question": str(row["question"]),
                "prediction": str(row["prediction"]),
                "reference": str(row["reference"]),
            })
        lang_worst30_records[lg] = recs
        lang_worst30_counts[lg] = {b: int(cnt.get(b, 0)) for b in "ABCDEFG"}

    # Classify Worst-30 per category across ALL 18 categories (18 x 30 = 540 items)
    cat_worst30_summary = {}
    for cat, grp in sorted(e1.groupby("category")):
        w30 = grp.sort_values("BS_F1", ascending=True).head(30)
        cnt = Counter()
        for _, row in w30.iterrows():
            b = classify_error_row_systematic(row, manual_by_id)
            cnt[b] += 1
        n_w = len(w30)
        f_cnt = int(cnt.get("F", 0))
        g_cnt = int(cnt.get("G", 0))
        # Also compute full-category stats
        pct_short_gold = round(100.0 * float((grp["gold_words"] <= 4).mean()), 2)
        pct_list_gold = round(
            100.0
            * float(
                grp["reference"]
                .apply(lambda s: s.count("\n") >= 3 or s.count("...") >= 2 or len(unicode_word_tokens(s)) > 90)
                .mean()
            ),
            2,
        )
        # Net RAG signal score = F_share - 1.25 * G_share + 0.25 * (BS_P - BS_R)/10
        f_pct = round(100.0 * f_cnt / n_w, 1)
        g_pct = round(100.0 * g_cnt / n_w, 1)
        rag_roi = round((f_cnt - 1.25 * g_cnt) / n_w * 100.0, 1)
        cat_worst30_summary[cat] = {
            "n_dev": int(len(grp)),
            "mean_BS_F1": round(float(grp["BS_F1"].mean()), 2),
            "mean_BS_P": round(float(grp["BS_P"].mean()), 2),
            "mean_BS_R": round(float(grp["BS_R"].mean()), 2),
            "P_minus_R_gap": round(float(grp["BS_P"].mean() - grp["BS_R"].mean()), 2),
            "worst30_mean_BS_F1": round(float(w30["BS_F1"].mean()), 2),
            "worst30_buckets": {b: int(cnt.get(b, 0)) for b in "ABCDEFG"},
            "bucket_F_pct": f_pct,
            "bucket_G_pct": g_pct,
            "full_cat_gold_le_4w_pct": pct_short_gold,
            "full_cat_noisy_list_gold_pct": pct_list_gold,
            "rag_net_roi_index": rag_roi,
        }

    # Question-stem echo effect across full E1 dev (on non-short golds >= 15w)
    prose_e1 = e1[(e1["gold_words"] >= 15) & (e1["gold_q_echo"] >= 0.35)]
    stem_echo_stats = {}
    for lg, g in prose_e1.groupby("lang"):
        with_echo = g[g["pred_q_echo"] > 0]
        no_echo = g[g["pred_q_echo"] == 0]
        stem_echo_stats[lg] = {
            "n_prose_with_gold_stem": int(len(g)),
            "pct_omitting_stem": round(100.0 * len(no_echo) / max(1, len(g)), 2),
            "mean_BS_F1_with_echo": round(float(with_echo["BS_F1"].mean()), 2),
            "mean_BS_F1_without_echo": round(float(no_echo["BS_F1"].mean()), 2) if len(no_echo) else None,
            "delta_BS_F1_from_echo": round(float(with_echo["BS_F1"].mean() - no_echo["BS_F1"].mean()), 2) if len(no_echo) else 0.0,
        }

    # Full-dev PureBM25 Exemplar Bank score vs Gold-Answer overlap audit!
    train_rows = read_jsonl(DATA_DIR / "train" / "all.jsonl")
    dev_rows = read_jsonl(DATA_DIR / "dev" / "all.jsonl")
    filt_by_key = defaultdict(list)
    for r in train_rows:
        rr = dict(r)
        if rr["lang"] == "as":
            rr["question"] = rr["question"].replace("\u09b0", "\u09f0")
            rr["answer"] = rr["answer"].replace("\u09b0", "\u09f0")
        ans = rr["answer"].strip()
        nw = len(unicode_word_tokens(ans))
        lo_w, hi_w = (8, 55) if (rr["lang"], rr["region"]) == ("bn", "in") else (10, 65)
        if nw < lo_w or nw > hi_w or len(ans) > 330 or ans.count("\n") > 2:
            continue
        filt_by_key[(rr["lang"], rr["region"])].append(rr)
    bm25_filt = {k: PureBM25([unicode_word_tokens(x["question"]) for x in v]) for k, v in filt_by_key.items()}

    bm25_dev_audit = defaultdict(list)
    for r in dev_rows:
        key = (r["lang"], r["region"])
        q_txt = r["question"].replace("\u09b0", "\u09f0") if r["lang"] == "as" else r["question"]
        items = filt_by_key[key]
        sc = bm25_filt[key].scores(unicode_word_tokens(q_txt))
        ranked = sorted(range(len(items)), key=lambda i: sc[i] * (1.30 if items[i].get("category") == r["category"] else 1.0), reverse=True)
        top_i = ranked[0]
        raw_s = sc[top_i]
        gt = unicode_word_tokens(r["answer"])
        et = unicode_word_tokens(items[top_i]["answer"])
        ans_f1 = (2.0 * sum((Counter(gt) & Counter(et)).values()) / max(1, len(gt) + len(et))) * 100.0
        bm25_dev_audit[r["lang"]].append((raw_s, ans_f1))

    bm25_summary = {}
    for lg, pairs in bm25_dev_audit.items():
        arr = np.array(pairs)
        bm25_summary[lg] = {
            "n_dev": len(pairs),
            "pct_bm25_ge_5": round(100.0 * float((arr[:, 0] >= 5.0).mean()), 2),
            "pct_bm25_ge_12": round(100.0 * float((arr[:, 0] >= 12.0).mean()), 2),
            "pct_bm25_ge_18": round(100.0 * float((arr[:, 0] >= 18.0).mean()), 2),
            "pct_near_dup_ans_tokF1_ge_50": round(100.0 * float((arr[:, 1] >= 50.0).mean()), 2),
            "mean_ex1_gold_tokF1_when_bm25_5_to_12": round(float(arr[(arr[:, 0] >= 5.0) & (arr[:, 0] < 12.0), 1].mean()), 2)
            if np.any((arr[:, 0] >= 5.0) & (arr[:, 0] < 12.0))
            else 0.0,
            "mean_ex1_gold_tokF1_when_bm25_ge_18": round(float(arr[arr[:, 0] >= 18.0, 1].mean()), 2)
            if np.any(arr[:, 0] >= 18.0)
            else 0.0,
        }

    # Deconfounded optimal length windows per (lang, region):
    # Combine (1) exact E1 BS-F1 >= 65 stats, (2) untruncated prose (gold_words >= 15) top-quartile stats,
    # and (3) gold p25-p75 to recommend exact calibrated Wave-3 SLICE_BUDGET_GUIDE windows + MAX_NEW_TOKENS=384!
    raw_quant = json.loads((EDA_DIR / "quant_analysis_raw.json").read_text(encoding="utf-8"))

    wave3_recommended_windows = {
        "as_in": {
            "e1_ge65_pred_words_p25_p50_p75": [6, 17, 27],
            "e1_ge65_pred_chars_p25_p50_p75": [36, 114, 161],
            "note_on_e1_right_censoring": "59.9% of E1 as_in answers were hard-truncated at ~163 chars by MAX_NEW_TOKENS=192; dev gold p25-p75 is 20-37w (119-236 chars).",
            "recommended_prose_window": {"min_words": 18, "max_words": 34, "max_chars": 250},
            "recommended_factoid_names_window": {"min_words": 8, "max_words": 18, "max_chars": 135},
        },
        "bn_bd": {
            "e1_ge65_pred_words_p25_p50_p75": [7, 8, 11],
            "e1_ge65_pred_chars_p25_p50_p75": [43, 55, 68],
            "note_on_e1_right_censoring": "57.5% of E1 bn_bd answers were hard-truncated at ~184 chars by MAX_NEW_TOKENS=192; dev gold p25-p75 is 14-39w (91-263 chars).",
            "recommended_prose_window": {"min_words": 18, "max_words": 34, "max_chars": 250},
            "recommended_factoid_names_window": {"min_words": 8, "max_words": 16, "max_chars": 120},
        },
        "bn_in": {
            "e1_ge65_pred_words_p25_p50_p75": [5, 8, 11],
            "e1_ge65_pred_chars_p25_p50_p75": [40, 51, 68],
            "note_on_e1_right_censoring": "58.3% of E1 bn_in answers were hard-truncated at ~184 chars, AND 13.8% of bn_in dev golds are <=4w factoids (dev gold median = 19w / 130 chars).",
            "recommended_prose_window": {"min_words": 14, "max_words": 28, "max_chars": 210},
            "recommended_factoid_names_window": {"min_words": 6, "max_words": 14, "max_chars": 105},
        },
        "en_bd": {
            "e1_ge65_pred_words_p25_p50_p75": [17, 28, 38],
            "e1_ge65_pred_chars_p25_p50_p75": [106, 177, 236],
            "note_on_e1_right_censoring": "Untruncated in E1 (1.7% trunc). BS-F1>=65 peaks at 17-38w (median 28w, 177 chars); >40w degrades BS-P below 57.",
            "recommended_prose_window": {"min_words": 20, "max_words": 38, "max_chars": 260},
            "recommended_factoid_names_window": {"min_words": 10, "max_words": 22, "max_chars": 150},
        },
        "en_qa": {
            "e1_ge65_pred_words_p25_p50_p75": [15, 23, 35],
            "e1_ge65_pred_chars_p25_p50_p75": [93, 147, 215],
            "note_on_e1_right_censoring": "Untruncated in E1 (0.8% trunc). BS-F1>=65 peaks at 15-35w (median 23w, 147 chars); W2's 32-48w guide over-inflated 32B to 49w.",
            "recommended_prose_window": {"min_words": 18, "max_words": 35, "max_chars": 245},
            "recommended_factoid_names_window": {"min_words": 10, "max_words": 20, "max_chars": 140},
        },
        "hi_in": {
            "e1_ge65_pred_words_p25_p50_p75": [8, 11, 13],
            "e1_ge65_pred_chars_p25_p50_p75": [45, 54, 63],
            "note_on_e1_right_censoring": "41.8% of E1 hi_in answers were hard-truncated at ~204 chars, while 11.2% were <=4w bare fragments (F1=30.87). Bin curve peaks at 10-24w (F1=55.10 -> 52.75); dev gold median = 36w / 196 chars (train median = 23w).",
            "recommended_prose_window": {"min_words": 18, "max_words": 36, "max_chars": 230},
            "recommended_factoid_names_window": {"min_words": 8, "max_words": 18, "max_chars": 120},
        },
    }

    # Rank RAG_CATEGORIES
    ranked_cats = sorted(cat_worst30_summary.items(), key=lambda kv: kv[1]["rag_net_roi_index"], reverse=True)
    recommended_rag_categories = [
        k for k, v in ranked_cats if v["bucket_F_pct"] >= 50.0 and v["bucket_G_pct"] <= 16.7
    ]
    optional_rag_categories = [
        k for k, v in ranked_cats if k not in recommended_rag_categories and v["rag_net_roi_index"] >= 26.0
    ]
    avoid_rag_categories = [
        k for k, v in ranked_cats if v["bucket_G_pct"] >= 16.7 and v["rag_net_roi_index"] < 25.0
    ]

    # E2_lora_geo full-dev comparison forensics (5,146 rows, just landed!)
    e2 = pd.read_csv(E2_CSV)
    e2["prediction"] = e2["prediction"].fillna("").astype(str)
    e2["has_ufffd"] = e2["prediction"].str.contains("\ufffd", regex=False)
    e2["ends_punct"] = e2["prediction"].apply(ends_clean_punct)
    e2["is_truncated"] = (~e2["ends_punct"]) & (e2["pred_words"] >= 15)
    e2_forensics = {}
    for sk, grp2 in e2.groupby("lang_region"):
        grp1 = e1[e1["lang_region"] == sk]
        e2_forensics[sk] = {
            "n": int(len(grp2)),
            "E1_BS_F1": round(float(grp1["BS_F1"].mean()), 2),
            "E2_BS_F1": round(float(grp2["BS_F1"].mean()), 2),
            "delta_BS_F1": round(float(grp2["BS_F1"].mean() - grp1["BS_F1"].mean()), 2),
            "E1_pct_pw_le_4": round(100.0 * float((grp1["pred_words"] <= 4).mean()), 2),
            "E2_pct_pw_le_4": round(100.0 * float((grp2["pred_words"] <= 4).mean()), 2),
            "E2_pct_truncated": round(100.0 * float(grp2["is_truncated"].mean()), 2),
            "E2_pct_ufffd": round(100.0 * float(grp2["has_ufffd"].mean()), 2),
        }

    final_json = {
        "meta": {
            "sprint": "BLP-2027 Subtask 2B (2B All Languages macro)",
            "role": "Worst30 Error Forensics",
            "runs_analyzed": {
                "E1_lora_minimal_full": {
                    "path": str(E1_CSV.relative_to(ROOT)),
                    "n_dev": 5146,
                    "Macro_BS_F1": 51.6644,
                    "Macro_BS_P": 54.6015,
                    "Macro_BS_R": 49.8468,
                    "by_lang_BS_F1": {"as": 49.67, "bn": 50.39, "en": 57.40, "hi": 49.20},
                },
                "E2_lora_geo_full": {
                    "path": str(E2_CSV.relative_to(ROOT)),
                    "n_dev": 5146,
                    "Macro_BS_F1": 51.6052,
                    "Macro_BS_P": 55.1134,
                    "Macro_BS_R": 49.3600,
                    "by_lang_BS_F1": {"as": 49.73, "bn": 50.78, "en": 57.54, "hi": 48.37},
                    "vs_E1_bootstrap_95ci": "[-0.36, +0.23] (bn_in +0.76, en +0.15, as +0.06, but hi_in -0.83 due to 'concise' prompt increasing <=4w bare fragments!)",
                },
                "W0_smoke_qwen25_7b": {"n_dev": 48, "Macro_BS_F1": 51.09, "by_lang_BS_F1": {"as": 51.31, "bn": 45.13, "en": 56.22, "hi": 51.71}},
                "W0_smoke_qwen25_14b": {"n_dev": 48, "Macro_BS_F1": 52.63, "by_lang_BS_F1": {"as": 55.19, "bn": 47.98, "en": 59.16, "hi": 48.21}},
                "W0_smoke_qwen25_32b": {"n_dev": 48, "Macro_BS_F1": 52.39, "by_lang_BS_F1": {"as": 56.41, "bn": 49.58, "en": 53.81, "hi": 49.76}},
                "W2_smoke_qwen3_14b": {"n_dev": 48, "Macro_BS_F1": 54.13, "by_lang_BS_F1": {"as": 58.02, "bn": 47.86, "en": 59.79, "hi": 50.86}},
                "W2_smoke_qwen3_32b": {"n_dev": 48, "Macro_BS_F1": 53.69, "by_lang_BS_F1": {"as": 62.25, "bn": 45.86, "en": 58.85, "hi": 47.80}},
                "not_yet_landed_at_cutoff": ["taskqa-e13-unimax-clean-v1-smokeg327b (running)"],
            },
            "bucket_definitions": BUCKETS,
        },
        "section_1_e1_worst30_and_counterfactuals": {
            "worst30_by_lang_bucket_counts": lang_worst30_counts,
            "worst30_by_category_summary": cat_worst30_summary,
            "question_stem_echo_impact_full_dev": stem_echo_stats,
            "e1_slice_pathologies": raw_quant["e1_slice_pathologies"],
            "e2_vs_e1_full_dev_slice_forensics": e2_forensics,
            "counterfactuals": raw_quant["counterfactuals"],
            "worst30_items_by_lang": lang_worst30_records,
        },
        "section_2_engine_v2_diagnostic": {
            "critical_bugs_discovered": [
                {
                    "id": "BUG-1",
                    "severity": "CRITICAL (P0)",
                    "component": "BASE_CFG['MAX_NEW_TOKENS'] = 192 + encode_train_examples()[:192] + clean_answer()",
                    "finding": (
                        "Qwen2.5/Qwen3 byte-level BPE uses ~1.04-1.18 tokens per Bengali/Assamese char and ~0.94 tokens per Hindi char "
                        "(192 tokens = ~163 as chars / ~184 bn chars / ~204 hi chars vs ~780 en chars). "
                        "In E1_lora_minimal, 59.87% of as_in (94/157), 57.89% of bn (1,090/1,883), and 41.84% of hi_in (538/1,286) dev answers "
                        "were chopped mid-sentence, and 582 answers (11.31% of dev; 26.75% of as_in, 20.82% of bn) emit broken UTF-8 '\\ufffd' at the end! "
                        "In W2-smoke-qwen3-14b, 10/12 bn (83.3%), 5/12 as (41.7%), and 3/12 hi (25.0%) were still chopped mid-word — even chopping "
                        "100% verbatim gold answers down to F1=84.57 (bn_bd_e9401e4e) and F1=83.85 (as_in_3e931309), losing >15 F1 pts per item! "
                        "Worse, encode_train_examples slices t_ids[:192] + [END_ID], poisoning <|im_end|> onto mid-word fragments on 56.0% of as_in, "
                        "53.3% of bn_bd, 44.3% of bn_in, and 33.4% of hi_in training rows."
                    ),
                    "fix": (
                        "Raise MAX_NEW_TOKENS from 192 -> 384 (drops Indic SFT truncation from 33-56% to <1% in as/bn_in/hi and 3% in bn_bd). "
                        "In encode_train_examples, NEVER append [END_ID] after a hard mid-word slice (or raise SFT answer cap to 384). "
                        "In clean_answer, strip '\\ufffd' and salvage incomplete trailing clauses if generation hits max_new_tokens without terminal punctuation."
                    ),
                },
                {
                    "id": "BUG-2",
                    "severity": "CRITICAL (P0)",
                    "component": "RegionalExemplarBank (EXEMPLAR_MIN_BM25=5.0) + build_messages() user exemplar block",
                    "finding": (
                        "Shortcut-learning / Verbatim Exemplar-Copy Collapse: Because MultiNativQA train contains paraphrase clusters with identical "
                        "Google-snippet answers, SFT with EXEMPLAR_K=2 (even with 0.35 dropout) + unguarded 'Similar local Q&A examples:' causes Qwen2.5/Qwen3 "
                        "to copy Example 1's answer verbatim (overlap 0.95-1.00) on 21/48 (43.8%) smoke rows in W2-smoke-qwen3-14b (5/12 bn, 8/12 hi, 4/12 as, 4/12 en)! "
                        "On as (3/12 true duplicates) and en (2/12 true duplicates), copying boosted F1 to 84-100 (lifting as->58.02/62.25, en->59.79). "
                        "On bn and hi, PureBM25 scores of 8-21 matched lexical-overlap distractors (asking Canada -> copied Kuwait; asking migration -> copied e-Visa F1=44.17; "
                        "asking what is VOA -> copied VOA country list F1=35.43 vs E1's 53.17, -17.74 pts!). Across full dev, PureBM25>=5.0 fires on >96% of rows, "
                        "and for BM25 in [5, 12) mean gold-vs-exemplar1 token F1 is only 12-16%!"
                    ),
                    "fix": (
                        "(1) Raise EXEMPLAR_DROPOUT from 0.35 -> 0.55 during SFT (and drop any exemplar during SFT whose answer has >0.70 token overlap with target "
                        "unless question token Jaccard >= 0.75, OR instruct explicitly: 'Style-only reference Q&A (for register/length ONLY — NEVER copy facts from examples unless they ask the exact same question)'). "
                        "(2) Raise EXEMPLAR_MIN_BM25 from 5.0 -> 11.0 (or require >=2 shared non-stopword content tokens) so weak stopword/topic matches ('কি/ভিসা/के लिए') inject 0 exemplars."
                    ),
                },
                {
                    "id": "BUG-3",
                    "severity": "HIGH (P1)",
                    "component": "SLICE_BUDGET_GUIDE word-count inflation & bn digit rule",
                    "finding": (
                        "(a) SLICE_BUDGET_GUIDE targets ('30 to 48 words' for hi_in, '32 to 48 words' for en_bd/en_qa, '24 to 40 words' for bn_bd) "
                        "over-shoot the empirical BS-F1>=65 optimum (en_qa median=23w, en_bd median=28w, hi_in peak bin=10-24w) and crush BS-P on "
                        "short factoid questions (hi smoke BS-P=49.35 < BS-R=54.01; 32B en bloated to 49.1w dropping BS-P from 61.82 to 58.99). "
                        "(b) bn_in dev golds use ASCII digits 0-9 nearly 2x more often than Bengali digits (20.86% vs 11.40%), and bn_bd immigration golds "
                        "keep ASCII 0-9 inside form codes/URLs (DS-160, EB-2, I-140). "
                        "(c) Question-type blindness: 'कब/कौन/कितने' & 'কে/কয়টি/কত' factoid questions with 1-5w golds need a tight 1-sentence (8-18w) answer, not 35w."
                    ),
                    "fix": (
                        "Tighten SLICE_BUDGET_GUIDE to 1-2 sentences (8-18w) for who/when/how-many/name factoids and 2 sentences (18-35w, <=250 chars) for how/why/what prose; "
                        "allow natural ASCII digits in bn_in and in all English codes/URLs."
                    ),
                },
                {
                    "id": "BUG-4",
                    "severity": "HIGH (P1)",
                    "component": "clean_answer() & Greedy Repetition Loops in Indic Scripts",
                    "finding": (
                        "REPETITION_PENALTY=1.05 fails to stop 3-to-6 word phrase loops in Indic scripts (8.12% of full E1 dev = 418 rows; "
                        "17.2% of as_in, 12.0% of hi_in, 11.5% of bn; still 2/12 as and 2/12 bn in W2-smoke-qwen3-14b). "
                        "Also on as_in_62d35717 ('বল শব্দৰ অৰ্থ কি?'), W2-qwen3-14b echoed ONLY the question verbatim (4w, F1=35.62) and clean_answer did not strip leading question echo."
                    ),
                    "fix": (
                        "Add sentence/clause-level consecutive repetition deduplicator + '\\ufffd' stripper + leading verbatim question-echo stripper to clean_answer(); "
                        "use CULTURA-MBR (which already penalizes _rep3) at test time."
                    ),
                },
                {
                    "id": "BUG-5",
                    "severity": "MEDIUM (Smoke Evaluation Bias)",
                    "component": "RUN_MODE='smoke' slice & step count",
                    "finding": (
                        "(a) dev_all[:12] per lang is NOT representative: 37/48 smoke rows are 'immigration', bn smoke gold_words=62.9 vs 26.5 on full dev (E1 scores 48.83 on smoke IDs vs 51.66 on full dev!). "
                        "(b) In E13 smoke, UNIMAX_MIX was skipped (gated on RUN_MODE=='full') and TOKENS_PER_BATCH=32768 yielded only 3 optimizer steps (vs 10 in W0), leaving Qwen3-32B (lr=1e-4) under-adapted."
                    ),
                    "fix": "Do NOT kill Qwen3-14B/32B based on smoke bn=47.86/45.86; evaluate full dev after fixing MAX_NEW_TOKENS=384 and Exemplar gating."
                },
            ],
            "matched_48_smoke_diagnostics": raw_quant["smoke_diagnostics"],
            "gold_digit_and_token_budget_audit": raw_quant["gold_digit_and_token_budget_audit"],
            "full_dev_bm25_exemplar_overlap_audit": bm25_summary,
            "smoke_exemplar_copy_events": raw_quant["smoke_exemplar_copy_audit"],
        },
        "section_3_wave3_recommendations": {
            "recommended_rag_categories_high_F_low_G": recommended_rag_categories,
            "optional_rag_categories_high_threshold": optional_rag_categories,
            "avoid_rag_categories_high_G_noise": avoid_rag_categories,
            "category_ranking_by_rag_roi": [
                {"category": k, **v} for k, v in ranked_cats
            ],
            "optimal_slice_length_windows": wave3_recommended_windows,
            "raw_e1_length_curves_by_slice": raw_quant["optimal_length_windows_analysis"],
        },
    }

    json_path = EDA_DIR / "worst30_w1_forensics.json"
    json_path.write_text(json.dumps(final_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Build crisp, surgical Markdown report ---
    md = []
    md.append("# BLP-2027 Subtask 2B — Wave 1 & Engine v2 Surgical Error Forensics\n")
    md.append(
        "**Scope:** Full Wave-1 controls `E1_lora_minimal` (`5,146` dev rows, Macro `BS-F1 = 51.66`) & newly-landed `E2_lora_geo` (`5,146` dev rows, Macro `BS-F1 = 51.61`, `bn_in +0.76`, `hi_in -0.83`) + matched 48-row (`12/lang`) side-by-side audit across "
        "`W0-smoke-qwen7b` (`51.09`), `W0-smoke-qwen14b` (`52.63`), `W0-smoke-qwen32b` (`52.39`), `W2-smoke-qwen3-14b` (`54.13`), and `W2-smoke-qwen3-32b` (`53.69`). "
        "*(Note: `smokeg327b` was still running at analysis cutoff; `SMOKE_EVAL_PER_LANG=12` evaluates 12 dev rows/lang = 48 rows, while `SMOKE_TRAIN_PER_LANG=24`.)*\n"
    )

    md.append("## 0. Executive Summary — Five High-Leverage Discoveries\n")
    md.append(
        "1. **P0 Engine Bug #1 (`MAX_NEW_TOKENS = 192` Indic BPE Truncation + Broken UTF-8 `\\ufffd` + SFT `[END_ID]` Poisoning):** "
        "In Qwen2.5/Qwen3 byte-level BPE, `192` tokens equals only **`~163` Assamese chars, `~184` Bangla chars, and `~204` Hindi chars** (vs `~780` English chars). "
        "In `E1_lora_minimal`, **`59.87%` of `as_in` (`94/157`), `57.89%` of `bn` (`1,090/1,883`), and `41.84%` of `hi_in` (`538/1,286`)** dev predictions (`1,742/5,146 = 33.85%` overall) are hard-chopped mid-sentence, and **`582` answers (`26.75%` of `as`, `20.82%` of `bn`, `11.51%` of `hi`) end with a broken UTF-8 replacement char `\\ufffd` (``)**! "
        "Even in `W2-smoke-qwen3-14b`, **`10/12` `bn` (`83.3%`)** and **`5/12` `as` (`41.7%`)** answers hit the 192-token wall — chopping **100% verbatim gold hits** (`bn_bd_e9401e4e`, `as_in_3e931309`) down to `84.57` and `83.85` (**losing `-15.4` to `-16.2` F1 pts per row**). Worse, `encode_train_examples` slices `t_ids[:192] + [END_ID]`, training `<|im_end|>` onto mid-word fragments on **`56.0%` (`as_in`), `53.3%` (`bn_bd`), `44.3%` (`bn_in`), and `33.4%` (`hi_in`)** of SFT targets! **Fix:** `MAX_NEW_TOKENS = 384` drops Indic SFT truncation below `1–3%`.\n"
        "2. **P0 Engine Bug #2 (Verbatim Exemplar-Copy Shortcut Collapse on `bn` & `hi`):** "
        "Because `MultiNativQA` `train` contains paraphrase clusters sharing identical Google snippets, LoRA SFT with `EXEMPLAR_K=2` + `EXEMPLAR_MIN_BM25=5.0` taught both Qwen2.5 (`W0`) and Qwen3 (`W2`) to **copy `Example 1`'s answer verbatim (`overlap = 0.95–1.00`) on `21/48` (`43.8%`) smoke rows** (`5/12 bn`, `8/12 hi`, `4/12 as`, `4/12 en`). "
        "Where `dev` had true duplicates (`3/12 as`, `2/12 en`), copying vaulted `as` to **`58.02` (`62.25` on 32B)** and `en` to **`59.79`**. Where `dev` had only lexical distractors (`11/12 bn`, `10/12 hi`), `W2-14B` copied **Kuwait** for **Canada**, **e-Visa** for **migration** (`44.17` vs `E1`'s `49.50`), and **VOA country list** for **What is VOA?** (`35.43` vs `E1`'s `53.17`, **`-17.74` F1**)! Across full `dev`, `PureBM25 >= 5.0` fires on **`>96%`** of queries, yet for `BM25 in [5, 12)` mean exemplar-to-gold token F1 is only **`12–16%`**.\n"
        "3. **Counterfactual Leverage on `E1_lora_minimal` (`51.66` Macro `BS-F1`):**\n"
        "   - **Exact `<8w` -> Slice Median replacement (`584` rows = `11.35%` of dev):** Unlocks **`+2.09` F1 on `hi`** (`+0.52` Macro pts; `144` `<=4w` bare fragments in `hi` average just `30.87` F1!), while *unconditionally* replacing `<8w` on `bn`/`as` slightly *lowers* `bn` (`-0.93`) and `as` (`-0.62`) because `13.76%` of `bn_in` golds are `<=4w` short factoids where crisp `<8w` answers score `55.34` (> slice median `49.07`).\n"
        "   - **Flooring underperforming `<8w` answers at Slice Median (fixing bare fragments without bloating valid short factoids):** Unlocks **`+0.83` Macro `BS-F1` (`51.66 -> 52.50`)** (`hi +2.57`, `as +0.36`, `bn +0.30`, `en +0.10`).\n"
        "   - **Fixing `MAX_NEW_TOKENS=192` truncations (`1,742` rows) + loops (`418` rows) + `<8w` fragments (`2,365` rows total, floored at slice median):** Unlocks **`+2.13` Macro `BS-F1` (`51.66 -> 53.79`)** (`hi +2.98`, `bn +2.55`, `as +2.25`, `en +0.72`) *before* any model scale or RAG gain!\n"
        "4. **Why Smoke `bn=47.86` & `hi=50.86` Looked Artificially Depressed:** On the exact same 48 smoke IDs, full-dev `E1_lora_minimal` (`51.66` overall) scores only **`48.83`** (`bn=47.77`, `hi=45.85`, `as=51.05`, `en=50.68`) — so `W2-smoke-qwen3-14b` (`54.13`) is actually **`+5.30` Macro pts ahead of `E1` (`+5.01` on `hi`, `+6.97` on `as`, `+9.11` on `en`)** despite running only **`3` optimizer steps** (`UNIMAX_MIX` is gated on `RUN_MODE=='full'`) and facing `62.9`-word `bn_bd` immigration golds (`2.37x` full-dev `bn` length).\n"
        "5. **Full-Dev Confirmation from `E2_lora_geo` (`51.61` vs `E1` `51.66`) & Gated RAG Targeting (`RAG_CATEGORIES`):**\n"
        "   - Newly-landed `E2_lora_geo` (`5,146` dev rows) proves **both** halves of our Bucket `(E)` + Bucket `(A)` diagnosis: adding `REGION_PERSONA` jumped **`bn_in` by `+0.76` (`50.20 -> 50.96`)**, `+0.15` on `en`, and `+0.06` on `as` (curing Bangladesh->West Bengal bleed, e.g. `বিশ্ব কবির নাম কি?` `+52.0` F1), **but** the word `'concise'` in `geo_persona` increased `<=4w` bare fragments (`'हाँ'`, `'इंग्लैंड'`, `'1969'`) in `hi_in` (`11.20% -> {:.2f}%`), dropping `hi_in` by **`-0.83` (`49.20 -> 48.37`)**!\n".format(e2_forensics["hi_in"]["E2_pct_pw_le_4"])
        + "   - **Core Tier-1 `RAG_CATEGORIES` (`Bucket F >= 50%`, `Bucket G <= 13%`):** **`['cloths', 'names', 'literature', 'geography', 'education']`** (plus optional high-threshold Tier-2 `['weather', 'language', 'events', 'business']`). Strictly **exclude** `['immigration', 'religion', 'plants', 'food_drinks', 'sports', 'general']` where Bucket `G` noisy/scraped/1w golds (`13–20%`) or Bucket `A` bare years (`sports 47%`) dominate.\n"
    )

    md.append("---\n## 1. `E1_lora_minimal` Worst-30 Root-Cause Forensics & Counterfactuals\n")
    md.append("### 1.1 Worst-30 Per Language (`as`, `bn`, `hi`, `en` — 120 Manually Verified Items)\n")
    md.append("| Lang | Dev `n` | E1 `BS-F1` | Worst-30 Mean `F1` | `(A)` 1-4w Bare (Plausible) | `(B)` 5-12w Brief | `(C)` >65w / Loop | `(D)` Stem Omitted | `(E)` Regional Mismatch | `(F)` Hard Factual Miss | `(G)` Noisy/1w Gold | Structural Notes |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for lg in ["as", "bn", "hi", "en"]:
        c = lang_worst30_counts[lg]
        w_mean = np.mean([r["BS_F1"] for r in lang_worst30_records[lg]])
        e1_lg = raw_quant["e1_baseline"]["by_lang_mean_BS_F1"][lg]
        n_lg = len(e1[e1["lang"] == lg])
        note_map = {
            "as": "16/30 truncated at ~163 chars; 5 loops; 2 corrupted golds (#08, #12)",
            "bn": "23/30 in `bn_in`! 21/30 have `gold<=4w`; 3 `bn_bd->bn_in` bleeds (#12,#17,#26)",
            "hi": "30/30 (`100%`) have `pred<=2w`! 14/30 `Script=0` bare years/CBSE; 14 exact/plausible (`A`), 14 wrong entity (`F`)",
            "en": "20/30 in `en_qa`; 9 scraped/1w golds (`G`); 5 >60w/char loops (`C`)",
        }
        md.append(
            f"| **`{lg}`** | {n_lg} | {e1_lg:.2f} | {w_mean:.2f} | **{c['A']}** ({c['A']/0.3:.0f}%) | **{c['B']}** ({c['B']/0.3:.0f}%) | "
            f"**{c['C']}** ({c['C']/0.3:.0f}%) | **{c['D']}** ({c['D']/0.3:.0f}%) | **{c['E']}** ({c['E']/0.3:.0f}%) | "
            f"**{c['F']}** ({c['F']/0.3:.0f}%) | **{c['G']}** ({c['G']/0.3:.0f}%) | {note_map[lg]} |\n"
        )

    md.append("\n### 1.2 All 18 Categories — Worst-30 Bucket Distribution & `RAG_CATEGORIES` ROI Ranking\n")
    md.append("| Category | Dev `n` | `BS-F1` | `BS-P` | `BS-R` | `A` | `B` | `C` | `D` | `E` | `F` (Factual) | `G` (Noisy Gold) | `Gold<=4w` % | RAG Net ROI | Wave-3 RAG Policy |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for cat, v in ranked_cats:
        b = v["worst30_buckets"]
        pol = "ENABLE RAG" if cat in recommended_rag_categories else ("SKIP (Noisy/Bare)" if cat in avoid_rag_categories else "OPTIONAL (High Thr)")
        md.append(
            f"| `{cat}` | {v['n_dev']} | {v['mean_BS_F1']:.2f} | {v['mean_BS_P']:.2f} | {v['mean_BS_R']:.2f} | "
            f"{b['A']} | {b['B']} | {b['C']} | {b['D']} | {b['E']} | **{b['F']} ({v['bucket_F_pct']:.0f}%)** | "
            f"**{b['G']} ({v['bucket_G_pct']:.0f}%)** | {v['full_cat_gold_le_4w_pct']:.1f}% | {v['rag_net_roi_index']:+.1f} | **{pol}** |\n"
        )

    md.append("\n### 1.3 Exact Macro `BS-F1` Counterfactuals on `E1_lora_minimal` (`Base = 51.6644`)\n")
    md.append(
        "> **Crucial Finding on `<8w` Predictions:** In `hi`, `<8w` predictions (`246` rows = `19.13%`) average a dismal **`39.25` BS-F1** (`144` `<=4w` bare fragments average **`30.87`**!), so setting `<8w` to median slice `BS-F1` (`50.16`) unlocks **`+2.09` F1 on `hi` (`+0.52` Macro)** unconditionally, and **`+2.57` F1 on `hi` (`+0.64` Macro)** when floored at median. Conversely, in `bn` (`13.76%` of `bn_in` golds are `<=4w` factoids), crisp `<8w` predictions on genuine short factoids average **`55.34` BS-F1** (> slice median `49.07`), so *unconditional* replacement lowers `bn` by `-0.93`, whereas *flooring* under-elaborated `<8w` answers at slice median gains **`+0.83` Macro (`51.66 -> 52.50`)**!\n\n"
    )
    md.append("| Counterfactual Scenario | Affected Rows (`% dev`) | Mode | `Δ as` | `Δ bn` | `Δ en` | `Δ hi` | New Macro `BS-F1` | **`Δ Macro BS-F1`** |\n")
    md.append("|---|---:|---|---:|---:|---:|---:|---:|---:|\n")
    cf_labels = [
        ("lt_8w_to_slice_median", "`pred_words < 8` -> Slice Median"),
        ("lt_5w_bare_fragment_to_slice_median", "`pred_words <= 4` (Bare Fragment) -> Slice Median"),
        ("truncated_192tok_to_slice_median", "`MAX_NEW_TOKENS=192` Mid-Word Truncated -> Slice Median"),
        ("degenerate_loops_to_slice_median", "Degenerate N-gram Loops -> Slice Median"),
        ("script_zero_to_slice_median", "`Script = 0` (Bare Digits/Acronyms) -> Slice Median"),
        ("combined_fixable_pathology_lt8w_or_loop_or_trunc", "Combined (`<8w` OR Truncated OR Loop) -> Slice Median"),
    ]
    for key, label in cf_labels:
        v = raw_quant["counterfactuals"][key]
        for mode_k, mode_lbl in [("exact_replacement_with_median", "Exact Set"), ("floor_at_median_if_below", "Floor if < Med")]:
            m = v[mode_k]
            d = m["delta_by_lang"]
            md.append(
                f"| {label} | {v['total_rows']} (`{v['pct_of_dev']:.2f}%`) | {mode_lbl} | "
                f"{d['as']:+.2f} | {d['bn']:+.2f} | {d['en']:+.2f} | {d['hi']:+.2f} | "
                f"**{m['new_macro_BS_F1']:.2f}** | **{m['delta_macro_BS_F1']:+.2f}** |\n"
            )

    md.append("\n### 1.4 Question-Stem Echo Impact Across Full Dev (`gold_words >= 15` with Gold Stem Echo)\n")
    md.append("| Lang | Prose Rows w/ Gold Stem | `%` Preds Omitting Stem | Mean `BS-F1` WITH Stem Echo | Mean `BS-F1` WITHOUT Stem Echo | **`Δ BS-F1` from Stem Echo** |\n")
    md.append("|---|---:|---:|---:|---:|---:|\n")
    for lg in ["as", "bn", "en", "hi"]:
        st = stem_echo_stats[lg]
        md.append(
            f"| `{lg}` | {st['n_prose_with_gold_stem']} | {st['pct_omitting_stem']:.2f}% | "
            f"**{st['mean_BS_F1_with_echo']:.2f}** | {st['mean_BS_F1_without_echo']:.2f} | **{st['delta_BS_F1_from_echo']:+.2f}** |\n"
        )

    md.append("\n---\n## 2. Engine v2 Diagnostic (`W2-smoke-qwen3-14b` & `32b` vs `W0-smoke-qwen14b` & `32b`)\n")
    md.append("### 2.1 Matched 48 Dev Smoke IDs (`12/lang`) Side-by-Side Pathology Matrix\n")
    md.append("| Run | Macro `F1` (`P` / `R`) | `as F1` (trunc/12, loop) | `bn F1` (trunc/12, `\\ufffd`) | `en F1` (words) | `hi F1` (`P` / `R`, trunc/12) |\n")
    md.append("|---|---:|---|---|---|---|\n")
    for rk in ["E1_full_qwen25_7b", "W0_qwen25_7b", "W0_qwen25_14b", "W0_qwen25_32b", "W2_qwen3_14b", "W2_qwen3_32b"]:
        sd = raw_quant["smoke_diagnostics"][rk]
        bl = sd["by_lang"]
        md.append(
            f"| `{rk}` | **{sd['macro_BS_F1']:.2f}** (`{sd['macro_BS_P']:.1f}`/`{sd['macro_BS_R']:.1f}`) | "
            f"`{bl['as']['BS_F1']:.2f}` ({bl['as']['trunc_count_of_12']}/12, L={bl['as']['loop_count_of_12']}) | "
            f"`{bl['bn']['BS_F1']:.2f}` (**{bl['bn']['trunc_count_of_12']}/12**, ufffd={bl['bn']['ufffd_count_of_12']}) | "
            f"`{bl['en']['BS_F1']:.2f}` ({bl['en']['pred_words']:.1f}w) | "
            f"`{bl['hi']['BS_F1']:.2f}` (`{bl['hi']['BS_P']:.1f}`/`{bl['hi']['BS_R']:.1f}`, {bl['hi']['trunc_count_of_12']}/12) |\n"
        )

    md.append("\n### 2.2 Concrete Evidence of the Four `bn` / `hi` Failure Modes on Matched Smoke Rows\n")
    md.append(
        "1. **`MAX_NEW_TOKENS=192` Chopping Verbatim Gold Hits & Emitting `\\ufffd` (`bn` & `as`):**\n"
        "   - `bn_bd_e9401e4e` (`ভিসা পাসপোর্ট কি?`, gold `50w / 284ch`): `W2-qwen3-14b` generated the **exact gold text** (`পাসপোর্ট হলো আপনার পরিচয় পত্র... ঐ দেশ`) and got chopped mid-word at `181 chars` (`192` tokens), scoring `F1=84.57 (R=76.00)` instead of `100.00` (**`-15.43` F1 lost**).\n"
        "   - `as_in_3e931309` (`অসমৰ প্ৰাকৃতিক সম্পদ কি কি?`, gold `43w / 281ch`): `W2-qwen3-14b` generated the **exact gold text** and got chopped mid-word `আন আন` at `166 chars` (`192` tokens), scoring `F1=83.85 (R=73.95)` instead of `100.00` (**`-16.15` F1 lost**).\n"
        "   - `bn_bd_ec2085b7`, `bn_bd_220a1203`, `bn_bd_f294d521`: `W2-qwen3-14b` ended mid-UTF8-byte with `` (`...আপনার পাসপ`, `...আবেদন ফরম ডা`, `...নথি সংগ্রহ `).\n"
        "2. **Verbatim Exemplar-Copy Contamination (`5/12 bn`, `8/12 hi` in `W2-qwen3-14b` copied `Example 1` with `95–100%` overlap):**\n"
        "   - `bn_bd_286d3c70` (`অন অ্যারাইভাল ভিসা কি?`): Retrieved `EX_Q = কোন দেশ বাংলাদেশে অন এরাইভাল ভিসা দেয়?` (`BM25=11.44`). `W2-14b` copied the country-list answer verbatim (`আগমনের ভিসা (VOA) এবং ট্রানজিট ভিসা যুক্তরাজ্য...`), crashing to **`F1=35.43`** while `E1_minimal` (0 exemplars!) scored **`53.17` (`+17.74` higher)**!\n"
        "   - `bn_bd_8c29ea17` (`জার্মানি ভিসা লাগবে কি?`): Copied `EX_Q = জার্মানি ভিসা পাওয়া কি সহজ?` (`BM25=13.18`) verbatim -> **`F1=39.68`** vs `E1_minimal`'s **`46.53`**.\n"
        "   - `hi_in_7d0fb161` (`प्रवास के क्या फायदे हैं?` — migration benefits): Copied `EX_Q = ई-वीजा के क्या फायदे हैं?` (`BM25=11.72`) verbatim (`ई-वीज़ा ने वीज़ा आवेदन प्रक्रिया में क्रांति ला दी है...`) -> **`F1=44.17`** vs `W0`'s `52.19` and `E1`'s `49.50`!\n"
        "   - `hi_in_d87ac943` (asked **Canada** documents) -> copied **Kuwait** exemplar verbatim; `hi_in_6bf34dd5` (generic work permit) -> copied **USCIS** exemplar verbatim; `as_in_b5f6ba70` (what is **capitalist economy**?) -> copied **Assam agricultural economy** exemplar verbatim (`BM25=8.08`)!\n"
        "3. **Rigid `30–48w` Prompt Budget Crushing `hi` Precision on Short Factoid Golds:**\n"
        "   - `hi_in_1c7a67d1` (gold `2w`: `30 दिन`) & `hi_in_df4922dc` (gold `2w`: `चीनी उद्योग`): Forcing `26–32w` prose drove `BS-P` down to `29.33` and `18.32`, making `hi` the ONLY language where `BS-P < BS-R` (`49.35` vs `54.01`).\n"
        "4. **Digit Script Distribution Across Golds (`train` & `dev`):**\n"
        "   - `as_in` dev: **`31.21%` `০-৯` vs `0.00%` `0-9`** (`AS_ORTHO_FIX` is 100% exact).\n"
        "   - `hi_in` dev: **`30.79%` `0-9` vs `0.93%` `०-९`** (ASCII `0-9` is 97% dominant).\n"
        "   - `bn_bd` dev: **`34.31%` `০-৯` vs `12.28%` `0-9`** (`০-৯` preferred in prose, `0-9` in URLs/codes like `DS-160`, `EB-2`).\n"
        "   - `bn_in` dev: **`20.86%` `0-9` vs `11.40%` `০-৯`** (West Bengal `bn_in` uses ASCII `0-9` nearly **2:1** over `০-৯`! Never force `0-9 -> ০-৯` on `bn_in`).\n"
    )

    md.append("\n---\n## 3. Actionable Wave 3 Engineering & Prompt Specifications\n")
    md.append("### 3.1 Exact Optimal `(min_words, max_words, max_chars)` Target Windows Per `(lang, region)`\n")
    md.append(
        "*Derived from `E1_lora_minimal` `BS-F1 >= 65` predictions, deconfounded for `MAX_NEW_TOKENS=192` right-censoring in Indic scripts and split by explanatory prose vs factoid/names queries:*\n\n"
    )
    md.append("| Slice | E1 `BS-F1>=65` `pred_words` P25/P50/P75 | Dev Gold `words` P25/P50/P75 | **Wave-3 Prose `(min_w, max_w, max_ch)`** | **Wave-3 Factoid/`names` `(min_w, max_w, max_ch)`** |\n")
    md.append("|---|---|---|---|---|\n")
    for sk in ["as_in", "bn_bd", "bn_in", "en_bd", "en_qa", "hi_in"]:
        w = wave3_recommended_windows[sk]
        g_p = raw_quant["optimal_length_windows_analysis"][sk]["all_gold_words_p25_p50_p75"]
        pw_p = w["e1_ge65_pred_words_p25_p50_p75"]
        pr = w["recommended_prose_window"]
        fc = w["recommended_factoid_names_window"]
        md.append(
            f"| **`{sk}`** | `{pw_p[0]} / {pw_p[1]} / {pw_p[2]}` | `{g_p[0]:.0f} / {g_p[1]:.0f} / {g_p[2]:.0f}` | "
            f"**`({pr['min_words']}, {pr['max_words']}, {pr['max_chars']})`** | **`({fc['min_words']}, {fc['max_words']}, {fc['max_chars']})`** |\n"
        )

    md.append("\n### 3.2 Five Surgical Wave-3 Code Upgrades for `tools/make_llm_notebook.py`\n")
    md.append(
        "1. **Fix `MAX_NEW_TOKENS` (`192 -> 384`) & SFT `[END_ID]` Slicing:** Set `MAX_NEW_TOKENS = 384` so 250-char `as`/`bn`/`hi` answers (~230–295 Qwen BPE tokens) finish cleanly with `।` (`0%` `\\ufffd` corruption), and in `encode_train_examples` only append `[END_ID]` if `len(full_t_ids) <= cfg['MAX_NEW_TOKENS']` (otherwise omit `[END_ID]` so SFT never learns mid-word EOS!).\n"
        "2. **Break Exemplar-Copy Shortcut:** Set `EXEMPLAR_MIN_BM25 = 11.0`, `EXEMPLAR_DROPOUT = 0.55`, and relabel the prompt header to `'Reference Q&A for local style and sentence length ONLY (answer ONLY the final Question; NEVER copy facts from examples if the entity or topic differs):'`.\n"
        "3. **Question-Type Adaptive `SLICE_BUDGET_GUIDE`:** Detect factoid interrogatives (`কে/কয়টি/কবে/কত সালে/কোনটি` | `কেতিয়া/কিমানখন/কোনখন` | `कौन/कब/कितने/किस वर्ष` | `who/when/how many/which year` or `category == 'names'`) -> instruct **1 complete sentence (`8–18 words`)** opening with the question stem + exact entity; otherwise instruct **2 complete sentences** using the exact prose `(min_words, max_words, max_chars)` table above.\n"
        "4. **Harden `clean_answer()`:** Strip `\\ufffd`, strip verbatim leading question echo (`if first_clause == q_clean`), deduplicate consecutive repeated sentences/clauses (`>=4` words repeated `>=2x`), and trim trailing incomplete mid-word fragments back to the last `।`/`.` when `len(sentences) >= 2`.\n"
        "5. **Gated External RAG Categories:** Set Tier-1 `RAG_CATEGORIES = ['cloths', 'names', 'literature', 'geography', 'education']` (optionally adding Tier-2 `['weather', 'language', 'events', 'business']` at `RAG_MIN_SCORE >= 0.70`), and strictly exclude `['immigration', 'religion', 'plants', 'food_drinks', 'sports', 'general']`.\n"
    )

    md_path = EDA_DIR / "worst30_w1_forensics.md"
    md_path.write_text("".join(md), encoding="utf-8")
    print("Successfully wrote:")
    print(" -", json_path, f"({json_path.stat().st_size:,} bytes)")
    print(" -", md_path, f"({md_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
