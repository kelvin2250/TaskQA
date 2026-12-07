# BLP-2027 Task 2 — Dataset Forensics & EDA Report

## 1. Split Overview

| Split | Total | Bangla (`bn`) | English (`en`) | Assamese (`as`) | Hindi (`hi`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | **37,301** | 13,909 | 12,973 | 1,131 | 9,288 |
| `dev` | **5,146** | 1,883 | 1,820 | 157 | 1,286 |
| `dev_test` | **10,392** | 3,667 | 3,435 | 545 | 2,745 |

## 2. Regional Breakdown & Answer Length Profile (`train`)

| Lang_Region | Count | Q Words (p50) | Ans Words (p10 / p50 / p90) | Ans Chars (p50) | Gold Script Fidelity |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `as_in` | 1,131 | 5.0 | 7.0 / **28.0** / 42.0 | 183.0 | 0.9991 |
| `bn_bd` | 7,018 | 5.0 | 8.0 / **29.0** / 47.0 | 196.0 | 0.9953 |
| `bn_in` | 6,891 | 5.0 | 3.0 / **24.0** / 43.0 | 165.0 | 0.9864 |
| `en_bd` | 4,761 | 7.0 | 19.0 / **39.0** / 53.0 | 251.0 | 0.9929 |
| `en_qa` | 8,212 | 7.0 | 11.0 / **37.0** / 52.0 | 230.0 | 0.9971 |
| `hi_in` | 9,288 | 7.0 | 3.0 / **23.0** / 55.0 | 126.0 | 0.9874 |

## 3. Category Distribution (`train`, 18 Topics)

| Category | Count |
| :--- | ---: |
| `general` | 4,514 |
| `food_drinks` | 3,226 |
| `plants` | 2,548 |
| `religion` | 2,251 |
| `business` | 2,075 |
| `names` | 2,037 |
| `geography` | 2,030 |
| `literature` | 2,018 |
| `animals` | 2,007 |
| `tradition` | 1,914 |
| `weather` | 1,822 |
| `immigration` | 1,789 |
| `sports` | 1,750 |
| `travel` | 1,693 |
| `education` | 1,668 |
| `language` | 1,503 |
| `events` | 1,495 |
| `cloths` | 961 |
