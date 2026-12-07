# Publication Tables: 280-Layer Spectral Geometry & 18-Category Forensics

**Computed directly from the 5 exact `Qwen3-14B` `r=32` checkpoints (`280` layers each, `513.9 MB` × 5)**.
- Mean variance/Frobenius energy retained by `svd_topk=22/32` on `C4`: **`89.56%`** (truncates bottom-10 SGD noise singular directions while keeping `89.56%` signal energy).

## Table 1: All-Pairs 280-Layer Spectral & Grassmann Overlap (`5` Trajectories, `10` Pairs)

| Trajectory Pair | Mean `cos(ΔW)` | `Grassmann(col B)` (%) | `Grassmann(row A)` (%) | Geometric Regime |
|---|---:|---:|---:|---|
| C1 (s42 Base) vs C4 (s1337 NEFT) | `0.0123` | `3.96%` | `0.75%` | Cross-Basin Orthogonal (`~Random`) |
| C1 (s42 Base) vs T3 (s2027 Janus) | `0.0120` | `3.88%` | `0.74%` | Cross-Basin Orthogonal (`~Random`) |
| C1 (s42 Base) vs S1 (s1337 SimPO) | `0.0122` | `3.95%` | `0.75%` | Cross-Basin Orthogonal (`~Random`) |
| C1 (s42 Base) vs T4 (s3407 AsBridge) | `0.0124` | `3.95%` | `0.74%` | Cross-Basin Orthogonal (`~Random`) |
| C4 (s1337 NEFT) vs T3 (s2027 Janus) | `0.0140` | `4.13%` | `0.78%` | Cross-Basin Orthogonal (`~Random`) |
| C4 (s1337 NEFT) vs S1 (s1337 SimPO) | `0.9991` | `99.85%` | `99.98%` | **Same-Basin Collinear (`99.9%+`)** |
| C4 (s1337 NEFT) vs T4 (s3407 AsBridge) | `0.0139` | `4.15%` | `0.77%` | Cross-Basin Orthogonal (`~Random`) |
| T3 (s2027 Janus) vs S1 (s1337 SimPO) | `0.0139` | `4.12%` | `0.78%` | Cross-Basin Orthogonal (`~Random`) |
| T3 (s2027 Janus) vs T4 (s3407 AsBridge) | `0.0134` | `4.07%` | `0.77%` | Cross-Basin Orthogonal (`~Random`) |
| S1 (s1337 SimPO) vs T4 (s3407 AsBridge) | `0.0138` | `4.14%` | `0.77%` | Cross-Basin Orthogonal (`~Random`) |

## Table 2: Merge-Operator Spectral Preservation Across All 280 Layers (`C4, S1, T3, T4`)

| Merge Operator (`W4-G1` Exact Spec) | Algebraic Rank | `σ_1 / σ_1_C4` (`280L` / `70L`) | `||ΔW||_F / ||ΔW||_C4` (`280L` / `70L`) | `||ΔW||_F / target_norm` | Stable Rank (`280L` / `70L`) | Empirical `W4-G1` Greedy BS-F1 (`n=5,146`) |
|---|---:|---:|---:|---:|---:|---|
| Single `C4` Reference (`[0] c4_clean_ctrl` / `[1] c4_v24_eos`) | `32` | `1.000x` / `1.000x` | `1.000x` / `1.000x` | `1.000x` | `5.84` / `5.88` | `57.94` (no EOS) / `58.05` (`+Soft EOS`, `p=0.049`) |
| Intra-Basin Linear (`[2] 0.76 C4 + 0.24 S1` + `Soft EOS`) | `~56.5` (`eff 32`) | `1.000x` / `1.000x` | `1.000x` / `1.000x` | `1.000x` | `5.84` / `5.88` | `58.15` (`BS-R = 57.68`, `as = 58.49`, `hi = 56.97`) |
| **Rank-66** `svd_topk=22 CT-KnOTS` + `NormPreserve` (`[4] [C4, T3, T4]`) | **`66`** | `0.656x` / `0.658x` | `0.954x` / `0.955x` | `1.000x` | `12.44` / `12.54` | `57.66` (rotated-basis TIES sign-trimming distortion + `1.0x target_norm` rescaling) |
| **Rank-88** `5-Way HBSM + svd_topk=22 CT-KnOTS` + `NormPreserve` (`[5]`) | **`88`** | `0.615x` / `0.619x` | `0.950x` / `0.952x` | `1.000x` | `14.53` / `14.63` | `57.81` (`Script = 99.99%`) |
| **Rank-96 `Iso-C` Polar Whitening (`[3] norm_preserve=False` + `Soft EOS`)** | **`96`** | `0.126x` / `0.126x` | `0.514x` / `0.513x` | `0.510x` | **`96.00`** / **`96.00`** | **`58.71` (`+0.77` vs `[0]`, `95% CI [+0.32, +1.25]`, `p=0.0005` PASS; `+0.36` over `Qwen3-32B` `58.35` [`p=0.0505`] at `45%` params)** |

### Table 2B: Exact `2x2` Factorial Isolation of `Iso-C` Mechanism on `[0.46 C4, 0.27 T3, 0.27 T4]` (`W4-G3`, `n=5,146`, All Algebraic Rank = `96`)

| Norm Regime \ Spectral Operator | **Anisotropic Linear** (`∑ w_k ΔW_k`) | **Isotropic Polar Whitening (`Iso-C`)** | **Pure Spectral Whitening Gain (`Iso-C − Linear`)** |
|---|---:|---:|---:|
| **`norm_preserve=True`** (`1.00x target_norm` Rescaling; `1.66x–1.97x` Inflation over Convex Sum) | `57.28` (`P=59.55 / R=56.10, R-L=26.12`) | `57.61` (`P=59.64 / R=56.62, R-L=26.21`; `-0.53` vs `Linear False`, `CI [-0.99, -0.07]`) | **`+0.33`** |
| **`norm_preserve=False`** (Natural Convex-Combination Scale: `0.609x ||ΔW_C4||_F` Linear / `0.514x ||ΔW_C4||_F` Iso-C) | `58.13` (`P=60.67 / R=56.73, R-L=26.48`) | **`58.71`** (`P=60.62 / R=57.81, R-L=27.42`) | **`+0.58` (`95% CI [+0.19, +1.00]`, `p = 0.0025` PASS!)** |
| **Anti-Overscaling Gain (`False − True`)** | **`+0.85` (`95% CI [+0.37, +1.28]`, `p < 0.0005` [`0/2000`])** | **`+1.10`** (`58.71 − 57.61`) | **Total `2x2` Synergy = `+1.43` pts (`57.28 -> 58.71`)** |

> **Collinearity Boundary Condition (`W4-G3` Spec `[4] hbsm_isoc_4way_eos = 46.71`)**: Applying `Iso-C` (`svd_topk=0`) after linear intra-basin blending `0.78 C4 + 0.22 S1` expands algebraic rank to `128` (`32` signal modes + `32` tiny `~10^-3` collinear `C4 − S1` residual modes + `64` `T3/T4` modes) and whitens those `32` near-zero difference modes up to uniform `s_mean` (`~100x` noise amplification, dropping BS-F1 to `46.71`). Hence **Rank-Union Polar Whitening (`Iso-C`) strictly requires mutually orthogonal input trajectories or prior intra-basin rank-`r` SVD projection (`svd_topk=r`)**.

## Table 3: Cross-Seed Grassmann Overlap (`C4 vs T4`) by Module Type & Transformer Depth

- **By Module**: `down_proj` = `2.36%`, `gate_proj` = `1.84%`, `k_proj` = `7.84%`, `o_proj` = `3.24%`, `q_proj` = `4.12%`, `up_proj` = `2.09%`, `v_proj` = `7.55%`
- **By Depth**: `Early (0-13)` = `3.84%`, `Mid (14-26)` = `3.78%`, `Deep (27-39)` = `4.86%`

## Table 4: 18 Cultural Categories — Individual Trajectories vs. 4-Way Clean Oracle (`dev`, `n=5,146`)

| Category | `n` | `C4_clean` | `T3_janus` | `T4_asbridge` | `S1_simpo` | **4-Way Oracle** | Headroom (`Oracle - C4`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `immigration` | 244 | 55.54 | 54.67 | 55.02 | 55.25 | **59.06** | `+3.52` |
| `language` | 215 | 55.68 | 55.32 | 55.72 | 56.16 | **61.11** | `+5.43` |
| `sports` | 265 | 55.94 | 56.14 | 56.86 | 55.30 | **61.61** | `+5.67` |
| `cloths` | 130 | 55.96 | 56.61 | 56.44 | 56.11 | **60.66** | `+4.70` |
| `education` | 259 | 56.22 | 56.17 | 56.24 | 56.22 | **60.92** | `+4.70` |
| `plants` | 376 | 56.70 | 56.97 | 57.15 | 56.76 | **61.26** | `+4.56` |
| `religion` | 285 | 57.01 | 57.17 | 57.02 | 56.52 | **61.14** | `+4.13` |
| `animals` | 255 | 57.25 | 56.66 | 56.67 | 55.27 | **61.03** | `+3.79` |
| `names` | 278 | 57.89 | 57.61 | 57.35 | 54.53 | **63.00** | `+5.11` |
| `tradition` | 256 | 57.94 | 57.85 | 58.07 | 57.14 | **61.90** | `+3.96` |
| `travel` | 223 | 58.03 | 57.62 | 57.93 | 56.66 | **61.99** | `+3.96` |
| `business` | 278 | 58.91 | 58.64 | 58.28 | 58.47 | **62.80** | `+3.90` |
| `weather` | 230 | 59.33 | 59.55 | 59.66 | 59.00 | **63.73** | `+4.40` |
| `food_drinks` | 483 | 59.36 | 59.16 | 59.26 | 58.51 | **63.62** | `+4.26` |
| `events` | 193 | 59.54 | 60.00 | 59.64 | 58.36 | **64.07** | `+4.54` |
| `general` | 672 | 59.89 | 59.63 | 59.60 | 58.51 | **63.60** | `+3.72` |
| `literature` | 249 | 60.03 | 60.64 | 60.18 | 57.17 | **64.24** | `+4.21` |
| `geography` | 255 | 60.20 | 59.55 | 59.42 | 58.53 | **64.42** | `+4.22` |
