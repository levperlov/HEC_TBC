# High-Entropy Ceramics for Thermal Barrier Coatings (HEC-TBC)

Verified literature dataset (**HEC-DB**) and a reproducible Python pipeline for multi-criteria numerical screening, temperature interpolation, regression analysis, and uncertainty quantification of high-entropy ceramic materials for thermal barrier coatings (TBCs).

## Project Overview

Conventional **7–8 wt.% YSZ** thermal barrier coatings face a ceiling near 1200 °C due to phase transformation and relatively high thermal conductivity ($k \approx 2.40\text{ W/(m}\cdot\text{K)}$ at 1000 °C). High-entropy ceramics (HECs) achieve ultra-low thermal conductivity ($0.7\text{–}1.2\text{ W/(m}\cdot\text{K)}$) and phase stability up to 1400–1600 °C via severe lattice distortion and mass/radius fluctuations.

This repository contains:
- A structured, traceable experimental dataset (**84 records**, **29 materials**, **23 peer-reviewed DOIs**) compliant with the 13-column **HEC-DB** template.
- A modular Python/NumPy pipeline (`hec_tbc_screening.py`) implementing automated data validation, piecewise linear & Lagrange interpolation, QR least-squares regression, Min-Max Weighted Sum vs. TOPSIS ranking, Pareto frontier extraction, floating-point precision checks, and 5,000-trial Monte Carlo error propagation.

---

## Repository Structure

```text
HEC_TBC_Project/
├── README.md                              # Project documentation & visual results
├── requirements.txt                       # Python dependencies
├── HEC_DB_TBC_Stage1.xlsx                 # Verified HEC-DB dataset (5 sheets: DB, Dashboard, Comparison, Sources, Rules)
├── hec_tbc_screening.py                   # Full validation, numerical analysis & visualization pipeline
├── HEC_TBC_Screening_Results.xlsx         # Computed screening tables (4 sheets)
├── HEC_TBC_Shortlist.csv                  # Exported shortlist of 8 TBC candidates passing target criteria
├── HEC_TBC_Project_Presentation.pptx      # 10-slide presentation with charts & speaker notes
└── figures/
    ├── fig1_ashby_pareto.png              # Ashby-style k vs. CTE map & Pareto frontier
    ├── fig2_interpolation_kT.png          # Piecewise linear k(T) interpolation & QR least-squares trend
    ├── fig3_ranking_comparison.png        # Weighted Sum vs. TOPSIS scores with 95% MC error bars
    └── fig4_sensitivity_stability.png     # Monte Carlo rank stability under ±5% uncertainty
```

---

## Data Validation & Screening Funnel

| Stage | Count | Details |
| :--- | :---: | :--- |
| **Raw Experimental Records (`HEC Database`)** | **84** | 100% experimental, traceable DOIs, consistent units, **0** missing critical fields, **0** duplicates, **0** zero-imputed values |
| **Unique Compositions** | **29** | 28 high-entropy ceramics + 1 conventional `7-8YSZ` benchmark |
| **Complete `(k, CTE)` Pairs (`Full Ranking`)** | **14** | Inner join on materials reporting both thermal conductivity and CTE (no zero imputation) |
| **Filtered TBC Shortlist (`HEC_TBC_Shortlist.csv`)** | **8** | Pass engineering window: $k \le 1.50\text{ W/(m}\cdot\text{K)}$ and $\text{CTE} \in [10.0,\ 12.8]\times 10^{-6}\text{ K}^{-1}$ |

---

## Key Numerical Results

### 1. Ashby Screening Map & Pareto Frontier
Eight high-entropy zirconates, hafnates, and cerates fall inside the target TBC window, cutting thermal conductivity by **45–70%** relative to `7-8YSZ`. Five non-dominated HECs form the Pareto-optimal frontier minimizing both $k$ and $|\text{CTE} - 11.5|$.

![Ashby-Style TBC Screening Map & Pareto-Optimal Frontier](figures/fig1_ashby_pareto.png)

### 2. Temperature Interpolation & QR Least-Squares Regression
- **Piecewise Linear & Lagrange Interpolation ($T_{\text{ref}} = 500\ ^\circ\text{C}$):** Brings 4 multi-temperature materials to a common reference temperature (`HEC-TBC-003`: $1.31$, `HEC-TBC-004`: $1.60$, `HEC-TBC-005`: $1.75$, `HEC-TBC-024`: $3.07\text{ W/(m}\cdot\text{K)}$). Agreement between explicit piecewise linear and Lagrange interpolation reaches machine epsilon ($\le 2.22 \times 10^{-16}$).
- **QR Least Squares ($A = QR \Rightarrow R\beta = Q^T y$):** Fitted across 14 point-temperature measurements of fluorite/pyrochlore HECs: $k(T) = 1.4861 - 3.45 \times 10^{-4}\,T$ ($R^2 = 0.296$, $\text{RMSE} = 0.30\text{ W/(m}\cdot\text{K)}$, $\text{cond}(A) = 1445.4$).

![Interpolation and QR Regression](figures/fig2_interpolation_kT.png)

### 3. Multi-Criteria Ranking: Weighted Sum vs. TOPSIS
Both Min-Max Weighted Sum ($\mathbf{w} = [0.60, 0.40]^T$) and TOPSIS show strong agreement (**Spearman $\rho = 0.9253$**), placing **9 HEC compositions ahead of `7-8YSZ` (#10)**.

| Rank (WS / TOPSIS) | Material ID | Composition | Class | $k$ (W/m·K) | CTE ($10^{-6}\text{ K}^{-1}$) | WS Score | TOPSIS | Pareto | MC Top-3 Prob. |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 / #5** | `HEC-TBC-013` | `(Y0.2Gd0.2Dy0.2Er0.2Yb0.2)2Hf2O7` | HE hafnate | 0.73 | 10.68 | **0.930** | 0.878 | Yes | **68.7%** |
| **#2 / #1** | `HEC-TBC-006` | `(Ce0.2Nd0.2Sm0.2Eu0.2Yb0.2)2Zr2O7` | HE zirconate | 1.07 | 11.69 | **0.925** | **0.926** | Yes | 46.8% |
| **#3 / #2** | `HEC-TBC-014` | `(La0.2Nd0.2Sm0.2Eu0.2Gd0.2)2Ce2O7` | HE cerate | 0.92 | 12.00 | **0.924** | 0.916 | Yes | **60.3%** |
| **#4 / #4** | `HEC-TBC-003` | `(La0.2Nd0.2Sm0.2Gd0.2Yb0.2)2Zr2O7` | HE zirconate | 0.90 | 10.90 | **0.919** | 0.903 | Yes | **60.0%** |
| **#5 / #3** | `HEC-TBC-009` | `(La0.2Nd0.2Sm0.2Eu0.2Gd0.2)2Zr2O7` | HE zirconate | 1.16 | 11.42 | **0.919** | 0.913 | Yes | 27.2% |
| *#10 / #10* | *`REF-TBC-YSZ`* | *`ZrO2 - 7-8 wt.% Y2O3 (7-8YSZ)`* | *Reference TBC* | *2.40* | *11.47* | *0.703* | *0.701* | *Ref* | *—* |

![Weighted Sum vs TOPSIS Comparison](figures/fig3_ranking_comparison.png)

### 4. Precision & Monte Carlo Uncertainty Analysis
- **Floating-Point Precision (`float64` vs. `float32`):** Max absolute score difference is $9.88 \times 10^{-8}$ with zero rank swaps.
- **Input Rounding Test (1 decimal place):** Introduces a $0.0161$ score shift and **flips Top-5 rankings** because the Top-5 score spread is only $0.011$ (`0.919–0.930`), proving that retaining 2–3 significant digits in literature data is critical.
- **Monte Carlo Simulation (5,000 runs, $\pm 5\%$ Gaussian noise):** Identifies `HEC-TBC-013` (68.7%), `HEC-TBC-014` (60.3%), and `HEC-TBC-003` (60.0%) as the most rank-stable trio.

![Monte Carlo Rank Stability](figures/fig4_sensitivity_stability.png)

---

## Quick Start

```bash
pip install -r requirements.txt
python hec_tbc_screening.py
```

Running the script validates `HEC_DB_TBC_Stage1.xlsx`, prints full numerical diagnostics, regenerates all 4 charts, and exports `HEC_TBC_Screening_Results.xlsx` and `HEC_TBC_Shortlist.csv`.
