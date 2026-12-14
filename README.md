<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:991b1b,100:f97316&height=210&section=header&text=PRCP-1015:%20Earthquake%20Damage%20Prediction&fontSize=30&fontColor=ffffff&fontAlignY=38&desc=2015%20Gorkha%20Earthquake%20%7C%20Tuned%20XGBoost%20%7C%20Leak-Free%20CV&descAlignY=60&descSize=16" width="100%" alt="PRCP-1015 Earthquake Damage Prediction Banner" />
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/Scikit--Learn-Pipelines-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" /></a>
  <a href="https://xgboost.readthedocs.io/"><img src="https://img.shields.io/badge/Model-Tuned%20XGBoost-EA580C?style=for-the-badge&logo=xgboost&logoColor=white" alt="XGBoost" /></a>
  <a href="#-held-out-test-set-benchmark-n--52121"><img src="https://img.shields.io/badge/ROC--AUC-0.8526-10B981?style=for-the-badge&logo=None" alt="ROC-AUC" /></a>
  <a href="#-held-out-test-set-benchmark-n--52121"><img src="https://img.shields.io/badge/Grade%203%20PR--AUC-0.8029-EF4444?style=for-the-badge" alt="Grade 3 PR-AUC" /></a>
</p>

<p align="center">
  An end-to-end ordinal machine learning pipeline predicting post-earthquake building damage across <strong>260,601 structures</strong> from the <strong>2015 Gorkha Earthquake</strong>, featuring leak-free preprocessing, 5-fold Stratified CV, hyperparameter tuning, probability calibration, triage threshold tuning, and <strong>Permutation Importance</strong> explainability.
</p>

---

## 📌 Project Overview

Rapidly identifying buildings at high risk of severe collapse helps structural planners prioritize retrofits and emergency inspections. This project models the ordinal target `damage_grade` across **260,601 surveyed buildings** (`38` raw structural, geographic, and secondary-use predictors expanded to `47` modeled features):

| Damage Grade | Severity Level | Buildings | Share |
| :---: | :--- | :---: | :---: |
| 🟢 **Grade 1** | Low damage | `25,124` | `9.64%` |
| 🟠 **Grade 2** | Medium damage | `148,259` | `56.89%` |
| 🔴 **Grade 3** | Severe / almost complete destruction | `87,218` | `33.47%` |
| **Total** | **Stratified 80 / 20 Split** | **`260,601`** | **`52,121` Held-Out Test Buildings** |

---

## 🏗️ End-to-End Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/1.%20Data%20Audit-260%2C601%20Buildings%20%7C%20Fixed%201%2C390%20age%3D995%20Placeholders-0f172a?style=for-the-badge" alt="Data Audit" />
  <br />⬇️<br />
  <img src="https://img.shields.io/badge/2.%20Feature%20Engineering-9%20Seismic%20Ratios%20%26%20Material%20Flags%20(38%20%E2%86%92%2047)-450a0a?style=for-the-badge" alt="Feature Engineering" />
  <br />⬇️<br />
  <img src="https://img.shields.io/badge/3.%20Leak--Free%20Pipelines-ColumnTransformer%20%2B%20Cross--Fitted%20TargetEncoder-7c2d12?style=for-the-badge" alt="Leak-Free Pipelines" />
  <br />⬇️<br />
  <img src="https://img.shields.io/badge/4.%205--Fold%20CV%20%26%20Tuning-Logistic%20Reg%20%7C%20Random%20Forest%20%7C%20HistGB%20%7C%20XGBoost-9a3412?style=for-the-badge" alt="Tuning" />
  <br />⬇️<br />
  <img src="https://img.shields.io/badge/5.%20Production%20Model-Tuned%20XGBoost%20(0.8526%20ROC--AUC%20%7C%200.8029%20G3%20PR--AUC)-ea580c?style=for-the-badge" alt="Production Model" />
  <br />⬇️<br />
  <img src="https://img.shields.io/badge/6.%20Risk%20Triage%20%26%20XAI-Cutoff%200.35--0.40%20%7C%20Calibration%20%7C%20Permutation%20Importance-059669?style=for-the-badge" alt="Risk Triage" />
</p>

---

## 🔬 Key Data & Engineering Highlights

1. **Hidden `age = 995` Placeholder Fix:** Raw data showed `0` explicit `NaN`s, but `1,390` buildings carried `age = 995` (real ages stopped at `200`). Adding an `age_is_995` flag and replacing `995` with `NaN` raised `age` correlation from `+0.029` to **`+0.1484`** and made `age` the **#1 structural feature** by permutation importance.
2. **Leak-Free High-Cardinality Geo Encoding:** `geo_level_2_id` (`1,414` zones) and `geo_level_3_id` (`11,595` micro-zones) were encoded with cross-fitted `TargetEncoder` strictly inside `ColumnTransformer` + `Pipeline`—eliminating target leakage while capturing local seismic intensity (`geo_level_3_id` drives an `11.4%` Micro F1 drop when permuted).
3. **Seismic Feature Engineering (`38 → 47`):** Added slenderness and density ratios (`height_area_ratio`, `area_per_floor`, `height_per_floor`, `volume_proxy`, `families_per_floor`) plus composite material flags (`has_any_rc`, `has_mud_or_adobe`, `total_materials`). `has_mud_or_adobe` achieved the strongest raw correlation (**`+0.3756`**) and ranked in the **Top 5** by permutation importance.
4. **Material Vulnerability Gap:** Unreinforced masonry (`stone_flag` `47.5%`, `mud_mortar_stone` `38.7%`, `adobe_mud` `37.7%`) suffered far higher Grade 3 collapse rates than `cement_mortar_brick` (`5.8%`) and `rc_engineered` (`1.9%`).

---

## 📊 Held-Out Test Set Benchmark (`n = 52,121`)

| Model | Micro F1 | Macro F1 | Weighted F1 | ROC-AUC (OvR) | PR-AUC (G1) | PR-AUC (G3) | Ordinal MAE | QWK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.7502` | `0.6957` | `0.7444` | `0.8517` | `0.6816` | `0.8024` | `0.2527` | `0.6181` |
| **Tuned XGBoost** 🏆 | **`0.7495`** | **`0.6993`** | **`0.7447`** | **`0.8526`** | **`0.6844`** | **`0.8029`** | **`0.2537`** | **`0.6218`** |
| **Tuned HistGradientBoosting** | `0.7493` | `0.7006` | `0.7449` | `0.8526` | `0.6833` | `0.8032` | `0.2541` | `0.6228` |
| **Logistic Regression** | `0.7318` | `0.6254` | `0.7323` | `0.8410` | `0.6251` | `0.7904` | `0.2647` | `0.5982` |

- **Production Selection:** **Tuned XGBoost** won 5-fold Stratified CV (`0.7450 ± 0.0011`), handles `age` missingness natively, calibrates cleanly, and ties `Tuned HistGradientBoosting` statistically (paired t-test `p ≈ 0.53`), making it the most reliable deployment choice.

---

## 🚨 Grade 3 Triage Threshold Tuning

In post-disaster structural screening, **missing a Grade 3 collapse (FN)** is far costlier than **inspecting an extra Grade 2 building (FP)**. Lowering the Grade 3 probability cutoff from `0.50` to `0.35–0.40` catches thousands more severe collapses while lifting Grade 3 F1:

| Operating Cutoff | Grade 3 Precision | Grade 3 Recall | Grade 3 F1 | Caught Collapses (TP) | Missed Collapses (FN) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` *(Default)* | `0.7730` | `0.6293` | `0.6938` | `10,977` | `6,467` |
| **`0.40` *(Balanced Triage)*** | **`0.7201`** | **`0.7074`** | **`0.7137`** | **`12,340`** | **`5,104`** |
| **`0.35` *(High-Recall Triage)*** | **`0.6870`** | **`0.7498`** | **`0.7170`** | **`13,080`** | **`4,364`** |

---

## 🛠️ Structural & Planning Takeaways

- **Prioritize High-Risk Micro-Zones:** Pair `geo_level_2/3` risk rankings with local fault, slope, and soil surveys to target field inspections where severe damage clusters.
- **Retrofit Unreinforced Masonry First:** Focus seismic bands, corner ties, and shear bracing programs on `stone_flag`, `mud_mortar_stone`, and `adobe_mud` structures.
- **Enforce Seismic Construction Codes:** Reinforce foundation, roof tie-down, and engineered concrete standards on new builds.
- **Deploy Tiered Risk Audits:** Use calibrated Grade 3 probabilities at the `0.35–0.40` cutoff to prioritize older and slender multi-story buildings for engineering review.

---

## 📦 Repository Contents & Quick Start

```text
EquakeDamagePred/
├── PRCP-1015-EquakeDamagePred.ipynb                    # End-to-end EDA, pipelines, tuning & XAI notebook
├── PRCP-1015-Earthquake-Damage-Complete-Report.pdf     # Full project report & 15-question interview guide
└── README.md                                           # Project overview
```

```bash
# 1. Clone the repository
git clone [https://github.com/singamalaomsai/EquakeDamagePred.git](https://github.com/singamalaomsai/EquakeDamagePred.git)
cd EquakeDamagePred

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn scipy xgboost jupyter

# 3. Place train_values.csv & train_labels.csv in Data/ and run Jupyter
jupyter notebook PRCP-1015-EquakeDamagePred.ipynb
```

---

<p align="center">
  Built by <strong>Singamala Om Sai</strong> • <a href="https://github.com/singamalaomsai">GitHub Profile</a>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:991b1b,100:f97316&height=110&section=footer" width="100%" alt="Footer Wave" />
</p>
