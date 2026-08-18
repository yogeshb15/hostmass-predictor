# HostMass-Predictor

**A complete, general-purpose data science pipeline — EDA, feature engineering, model comparison, hyperparameter tuning, and explainability — applied to a real question: can a supernova's own light-curve observables predict the stellar mass of the galaxy it exploded in?**

This is a standard applied ML regression project (not a physics-theory piece) that happens to run on real astronomical data, deliberately built to showcase the general data-science lifecycle rather than domain-specific mathematics.

## Data & question

Real Pantheon+SH0ES compilation (1,580 SNe Ia after standard cosmology cuts). Predict host-galaxy stellar mass (`HOST_LOGMASS`) from four SN-side observables only — light-curve stretch (`x1`), color (`c`), redshift (`zHD`), and corrected brightness (`m_b_corr`) — deliberately excluding any host-galaxy-derived feature, so the pipeline has to find whatever signal exists purely from the supernova's own light curve.

**Astrophysical motivation:** SN cosmologists have long known about a "mass step" — SNe in more massive host galaxies differ subtly from those in low-mass hosts after standardization, likely reflecting progenitor age and metallicity. This project asks how much of that connection a general ML pipeline can recover from data alone, without assuming the astrophysics in advance.

## Method

1. EDA: correlation of each candidate feature with host mass.
2. Compare 4 models via 5-fold cross-validation: Linear Regression, Ridge, Random Forest, Gradient Boosting.
3. Hyperparameter-tune the best model with `GridSearchCV`.
4. Evaluate on a held-out test set (R², RMSE, MAE).
5. Explainability: permutation importance + partial dependence for the top feature.
6. Save the trained model (`joblib`) with a working `predict_host_mass()` wrapper.

## Results

| Metric | Value |
|---|---|
| Best model | **Ridge Regression** (α = 10.0) — beat both tree ensembles |
| Test R² | **0.093** |
| Test RMSE / MAE | 1.095 / 0.837 dex |
| Top feature (permutation importance) | **x1** (light-curve stretch), then `m_b_corr`, `zHD`, `c` |

![Model comparison](results/model_comparison.png)
![Feature importance](results/feature_importance.png)
![Partial dependence](results/partial_dependence.png)

## The honest headline: the simple model won, and that's the interesting result

R² = 0.093 is modest — this is genuinely weak, noisy signal, not a strong predictive relationship, and this README isn't going to pretend otherwise. What's actually worth noting: **Random Forest's cross-validated R² was consistent with zero (0.000 ± 0.063)**, and Gradient Boosting also underperformed the simple linear models. At this signal-to-noise ratio, the flexible tree ensembles overfit rather than generalize, while a regularized linear model — with far fewer degrees of freedom — won cleanly. That's a real, common data-science lesson: more model complexity is not automatically better, especially with a weak true signal, and cross-validation is what catches it before it reaches production.

The recovered relationship also matches known astrophysics: higher stretch (`x1`) predicts *lower* host mass (partial dependence plot above), consistent with the literature finding that higher-stretch, "younger" SNe Ia preferentially occur in lower-mass, actively star-forming galaxies. (One numerical note: permutation importance can exceed the base R² here, because R² itself can go negative on individual folds — shuffling `x1` pushes performance below a trivial mean-prediction baseline, which is mathematically valid, not a bug.)

## Run it

```bash
pip install -r requirements.txt
python hostmass_predictor.py
```

## Stack

Python · Pandas · scikit-learn (model comparison, GridSearchCV, permutation importance, partial dependence) · joblib · Matplotlib

## License

All rights reserved — see [LICENSE](LICENSE). This repository is shared publicly to demonstrate the work; it is not open source, and no use (including research or academic use) is permitted without written permission.

---
*by Yogesh Bhardwaj — PhD (Applied Mathematics), Delhi Technological University.*
