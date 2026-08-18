"""
HostMass-Predictor
=====================
A complete, general-purpose data science / ML pipeline -- EDA, feature
engineering, model comparison, hyperparameter tuning, explainability, and a
deployable prediction function -- applied to a real question: can a
supernova's own light-curve observables predict the stellar mass of the
galaxy it exploded in?

This isn't a niche cosmology-theory question. It's a standard applied ML
regression problem (four candidate models, cross-validation, permutation
importance, partial dependence) that happens to run on real astronomical
data (Pantheon+SH0ES, 1,701 Type Ia supernovae) -- the same public
compilation used elsewhere in this portfolio, here asked a completely
different, general-audience-friendly question.

Astrophysical motivation, briefly: SN cosmologists have long known about a
"mass step" -- supernovae in more massive host galaxies are subtly different
after standardization than those in low-mass hosts, most likely because
host mass correlates with progenitor age and metallicity. That correlation
is exactly what this pipeline tries to recover purely from data, without
assuming the astrophysics in advance.

Output
------
- results/model_comparison.png     : cross-validated R^2 across 4 models
- results/feature_importance.png   : permutation importance for the best model
- results/partial_dependence.png   : partial dependence of the top feature
- results/hostmass_model.joblib    : the final trained model, ready to load and reuse
- Printed: EDA correlations, model comparison table, tuned hyperparameters, test-set metrics
"""

import numpy as np
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
RANDOM_STATE = 42

# ==============================================================================
# 1. Load & clean real Pantheon+SH0ES data
# ==============================================================================
df = pd.read_csv("data/Pantheon+SH0ES.dat", sep=r"\s+")
mask = (df["IS_CALIBRATOR"] == 0) & (df["zHD"] > 0.01) & (df["HOST_LOGMASS"] > -5)
df = df.loc[mask].reset_index(drop=True)
print(f"Clean Hubble-flow sample: {len(df)} SNe Ia")

FEATURES = ["x1", "c", "zHD", "m_b_corr"]
TARGET = "HOST_LOGMASS"

print("\nEDA -- correlation of each candidate feature with host log-stellar-mass:")
for f in FEATURES:
    corr = df[f].corr(df[TARGET])
    print(f"  {f:10s}: r = {corr:+.3f}")

X = df[FEATURES].values
y = df[TARGET].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
print(f"\nTrain/test split: {len(X_train)} / {len(X_test)}")

# ==============================================================================
# 2. Model comparison via 5-fold cross-validation on the training set
# ==============================================================================
models = {
    "Linear Regression": Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
    "Ridge Regression":  Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    "Random Forest":     RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
}

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = {}
print("\n5-fold cross-validated R^2 on the training set:")
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
    cv_results[name] = scores
    print(f"  {name:20s}: R^2 = {scores.mean():.3f} +/- {scores.std():.3f}")

best_name = max(cv_results, key=lambda k: cv_results[k].mean())
print(f"\nBest model by cross-validated R^2: {best_name}")

# ==============================================================================
# 3. Hyperparameter tuning for the best model
# ==============================================================================
print(f"\nTuning {best_name} via GridSearchCV...")
if best_name == "Gradient Boosting":
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.1, 0.2],
    }
    base_model = GradientBoostingRegressor(random_state=RANDOM_STATE)
elif best_name == "Random Forest":
    param_grid = {
        "n_estimators": [100, 200, 400],
        "max_depth": [None, 6, 10],
        "min_samples_leaf": [1, 3, 5],
    }
    base_model = RandomForestRegressor(random_state=RANDOM_STATE)
else:
    param_grid = {"model__alpha": [0.1, 1.0, 10.0, 50.0]}
    base_model = Pipeline([("scale", StandardScaler()), ("model", Ridge())])

grid = GridSearchCV(base_model, param_grid, cv=cv, scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)
best_model = grid.best_estimator_
print(f"  best params: {grid.best_params_}")
print(f"  best CV R^2: {grid.best_score_:.3f}")

# ==============================================================================
# 4. Final evaluation on the held-out test set
# ==============================================================================
y_pred = best_model.predict(X_test)
test_r2 = r2_score(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
print(f"\nHeld-out test set performance ({best_name}, tuned):")
print(f"  R^2   = {test_r2:.3f}")
print(f"  RMSE  = {test_rmse:.3f} dex")
print(f"  MAE   = {test_mae:.3f} dex")

# ==============================================================================
# 5. Explainability: permutation importance + partial dependence
# ==============================================================================
perm = permutation_importance(best_model, X_test, y_test, n_repeats=30,
                               random_state=RANDOM_STATE, scoring="r2")
importance_order = np.argsort(perm.importances_mean)[::-1]
print("\nPermutation importance (drop in R^2 when a feature is shuffled):")
for i in importance_order:
    print(f"  {FEATURES[i]:10s}: {perm.importances_mean[i]:.4f} +/- {perm.importances_std[i]:.4f}")

top_feature_idx = importance_order[0]
top_feature_name = FEATURES[top_feature_idx]

# ==============================================================================
# 6. Save the trained model
# ==============================================================================
joblib.dump({"model": best_model, "features": FEATURES}, "results/hostmass_model.joblib")
print("\nSaved results/hostmass_model.joblib")


def predict_host_mass(x1, c, zHD, m_b_corr):
    """Example deployment wrapper around the trained model."""
    X_new = np.array([[x1, c, zHD, m_b_corr]])
    return best_model.predict(X_new)[0]


example_pred = predict_host_mass(x1=0.5, c=0.0, zHD=0.1, m_b_corr=18.5)
print(f"\nExample prediction: x1=0.5, c=0.0, z=0.1, m_b_corr=18.5  "
      f"-> predicted host log(stellar mass) = {example_pred:.2f}")

# ==============================================================================
# 7. Plots
# ==============================================================================
fig, ax = plt.subplots(figsize=(7, 5))
names = list(cv_results.keys())
means = [cv_results[n].mean() for n in names]
stds = [cv_results[n].std() for n in names]
colors = ["#4C72B0" if n != best_name else "#C44E52" for n in names]
ax.bar(names, means, yerr=stds, capsize=5, color=colors)
ax.set_ylabel("5-fold cross-validated $R^2$")
ax.set_title("Model comparison (red = selected model)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=150)
print("\nSaved results/model_comparison.png")

fig2, ax = plt.subplots(figsize=(6.5, 4.5))
order = importance_order
ax.barh([FEATURES[i] for i in order[::-1]], perm.importances_mean[order[::-1]],
        xerr=perm.importances_std[order[::-1]], color="#55A868")
ax.set_xlabel("permutation importance (drop in test $R^2$)")
ax.set_title(f"Feature importance ({best_name}, tuned)")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150)
print("Saved results/feature_importance.png")

fig3, ax = plt.subplots(figsize=(6.5, 4.5))
PartialDependenceDisplay.from_estimator(best_model, X_train, [top_feature_idx],
                                         feature_names=FEATURES, ax=ax)
ax.set_title(f"Partial dependence: {top_feature_name} -> predicted host log-mass")
plt.tight_layout()
plt.savefig("results/partial_dependence.png", dpi=150)
print("Saved results/partial_dependence.png")

with open("results/summary.txt", "w") as f:
    f.write("HostMass-Predictor results\n")
    f.write("============================\n")
    f.write(f"Sample: {len(df)} SNe Ia (real Pantheon+SH0ES)\n")
    f.write(f"Best model: {best_name}, tuned params: {grid.best_params_}\n")
    f.write(f"Test R^2: {test_r2:.3f}, RMSE: {test_rmse:.3f} dex, MAE: {test_mae:.3f} dex\n")
    f.write(f"Top feature by permutation importance: {top_feature_name}\n")

print("\nDone.")
