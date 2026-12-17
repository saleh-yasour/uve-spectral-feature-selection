# ============================================================
# Spectral Feature Selection: Variance + Collinearity + UVE + PLS
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

# ---------- 1) Configuration ----------
INPUT = r"C:\Users\saleh\Desktop\Spectroscopy\mangos.xlsx"
OUTPUT = str(Path(INPUT).parent / "UVE_Results.xlsx")

VAR_TH = 0.0          # Variance threshold
CORR_TH = 0.95        # Collinearity threshold
N_COMP = 2            # PLS components inside UVE
UVE_FOLDS = 5
NOISE = 1.0
MIN_FEAT = 1
OUTER, INNER = 5, 4
PLS_GRID = [1, 2, 3, 4]
SEED = 42

# ---------- 2) Load data ----------
df = pd.read_excel(INPUT)
samples = df.iloc[:, 0]
y = pd.to_numeric(df.iloc[:, -1], errors="coerce")
X = df.iloc[:, 1:-1].apply(pd.to_numeric, errors="coerce")

# Drop rows without response
keep = y.notna()
X, y, samples = X[keep], y[keep], samples[keep]
X = X.dropna(axis=1, how="all")

names = X.columns.to_numpy()
X = X.to_numpy(dtype=float)
y = y.to_numpy(dtype=float)

# ---------- 3) Collinearity filter ----------
def remove_collinear(X, threshold):
    """Drop columns whose correlation with previous kept columns >= threshold."""
    corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)), nan=0.0)
    keep = []
    for j in range(X.shape[1]):
        if not keep or np.max(corr[j, keep]) < threshold:
            keep.append(j)
    return keep

# ---------- 4) UVE feature selection ----------
def uve_select(X, y, n_comp, folds, noise_scale, seed):
    """Compute stability of each feature by adding noise and comparing to noise."""
    n, p = X.shape
    rng = np.random.RandomState(seed)
    noise = rng.normal(0, noise_scale, size=(n, p))
    X_aug = np.column_stack([X, noise])

    cv = KFold(n_splits=min(folds, n), shuffle=True, random_state=seed)
    coefs = []
    for tr, _ in cv.split(X_aug):
        k = max(1, min(n_comp, X_aug[tr].shape[1], len(tr) - 1))
        pls = PLSRegression(n_components=k, scale=True).fit(X_aug[tr], y[tr])
        coefs.append(pls.coef_.ravel())

    coefs = np.array(coefs)
    mean_c = coefs.mean(axis=0)
    std_c = coefs.std(axis=0, ddof=1)
    # Stability formula: |mean(coef)| / std(coef)
    stability = np.divide(np.abs(mean_c), std_c,
                          out=np.zeros_like(mean_c), where=std_c > 1e-12)

    real = stability[:p]
    noise_stab = stability[p:]
    cutoff = noise_stab.max()
    mask = real > cutoff

    if mask.sum() < MIN_FEAT:
        mask[np.argsort(real)[::-1][:MIN_FEAT]] = True

    return mask, real, cutoff

# ---------- 5) Base pipeline ----------
# Steps: imputer -> variance -> PLS
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("variance", VarianceThreshold(VAR_TH)),
    ("pls", PLSRegression(scale=True)),
])

# ---------- 6) Nested CV on PLS ----------
outer_cv = KFold(n_splits=OUTER, shuffle=True, random_state=SEED)
inner_cv = KFold(n_splits=INNER, shuffle=True, random_state=SEED + 1)

search = GridSearchCV(pipe, {"pls__n_components": PLS_GRID},
                      cv=inner_cv, scoring="neg_root_mean_squared_error",
                      n_jobs=-1)

scores = cross_validate(search, X, y, cv=outer_cv,
                        scoring={"R2": "r2",
                                 "RMSE": "neg_root_mean_squared_error",
                                 "MAE": "neg_mean_absolute_error"},
                        return_estimator=True)

# Fit GridSearchCV on full data (needed for best_params_)
search.fit(X, y)

# ---------- 7) Final feature selection on full data ----------
# Step 1: imputer
X_imp = SimpleImputer(strategy="median").fit_transform(X)

# Step 2: variance filter
var_mask = VarianceThreshold(VAR_TH).fit(X_imp).get_support()
names_v = names[var_mask]
X_v = X_imp[:, var_mask]

# Step 3: collinearity filter
corr_idx = remove_collinear(X_v, CORR_TH)
names_c = names_v[corr_idx]
X_c = X_v[:, corr_idx]

# Step 4: UVE
uve_mask, stability, cutoff = uve_select(X_c, y, N_COMP,
                                          UVE_FOLDS, NOISE, SEED)
selected = names_c[uve_mask]

# ---------- 8) Export results ----------
ranking = pd.DataFrame({
    "Feature": names_c,
    "UVE_Stability": stability,
    "Selected": uve_mask,
})
ranking["UVE_Cutoff"] = cutoff
ranking = ranking.sort_values("UVE_Stability", ascending=False).reset_index(drop=True)
ranking.insert(0, "Rank", range(1, len(ranking) + 1))

cv_table = pd.DataFrame({
    "Fold": range(1, OUTER + 1),
    "R2": scores["test_R2"],
    "RMSE": -scores["test_RMSE"],
    "MAE": -scores["test_MAE"],
})
cv_table.loc["Mean"] = cv_table.iloc[:, 1:].mean()
cv_table.loc["Std"] = cv_table.iloc[:, 1:].std()

out_data = pd.DataFrame(X_imp, columns=names)
out_data.insert(0, "Sample", samples.to_numpy())
out_data["Response"] = y
out_data = out_data[["Sample"] + list(selected) + ["Response"]]

with pd.ExcelWriter(OUTPUT, engine="openpyxl") as w:
    ranking.to_excel(w, sheet_name="UVE_Ranking", index=False)
    cv_table.to_excel(w, sheet_name="Nested_CV", index=True)
    out_data.to_excel(w, sheet_name="Selected_Data", index=False)

print("Selected features:", len(selected))
print("Best PLS components:", search.best_params_)
print("Nested CV mean R2:", np.mean(scores["test_R2"]))
print("Output:", OUTPUT)