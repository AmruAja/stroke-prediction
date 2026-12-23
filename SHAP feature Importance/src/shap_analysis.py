import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault(
    "LOKY_MAX_CPU_COUNT",
    str(max(1, (os.cpu_count() or 1) - 1)),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


RANDOM_STATE = 42
N_EXPLAIN_POS = 100
N_EXPLAIN_NEG = 200
KERNEL_NSAMPLES = 1000
MODEL_OVERRIDE = None
N_BACKGROUND = 50

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR_PATH = Path(BASE_DIR)
DATA_FILE = BASE_DIR_PATH / "normalization" / "normalized_data.csv"
SELECTED_FEATURES_FILE = (
    BASE_DIR_PATH / "feature_selection" / "selected_features.csv"
)
EVAL_CANDIDATES = [
    BASE_DIR_PATH / "evaluation" / "evaluation_results.csv",
    BASE_DIR_PATH / "evaluation_baseline_15_features" / "evaluation_results.csv",
]
PARAMS_CANDIDATES = [
    BASE_DIR_PATH / "model_training" / "best_params_per_fold.csv",
    BASE_DIR_PATH / "model_training_baseline_15_features" / "best_params_per_fold.csv",
]
EVAL_FILE = next((path for path in EVAL_CANDIDATES if path.exists()), EVAL_CANDIDATES[0])
PARAMS_FILE = next((path for path in PARAMS_CANDIDATES if path.exists()), PARAMS_CANDIDATES[0])
OUT_DIR = BASE_DIR_PATH / "shap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FACTORY = {
    "Logistic Regression": lambda: LogisticRegression(
        solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
    ),
    "Random Forest": lambda: RandomForestClassifier(
        random_state=RANDOM_STATE, n_jobs=1
    ),
    "XGBoost": lambda: XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=1,
    ),
    "KNN": lambda: KNeighborsClassifier(),
    "SVM": lambda: SVC(random_state=RANDOM_STATE),
    "MLP": lambda: MLPClassifier(max_iter=1000, random_state=RANDOM_STATE),
    "CatBoost": lambda: CatBoostClassifier(
        verbose=False, random_seed=RANDOM_STATE, thread_count=1
    ),
}
TREE_MODELS = {"Random Forest", "XGBoost", "CatBoost"}


for required_file in (DATA_FILE, SELECTED_FEATURES_FILE, EVAL_FILE, PARAMS_FILE):
    if not required_file.exists():
        raise FileNotFoundError(
            f"Required input file not found: {required_file}. "
            "Run preprocessing, normalization, model training, and evaluation first."
        )


evaluation = pd.read_csv(EVAL_FILE)
params = pd.read_csv(PARAMS_FILE)
if evaluation.empty or params.empty:
    raise ValueError("Evaluation results and per-fold parameters must not be empty.")

best_name = MODEL_OVERRIDE or evaluation.iloc[0]["Model"]
OUT_DIR = BASE_DIR_PATH / "shap" / best_name.lower().replace(" ", "_")
OUT_DIR.mkdir(parents=True, exist_ok=True)

if best_name not in MODEL_FACTORY:
    raise ValueError(f"No model factory is configured for {best_name!r}.")

model_params = params.loc[params["Model"] == best_name, "Params"].dropna()
if model_params.empty:
    raise ValueError(f"No per-fold hyperparameters were saved for {best_name!r}.")

best_params = json.loads(Counter(model_params).most_common(1)[0][0])
if "hidden_layer_sizes" in best_params:
    best_params["hidden_layer_sizes"] = tuple(best_params["hidden_layer_sizes"])

print(f"Selected model: {best_name}")
print(f"Most frequent outer-fold parameters: {best_params}")


df = pd.read_csv(DATA_FILE)
if "stroke" not in df.columns:
    raise ValueError("Target column 'stroke' is missing from normalized data.")

selected_features_df = pd.read_csv(SELECTED_FEATURES_FILE)
if "feature" not in selected_features_df.columns:
    raise ValueError("selected_features.csv must contain a 'feature' column.")

selected_features = (
    selected_features_df["feature"].dropna().astype(str).tolist()
)
if not selected_features:
    raise ValueError("The SHAP-selected feature list is empty.")

unknown_features = [feature for feature in selected_features if feature not in df]
if unknown_features:
    raise ValueError(
        "SHAP-selected features are missing from normalized data: "
        f"{unknown_features}"
    )

X = df.loc[:, selected_features]
y = df["stroke"]
X_bal, y_bal = RandomUnderSampler(
    random_state=RANDOM_STATE
).fit_resample(X, y)

model = MODEL_FACTORY[best_name]()
model.set_params(**best_params)
model.fit(X_bal, y_bal)


pos_idx = y[y == 1].sample(
    n=min(N_EXPLAIN_POS, int((y == 1).sum())),
    random_state=RANDOM_STATE,
).index
neg_idx = y[y == 0].sample(
    n=min(N_EXPLAIN_NEG, int((y == 0).sum())),
    random_state=RANDOM_STATE,
).index
X_exp = pd.concat([X.loc[pos_idx], X.loc[neg_idx]])


def score_fn(data):
    data = pd.DataFrame(data, columns=X.columns)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(data)[:, 1]
    return model.decision_function(data)


if best_name in TREE_MODELS:
    shap_values = shap.TreeExplainer(model).shap_values(X_exp)
elif best_name == "Logistic Regression":
    shap_values = shap.LinearExplainer(model, X_bal).shap_values(X_exp)
else:
    background = shap.kmeans(X_bal, min(N_BACKGROUND, len(X_bal)))
    shap_values = shap.KernelExplainer(score_fn, background).shap_values(
        X_exp,
        nsamples=KERNEL_NSAMPLES,
    )

if isinstance(shap_values, list):
    shap_values = shap_values[1]

shap_values = np.asarray(shap_values)
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]
if shap_values.shape != (len(X_exp), X.shape[1]):
    raise ValueError(
        "Unexpected SHAP value shape: "
        f"{shap_values.shape}; expected {(len(X_exp), X.shape[1])}."
    )


for old_file in OUT_DIR.glob("shap_*"):
    if old_file.is_file():
        old_file.unlink()

plt.figure()
shap.summary_plot(shap_values, X_exp, show=False)
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure()
shap.summary_plot(shap_values, X_exp, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_bar.png", dpi=300, bbox_inches="tight")
plt.close()

importance = (
    pd.DataFrame({
        "Feature": X.columns,
        "MeanAbsSHAP": np.abs(shap_values).mean(axis=0),
    })
    .sort_values("MeanAbsSHAP", ascending=False)
    .reset_index(drop=True)
)
importance.to_csv(OUT_DIR / "shap_importance.csv", index=False)
print(importance)

pie_importance = importance.copy()
if len(pie_importance) > 6:
    other_total = pie_importance.iloc[5:]["MeanAbsSHAP"].sum()
    pie_importance = pd.concat(
        [
            pie_importance.iloc[:5],
            pd.DataFrame([{
                "Feature": "Other features",
                "MeanAbsSHAP": other_total,
            }]),
        ],
        ignore_index=True,
    )

plt.figure(figsize=(9, 7))
plt.pie(
    pie_importance["MeanAbsSHAP"],
    labels=pie_importance["Feature"],
    autopct="%1.1f%%",
    startangle=90,
    counterclock=False,
    wedgeprops={"edgecolor": "white", "linewidth": 1},
)
plt.title("Relative Feature Importance (Mean |SHAP value|)")
plt.axis("equal")
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_importance_pie.png", dpi=300, bbox_inches="tight")
plt.close()

for feature in importance["Feature"].head(3):
    plt.figure()
    shap.dependence_plot(feature, shap_values, X_exp, show=False)
    plt.tight_layout()
    plt.savefig(
        OUT_DIR / f"shap_dependence_{feature}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

print(f"SHAP outputs saved to: {OUT_DIR}")
