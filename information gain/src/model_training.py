import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault(
    "LOKY_MAX_CPU_COUNT",
    str(max(1, (os.cpu_count() or 1) - 1)),
)

import gc
import json
import time
import warnings

import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV
)

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier

from sklearn.neighbors import KNeighborsClassifier

from sklearn.svm import SVC

from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier

from catboost import CatBoostClassifier

from imblearn.under_sampling import RandomUnderSampler

from imblearn.pipeline import Pipeline


warnings.filterwarnings("ignore")



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


INPUT_FILE = os.path.join(
    BASE_DIR,
    "feature_selection",
    "selected_data.csv"
)

SELECTED_FEATURES_FILE = os.path.join(
    BASE_DIR,
    "feature_selection",
    "selected_features.csv"
)


OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "model_training"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "training_predictions.csv"
)

BEST_PARAMS_FILE = os.path.join(
    OUTPUT_DIR,
    "best_params_per_fold.csv"
)


RANDOM_STATE = 42


N_JOBS = 10


PRE_DISPATCH = "6"


OUTER_SPLITS = 6
INNER_SPLITS = 6



print("=" * 80)
print("MODEL TRAINING - NESTED CROSS VALIDATION")
print("STROKE PREDICTION")
print("=" * 80)

print("\nKonfigurasi:")
print(f"  CPU worker GridSearchCV : {N_JOBS}")
print(f"  Outer CV                : {OUTER_SPLITS}-Fold")
print(f"  Inner CV                : {INNER_SPLITS}-Fold")
print(f"  Random State            : {RANDOM_STATE}")

print("\nCatatan:")
print("  RTX 4050 tidak digunakan secara langsung.")
print("  Pipeline sklearn utama berjalan di CPU.")
print("  GridSearchCV berjalan serial untuk menghindari MemoryError saat mengirim pekerjaan ke worker.")



print("\n" + "=" * 80)
print("[1] MEMBACA DATA HASIL SELEKSI FITUR INFORMATION GAIN")
print("=" * 80)

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        "\nFile hasil seleksi fitur tidak ditemukan:\n"
        f"{INPUT_FILE}\n\n"
        "Jalankan preprocessing.py, normalization.py, dan selection.py terlebih dahulu."
    )


df = pd.read_csv(INPUT_FILE)


print(f"\nJumlah data  : {df.shape[0]}")
print(f"Jumlah kolom : {df.shape[1]}")



print("\n" + "=" * 80)
print("[2] MEMISAHKAN FITUR DAN TARGET")
print("=" * 80)


if "stroke" not in df.columns:

    raise ValueError(
        "Kolom target 'stroke' tidak ditemukan "
        "pada selected_data.csv."
    )


X = df.drop(
    columns=["stroke"]
)

y = df["stroke"]

if not os.path.exists(SELECTED_FEATURES_FILE):

    raise FileNotFoundError(
        "Daftar fitur hasil seleksi information gain tidak ditemukan:\n"
        f"{SELECTED_FEATURES_FILE}\n\n"
        "Jalankan src/selection.py sebelum model_training.py."
    )

selected_features_df = pd.read_csv(SELECTED_FEATURES_FILE)

if "feature" not in selected_features_df.columns:

    raise ValueError(
        "selected_features.csv harus memiliki kolom 'feature'."
    )

selected_features = selected_features_df["feature"].dropna().astype(str).tolist()
unknown_features = [
    feature for feature in selected_features
    if feature not in X.columns
]

if not selected_features:

    raise ValueError(
        "Daftar fitur hasil seleksi information gain kosong."
    )

if unknown_features:

    raise ValueError(
        "Fitur hasil seleksi tidak ditemukan pada data normalisasi: "
        f"{unknown_features}"
    )

if len(selected_features) != len(set(selected_features)):

    raise ValueError(
        "Daftar fitur hasil seleksi mengandung nama fitur duplikat."
    )

X = X.loc[:, selected_features]


print(
    f"\nJumlah fitur yang digunakan : {X.shape[1]}"
)

print(
    "Fitur yang sama digunakan pada setiap outer fold "
    "sesuai hasil seleksi information gain."
)

print(
    f"Jumlah data                 : {len(y)}"
)


print("\nFitur yang digunakan:")

for feature in X.columns:

    print(
        f"  - {feature}"
    )


print("\nDistribusi target:")

print(
    y.value_counts()
)


print("\nPersentase target:")

print(
    y.value_counts(
        normalize=True
    )
    .mul(100)
    .round(2)
)



models = {


    "Logistic Regression": LogisticRegression(
        solver="liblinear",
        max_iter=1000,
        random_state=RANDOM_STATE
    ),



    "Random Forest": RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1
    ),



    "XGBoost": XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=1
    ),



    "KNN": KNeighborsClassifier(),



    "SVM": SVC(
        random_state=RANDOM_STATE
    ),



    "MLP": MLPClassifier(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),



    "CatBoost": CatBoostClassifier(
        verbose=False,
        random_seed=RANDOM_STATE,
        thread_count=1
    )
}



param_grids = {


    "Logistic Regression": {

        "model__C": [
            0.01,
            0.1,
            1,
            10,
            100
        ],

        "model__penalty": [
            "l1",
            "l2"
        ]
    },



    "Random Forest": {

        "model__criterion": [
            "gini",
            "entropy"
        ],

        "model__min_samples_leaf": [
            1,
            2,
            3,
            4,
            5
        ],

        "model__min_samples_split": [
            2,
            3,
            4,
            5,
            6,
            7
        ],

        "model__n_estimators": [
            10,
            15,
            20,
            25,
            27,
            30
        ]
    },



    "XGBoost": {

        "model__max_depth": [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10
        ],

        "model__min_child_weight": [
            1,
            2,
            3,
            4,
            5,
            6,
            8,
            10
        ],

        "model__gamma": [
            0,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1
        ]
    },



    "KNN": {

        "model__algorithm": [
            "auto",
            "ball_tree",
            "kd_tree",
            "brute"
        ],

        "model__leaf_size": [
            1,
            2,
            3,
            5
        ],

        "model__n_neighbors": [
            3,
            4,
            5,
            7,
            9,
            12,
            14,
            15,
            16,
            17
        ],

        "model__weights": [
            "uniform",
            "distance"
        ]
    },



    "SVM": {

        "model__kernel": [
            "rbf",
            "linear",
            "sigmoid"
        ],

        "model__C": [
            0.001,
            0.1,
            0.1,
            10,
            25,
            50,
            100,
            1000
        ],

        "model__gamma": [
            0.01,
            0.001,
            0.0001,
            1e-5
        ]
    },



    "MLP": {

        "model__activation": [
            "tanh",
            "relu"
        ],

        "model__alpha": [
            0.0001,
            0.05
        ],

        "model__hidden_layer_sizes": [
            (2, 5, 10),
            (5, 10, 20),
            (10, 20, 50)
        ],

        "model__learning_rate": [
            "constant",
            "adaptive"
        ],

        "model__solver": [
            "sgd",
            "adam"
        ]
    },



    "CatBoost": {

        "model__depth": [
            4,
            6,
            8
        ],

        "model__learning_rate": [
            0.01,
            0.1
        ],

        "model__iterations": [
            100,
            200
        ]
    }
}



grid_combination_counts = {

    "Logistic Regression": 10,

    "Random Forest": 360,

    "XGBoost": 640,

    "KNN": 320,

    "SVM": 96,

    "MLP": 48,

    "CatBoost": 12
}


print("\n" + "=" * 80)
print("JUMLAH KOMBINASI HYPERPARAMETER")
print("=" * 80)

total_combinations = 0

for model_name, count in grid_combination_counts.items():

    print(
        f"{model_name:<25} : {count:>5} kombinasi"
    )

    total_combinations += count


print("-" * 80)

print(
    f"{'TOTAL':<25} : "
    f"{total_combinations:>5} kombinasi"
)


paper_combinations = (
    grid_combination_counts["Logistic Regression"]
    + grid_combination_counts["Random Forest"]
    + grid_combination_counts["XGBoost"]
    + grid_combination_counts["KNN"]
    + grid_combination_counts["SVM"]
    + grid_combination_counts["MLP"]
)

catboost_combinations = (
    grid_combination_counts["CatBoost"]
)


paper_fits = (
    paper_combinations
    * OUTER_SPLITS
    * INNER_SPLITS
)

catboost_fits = (
    catboost_combinations
    * OUTER_SPLITS
    * INNER_SPLITS
)

total_inner_fits = (
    paper_fits
    + catboost_fits
)


print("\nEstimasi inner-CV model fitting:")

print(
    f"6 model paper : "
    f"{paper_fits:,} fits"
)

print(
    f"CatBoost      : "
    f"{catboost_fits:,} fits"
)

print(
    f"TOTAL         : "
    f"{total_inner_fits:,} fits"
)

print(
    "\nCatatan: jumlah tersebut belum termasuk "
    "refit best model pada setiap outer fold."
)



print("\n" + "=" * 80)
print("[3] MENYIAPKAN OUTER STRATIFIED 10-FOLD")
print("=" * 80)


outer_cv = StratifiedKFold(
    n_splits=OUTER_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)



print("\n" + "=" * 80)
print("[4] MENYIAPKAN INNER STRATIFIED 10-FOLD")
print("=" * 80)


inner_cv = StratifiedKFold(
    n_splits=INNER_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)



os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)



if os.path.exists(OUTPUT_FILE):

    print(
        "\nMenghapus training_predictions.csv lama..."
    )

    os.remove(
        OUTPUT_FILE
    )

if os.path.exists(BEST_PARAMS_FILE):
    os.remove(BEST_PARAMS_FILE)



first_write = True

total_rows_saved = 0



global_start = time.perf_counter()



for model_number, (model_name, model) in enumerate(
    models.items(),
    start=1
):

    model_start = time.perf_counter()

    print("\n\n")

    print("=" * 80)

    print(
        f"MODEL {model_number}/7 : "
        f"{model_name}"
    )

    print("=" * 80)

    print(
        f"Jumlah kombinasi hyperparameter : "
        f"{grid_combination_counts[model_name]}"
    )

    print(
        f"Estimasi inner fits model       : "
        f"{grid_combination_counts[model_name] * OUTER_SPLITS * INNER_SPLITS:,}"
    )



    pipeline = Pipeline([

        (
            "sampler",

            RandomUnderSampler(
                random_state=RANDOM_STATE
            )
        ),

        (
            "model",

            model
        )
    ])



    param_grid = param_grids[
        model_name
    ]



    for fold, (train_idx, val_idx) in enumerate(
        outer_cv.split(X, y),
        start=1
    ):

        fold_start = time.perf_counter()


        print("\n")
        print("-" * 80)

        print(
            f"{model_name} "
            f"| OUTER FOLD "
            f"{fold}/{OUTER_SPLITS}"
        )

        print("-" * 80)



        X_train = X.iloc[
            train_idx
        ]

        y_train = y.iloc[
            train_idx
        ]



        X_val = X.iloc[
            val_idx
        ]

        y_val = y.iloc[
            val_idx
        ]


        print(
            f"Outer Training   : "
            f"{len(X_train):,} data"
        )

        print(
            f"Outer Validation : "
            f"{len(X_val):,} data"
        )



        grid_search = GridSearchCV(

            estimator=pipeline,

            param_grid=param_grid,

            cv=inner_cv,

            scoring="roc_auc",

            n_jobs=N_JOBS,

            pre_dispatch=PRE_DISPATCH,

            refit=True,

            return_train_score=False,

            error_score="raise"
        )


        print(
            "\n[TRAINING]"
        )

        print(
            "Menjalankan GridSearchCV..."
        )



        grid_search.fit(
            X_train,
            y_train
        )



        print(
            "\n[HASIL INNER CV]"
        )

        print(
            "Best Parameter:"
        )

        print(
            grid_search.best_params_
        )

        print(
            f"Best Inner AUC : "
            f"{grid_search.best_score_:.6f}"
        )

        pd.DataFrame([{
            "Model": model_name,
            "Fold": fold,
            "Params": json.dumps(
                {
                    key.replace("model__", ""): value
                    for key, value in grid_search.best_params_.items()
                },
                default=str,
                sort_keys=True,
            ),
            "InnerAUC": grid_search.best_score_,
        }]).to_csv(
            BEST_PARAMS_FILE,
            mode="a",
            header=not os.path.exists(BEST_PARAMS_FILE),
            index=False,
        )



        best_model = (
            grid_search.best_estimator_
        )



        print(
            "\n[OUTER VALIDATION]"
        )

        y_pred = best_model.predict(
            X_val
        )



        if hasattr(
            best_model,
            "predict_proba"
        ):

            y_prob = (
                best_model
                .predict_proba(
                    X_val
                )[:, 1]
            )

        elif hasattr(
            best_model,
            "decision_function"
        ):

            y_prob = (
                best_model
                .decision_function(
                    X_val
                )
            )

        else:

            y_prob = y_pred



        fold_result = pd.DataFrame({

            "Model":
                model_name,

            "Fold":
                fold,

            "Actual":
                y_val.to_numpy(),

            "Predicted":
                y_pred,

            "Probability":
                y_prob
        })



        fold_result.to_csv(

            OUTPUT_FILE,

            mode="w" if first_write else "a",

            header=first_write,

            index=False
        )


        first_write = False


        total_rows_saved += (
            len(fold_result)
        )



        fold_elapsed = (
            time.perf_counter()
            - fold_start
        )


        print(
            f"\nOuter Fold {fold} selesai."
        )

        print(
            f"Waktu fold : "
            f"{fold_elapsed / 60:.2f} menit"
        )

        print(
            f"Prediction disimpan : "
            f"{OUTPUT_FILE}"
        )



        del grid_search
        del best_model
        del X_train
        del y_train
        del X_val
        del y_val
        del y_pred
        del y_prob
        del fold_result

        gc.collect()



    model_elapsed = (
        time.perf_counter()
        - model_start
    )


    print("\n")
    print("=" * 80)

    print(
        f"MODEL SELESAI : "
        f"{model_name}"
    )

    print(
        f"Waktu model   : "
        f"{model_elapsed / 60:.2f} menit"
    )

    print("=" * 80)


    gc.collect()



global_elapsed = (
    time.perf_counter()
    - global_start
)



print("\n\n")
print("=" * 80)
print("[5] MEMERIKSA HASIL TRAINING")
print("=" * 80)


if not os.path.exists(
    OUTPUT_FILE
):

    raise FileNotFoundError(
        "training_predictions.csv tidak berhasil dibuat."
    )


results = pd.read_csv(
    OUTPUT_FILE
)


print(
    f"\nFile berhasil dibuat:"
)

print(
    OUTPUT_FILE
)


print(
    "\nUkuran hasil:"
)

print(
    f"{results.shape[0]:,} baris x "
    f"{results.shape[1]} kolom"
)


print(
    "\nJumlah prediksi setiap model:"
)

print(
    results[
        "Model"
    ].value_counts()
)


print(
    "\nJumlah outer fold setiap model:"
)

print(
    results
    .groupby("Model")["Fold"]
    .nunique()
)



print(
    "\nPengecekan jumlah data:"
)

expected_rows = (
    len(y)
    * len(models)
)


print(
    f"Expected : "
    f"{expected_rows:,}"
)

print(
    f"Actual   : "
    f"{len(results):,}"
)


if len(results) == expected_rows:

    print(
        "STATUS   : OK - semua prediction tersedia."
    )

else:

    print(
        "STATUS   : PERINGATAN - jumlah prediction tidak sesuai."
    )



print("\n")
print("=" * 80)

print(
    "NESTED CROSS-VALIDATION SELESAI"
)

print("=" * 80)


print(
    f"\nTotal waktu training : "
    f"{global_elapsed / 3600:.2f} jam"
)


print(
    f"Total prediction     : "
    f"{total_rows_saved:,}"
)



print("\n")
print("=" * 80)

print("ALUR PENELITIAN")
print("=" * 80)

print(
    """
Preprocessing
      ↓
Normalization
    ↓
Seluruh Fitur Hasil Normalisasi
    ↓
Outer Stratified 10-Fold
      ↓
Inner Stratified 10-Fold
      ↓
Random UnderSampling
      ↓
GridSearchCV
      ↓
Hyperparameter Tuning
      ↓
Best Model
      ↓
Outer Validation
      ↓
Prediction + Probability
      ↓
training_predictions.csv
"""
)



print("=" * 80)

print(
    "PROGRAM SELESAI"
)

print("=" * 80)
