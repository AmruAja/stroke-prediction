import matplotlib
 
matplotlib.use("Agg")
 
 
 
from io import BytesIO
from pathlib import Path
 
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_curve,
)
from cv_config import K_FOLDS, N_REPEATS, RANDOM_STATE
from oof_validation import (
    build_expected_oof_models,
    validate_oof_predictions,
)
 
 
PROJECT_DIR = Path(__file__).resolve().parent.parent
NORMALIZATION = False
EXPERIMENT_VARIANT = "no_normalization"
 
PREDICTION_FILE = (
    PROJECT_DIR / "model_training" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}" / "training_predictions.csv"
)
EVALUATION_FILE = (
    PROJECT_DIR / "evaluation" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}" / "evaluation_results.csv"
)
DECISION_CURVE_FILE = (
    PROJECT_DIR / "evaluation" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}" / "decision_curve_data.csv"
)
PREPROCESSING_METADATA_FILE = (
    PROJECT_DIR / "preprocessing" / EXPERIMENT_VARIANT / "preprocessing_metadata.json"
)
PREPROCESSED_FILE = (
    PROJECT_DIR / "preprocessing" / EXPERIMENT_VARIANT / "preprocessed_data.csv"
)
OUTPUT_DIR = PROJECT_DIR / "visualization" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}"

 
DPI = 300
 
SHOW_TITLES = True
 
RANKING_STYLE = "lollipop"
 
COLOR_BEST = "#D55E00"       # best model
COLOR_OTHER = "#4C72B0"      # other models / confirmed features
COLOR_TREND = "#555555"
 
ROC_COLORS = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#444444",
]
 
MODEL_ABBREVIATIONS = {
    "Logistic Regression": "LR",
    "Random Forest": "RF",
    "XGBoost": "XGBoost",
    "KNN": "KNN",
    "SVM": "SVM",
    "MLP": "MLP",
    "CatBoost": "CatBoost",
}
 
SCORE_COLUMN_CANDIDATES = [
    "Probability", "probability",
    "Predicted_Probability", "predicted_probability",
    "Score", "score",
    "Decision_Score", "decision_score",
]
 
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})
 
 
 
def save_figure(figure, filename):
    """
    Save a figure as PNG in a way that is safe on Windows / OneDrive:
    render to a memory buffer first, then write the file.
    """
 
    output_file = OUTPUT_DIR / filename
    output_file.parent.mkdir(parents=True, exist_ok=True)
 
    buffer = BytesIO()
    figure.savefig(
        buffer,
        format="png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    image_data = buffer.getvalue()
    buffer.close()
 
    if output_file.exists():
        try:
            output_file.unlink()
        except PermissionError as error:
            raise PermissionError(
                f"The following file is in use by another program:\n"
                f"{output_file}\n\n"
                f"Please close the PNG file and run the script again."
            ) from error
 
    try:
        with open(output_file, "wb") as file:
            file.write(image_data)
    except OSError as error:
        raise OSError(
            f"Failed to save the figure:\n{output_file}\n\n"
            f"Make sure the visualization folder is writable."
        ) from error
 
    plt.close(figure)
    print(f"   Saved: {output_file}")
 
 
def set_title(axis, text):
    """Set the axis title only if SHOW_TITLES is enabled."""
    if SHOW_TITLES:
        axis.set_title(text, pad=12)
 
 
def to_percent(values):
    """
    Convert a metric column to percent.
    Values in the 0-1 range are multiplied by 100;
    values that are already in percent are left unchanged.
    """
    values = pd.to_numeric(values, errors="coerce")
    if values.max() <= 1.0:
        return values * 100
    return values
 
 
def first_existing_column(dataframe, candidates):
    """Return the first column name from `candidates` found in `dataframe`."""
    for column in candidates:
        if column in dataframe.columns:
            return column
    return None


def place_point_labels(axis, xs, ys, names, fontsize=11):
    """
    Label scatter points while avoiding overlaps between labels
    and between labels and markers.
    """
 
    figure = axis.figure
    figure.canvas.draw()
 
    scale = figure.dpi / 72.0
    char_width = 0.62 * fontsize * scale
    label_height = 1.3 * fontsize * scale
    marker_half = 7 * scale
 
    candidates = [
        ((0, 10), "center", "bottom"),
        ((0, -10), "center", "top"),
        ((10, 0), "left", "center"),
        ((-10, 0), "right", "center"),
    ]
 
    def overlaps(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
 
    pixels = axis.transData.transform(np.column_stack([xs, ys]))
 
    placed = [
        (px - marker_half, py - marker_half, px + marker_half, py + marker_half)
        for px, py in pixels
    ]
 
    for (px, py), x, y, name in zip(pixels, xs, ys, names):
 
        width = char_width * len(name)
        options = []
 
        for (dx, dy), ha, va in candidates:
 
            cx = px + dx * scale
            cy = py + dy * scale
 
            if ha == "center":
                x0 = cx - width / 2
            elif ha == "left":
                x0 = cx
            else:
                x0 = cx - width
 
            if va == "bottom":
                y0 = cy
            elif va == "top":
                y0 = cy - label_height
            else:
                y0 = cy - label_height / 2
 
            options.append(((dx, dy), ha, va, (x0, y0, x0 + width, y0 + label_height)))
 
        chosen = next(
            (
                option for option in options
                if not any(overlaps(option[3], box) for box in placed)
            ),
            options[0],
        )
 
        (dx, dy), ha, va, box = chosen
        placed.append(box)
 
        axis.annotate(
            name,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=fontsize,
        )
 
 
 
def load_data():

    missing = []
    for label, path in [
        ("Prediction", PREDICTION_FILE),
        ("Evaluation", EVALUATION_FILE),
        ("Preprocessed cohort", PREPROCESSED_FILE),
        ("Preprocessing metadata", PREPROCESSING_METADATA_FILE),
    ]:
        if not path.exists():
            missing.append(f"{label}: {path}")

    if missing:
        raise FileNotFoundError(
            "One or more required input files were not found:\n"
            + "\n".join(missing)
        )

    predictions = pd.read_csv(PREDICTION_FILE)
    evaluation = pd.read_csv(EVALUATION_FILE)
    cohort = pd.read_csv(PREPROCESSED_FILE)
    metadata = json.loads(PREPROCESSING_METADATA_FILE.read_text(encoding="utf-8"))
    if metadata.get("Normalization") is not NORMALIZATION:
        raise ValueError("Visualization refuses preprocessing metadata not marked Normalization=False.")
    if "stroke" not in cohort.columns:
        raise ValueError("Preprocessed cohort is missing the stroke target.")

    return predictions, evaluation, cohort
 
 
 
def validate_prediction_data(predictions):
 
    required_columns = ["Model", "K", "Repeat", "Fold", "SplitID", "SampleID", "Actual", "Probability", "Normalization"]
 
    missing = [c for c in required_columns if c not in predictions.columns]
 
    if missing:
        raise ValueError(
            "The following columns are missing in "
            f"training_predictions.csv:\n{missing}"
        )
    if not predictions["Normalization"].eq(NORMALIZATION).all():
        raise ValueError("Visualization refuses prediction artifacts not marked Normalization=False.")

    observed_k = set(pd.to_numeric(predictions["K"], errors="coerce").dropna())
    if observed_k != {K_FOLDS}:
        raise ValueError(
            f"Expected prediction rows only for K={K_FOLDS}; found {observed_k}."
        )

    for column in ("Repeat", "Fold", "SampleID", "Actual"):
        numeric = pd.to_numeric(predictions[column], errors="coerce")
        if numeric.isna().any() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(
                f"Visualization prediction column {column} must contain finite integers."
            )
        predictions[column] = numeric.astype(int)

    if set(predictions["Repeat"].unique()) != set(range(1, N_REPEATS + 1)):
        raise ValueError("Visualization predictions do not contain every configured repeat.")
    if set(predictions["Fold"].unique()) != set(range(1, K_FOLDS + 1)):
        raise ValueError("Visualization predictions do not contain every configured fold.")
    if not set(predictions["Actual"].unique()).issubset({0, 1}):
        raise ValueError("Visualization predictions contain invalid Actual labels.")

    duplicate_keys = ["Model", "K", "Repeat", "Fold", "SampleID"]
    if predictions.duplicated(duplicate_keys).any():
        raise ValueError("Visualization predictions contain duplicate Model/repeat/fold/SampleID rows.")

    probability = pd.to_numeric(predictions["Probability"], errors="coerce")
    if probability.isna().any() or not np.isfinite(probability.to_numpy(dtype=float)).all():
        raise ValueError("Visualization prediction probabilities must be finite.")
    if ((probability < 0.0) | (probability > 1.0)).any():
        raise ValueError("Visualization prediction probabilities must be within [0, 1].")

    return predictions
 
 
def validate_evaluation_data(evaluation):
 
    count_columns = [
        "Mean_TN_Per_Repeat",
        "Mean_FP_Per_Repeat",
        "Mean_FN_Per_Repeat",
        "Mean_TP_Per_Repeat",
    ]
    metric_columns = ["G-Mean", "AUC", "FPR", "FNR"]
    repeated_metric_columns = [
        "Average_Precision",
        "RepeatedOOF_Average_Precision",
        "RepeatedOOF_Brier",
    ]
 
    required_columns = (
        ["Model", "K", "Normalization"]
        + count_columns + metric_columns + repeated_metric_columns
    )
 
    missing = [c for c in required_columns if c not in evaluation.columns]
 
    if missing:
        raise ValueError(
            "The following columns are missing in "
            f"evaluation_results.csv:\n{missing}"
        )

    if not evaluation["Normalization"].eq(NORMALIZATION).all():
        raise ValueError("Visualization refuses evaluation artifacts not marked Normalization=False.")
 
    evaluation = evaluation.copy()
 
    for column in count_columns:
        evaluation[column] = pd.to_numeric(evaluation[column], errors="coerce")
 
    for column in metric_columns:
        evaluation[column] = to_percent(evaluation[column])

    for column in repeated_metric_columns:
        evaluation[column] = pd.to_numeric(evaluation[column], errors="coerce")
 
    evaluation = evaluation.dropna(subset=["G-Mean"]).copy()
 
    if evaluation.empty:
        raise ValueError("evaluation_results.csv has no valid evaluation data.")
 
    return evaluation
 
 
 
def plot_roc_curve(predictions):
 
    print("\n[1/6] Creating ROC curves...")
 
    score_column = first_existing_column(predictions, SCORE_COLUMN_CANDIDATES)
 
    if score_column is None:
        raise ValueError(
            "No probability/score column found in "
            "training_predictions.csv.\n\n"
            f"Available columns:\n{list(predictions.columns)}"
        )
 
    print(f"   Score column used: {score_column}")
 
    curves = []
 
    eligible = predictions[
        ~predictions["Model"].astype(str).str.startswith("LASSO sensitivity | ")
    ]
    for (model, repeat), data in eligible.groupby(["Model", "Repeat"], sort=False):
 
        y_true = pd.to_numeric(data["Actual"], errors="coerce")
        y_score = pd.to_numeric(data[score_column], errors="coerce")
 
        valid = y_true.notna() & y_score.notna()
        y_true = y_true[valid].astype(int)
        y_score = y_score[valid]
 
        if len(y_true) == 0:
            print(f"   ! {model}: no data, skipped")
            continue
 
        if y_true.nunique() < 2:
            print(f"   ! {model}: only one class present, skipped")
            continue
 
        fpr, tpr, _ = roc_curve(y_true, y_score)
        curves.append((model, int(repeat), fpr, tpr, auc(fpr, tpr)))
 
    curves.sort(key=lambda item: item[4], reverse=True)
 
    figure, axis = plt.subplots(figsize=(7, 6.6))
 
    for index, (model, repeat, fpr, tpr, roc_auc) in enumerate(curves):
        axis.plot(
            fpr,
            tpr,
            linewidth=2,
            color=ROC_COLORS[index % len(ROC_COLORS)],
            linestyle="-" if repeat % 2 else "--",
            label=f"{model} (repeat {repeat}, AUC = {roc_auc:.4f})",
        )
 
    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        color="#888888",
        label="Random classifier",
    )
 
    axis.set_xlim(-0.01, 1.01)
    axis.set_ylim(-0.01, 1.01)
    axis.set_aspect("equal", adjustable="box")
 
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    set_title(axis, "ROC Curves of All Models")
 
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right", frameon=True, framealpha=0.95)
 
    figure.tight_layout()
    save_figure(figure, "roc_curve_all_models.png")
 
    print(f"   Models plotted: {len(curves)}")
 
 
 
def plot_confusion_matrix(evaluation):
    primary = evaluation[evaluation["K"] == K_FOLDS].copy()
    primary = primary[primary["Model"] != "Nested model-selection procedure"]
    if primary.empty:
        print(f"   No confusion matrix rows found for K={K_FOLDS}; skipped.")
        return

    model_names = primary["Model"].tolist()
    columns = 3
    rows = int(np.ceil(len(model_names) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows))
    axes = np.asarray(axes).reshape(-1)
    last_image = None
    for axis, (_, item) in zip(axes, primary.iterrows()):
        counts = np.array(
            [
                [item["Mean_TN_Per_Repeat"], item["Mean_FP_Per_Repeat"]],
                [item["Mean_FN_Per_Repeat"], item["Mean_TP_Per_Repeat"]],
            ],
            dtype=float,
        )
        row_percent = np.divide(
            counts,
            counts.sum(axis=1, keepdims=True),
            out=np.zeros_like(counts),
            where=counts.sum(axis=1, keepdims=True) != 0,
        ) * 100
        last_image = axis.imshow(row_percent, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                axis.text(
                    j,
                    i,
                    f"{counts[i, j]:,.1f}\n({row_percent[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if row_percent[i, j] > 50 else "black",
                )
        axis.set_xticks([0, 1], ["Non-stroke", "Stroke"])
        axis.set_yticks([0, 1], ["Non-stroke", "Stroke"])
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        set_title(axis, f"{item['Model']} — mean counts/repeat, K={K_FOLDS}")
    for axis in axes[len(model_names):]:
        axis.set_visible(False)
    if last_image is not None:
        figure.colorbar(last_image, ax=axes[:len(model_names)].tolist(), label="Within-class percentage")
    figure.tight_layout()
    save_figure(figure, f"confusion_matrices_K{K_FOLDS}.png")
 
 
 
def plot_metric_ranking(evaluation, metric, title, xlabel, filename):
    """
    Horizontal ranking chart of one metric across models.
 
    The x-axis is zoomed around the data range, and value labels are
    placed inside the plot area so that nothing overflows the frame.
    """
 
    data = (
        evaluation
        .sort_values(by=metric, ascending=True)
        .reset_index(drop=True)
    )
 
    models = data["Model"].tolist()
    values = data[metric].to_numpy(dtype=float)
    y_positions = np.arange(len(values))
 
    best_index = int(np.argmax(values))
    colors = [
        COLOR_BEST if index == best_index else COLOR_OTHER
        for index in range(len(values))
    ]
 
    span = max(values.max() - values.min(), 1.0)
    lower = np.floor(values.min() - 0.6 * span)
    upper = np.ceil(values.max() + 0.5 * span)
 
    figure, axis = plt.subplots(figsize=(7, 4.8))
 
    if RANKING_STYLE == "bar":
        axis.barh(y_positions, values, color=colors, height=0.6, zorder=3)
        xlabel = f"{xlabel} (axis truncated)"
    else:
        axis.hlines(
            y_positions, lower, values,
            color=colors, linewidth=2.5, zorder=2,
        )
        axis.scatter(
            values, y_positions,
            s=100, color=colors, zorder=3,
            edgecolor="white", linewidth=0.8,
        )
 
    for index, value in enumerate(values):
        axis.annotate(
            f"{value:.2f}%",
            (value, y_positions[index]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=11,
            fontweight="bold" if index == best_index else "normal",
        )
 
    axis.set_xlim(lower, upper)
    axis.set_ylim(-0.6, len(values) - 0.4)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
 
    axis.set_yticks(y_positions)
    axis.set_yticklabels(models)
 
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Model")
    set_title(axis, title)
 
    axis.grid(axis="x", alpha=0.25, zorder=0)
    axis.set_axisbelow(True)
 
    axis.legend(
        handles=[
            Line2D(
                [0], [0],
                marker="o", linestyle="",
                markerfacecolor=COLOR_BEST, markeredgecolor="white",
                markersize=9, label="Highest value",
            )
        ],
        loc="lower right",
        frameon=False,
    )
 
    figure.tight_layout()
    save_figure(figure, filename)
 
 
def plot_gmean(evaluation):
 
    print("\n[3/6] Creating G-Mean comparison chart...")
 
    plot_metric_ranking(
        evaluation,
        metric="G-Mean",
        title="G-Mean Comparison Across Models",
        xlabel="G-Mean (%)",
        filename="gmean_comparison.png",
    )
 
 
def plot_auc(evaluation):
 
    print("\n[4/6] Creating AUC comparison chart...")
 
    plot_metric_ranking(
        evaluation,
        metric="AUC",
        title="AUC Comparison Across Models",
        xlabel="AUC (%)",
        filename="auc_comparison.png",
    )
 
 
 
def plot_scatter(evaluation, x_column, y_column, xlabel, ylabel, title, filename):
    """Scatter plot of two metrics with model labels and a linear trend line."""
 
    data = evaluation.dropna(subset=[x_column, y_column]).copy().reset_index(drop=True)
 
    if len(data) < 2:
        raise ValueError(
            f"Not enough data to create the {x_column} vs. {y_column} scatter plot."
        )
 
    x = data[x_column].to_numpy(dtype=float)
    y = data[y_column].to_numpy(dtype=float)
 
    names = [
        MODEL_ABBREVIATIONS.get(model, model)
        for model in data["Model"]
    ]
 
    if "Rank_Score" in data.columns:
        best_index = int(
            data.sort_values(
                ["Rank_Score", "G-Mean"],
                ascending=[True, False],
            ).index[0]
        )
    else:
        best_index = int(np.argmax(data["G-Mean"].to_numpy(dtype=float)))
    colors = [
        COLOR_BEST if index == best_index else COLOR_OTHER
        for index in range(len(data))
    ]
 
    figure, axis = plt.subplots(figsize=(7, 5.4))
 
    axis.scatter(
        x, y,
        s=100, c=colors, zorder=3,
        edgecolor="white", linewidth=0.8,
    )
 
    slope, intercept = np.polyfit(x, y, 1)
    correlation = np.corrcoef(x, y)[0, 1]
    x_line = np.linspace(x.min(), x.max(), 100)
 
    axis.plot(
        x_line,
        slope * x_line + intercept,
        linestyle=":",
        linewidth=2,
        color=COLOR_TREND,
        zorder=2,
    )
 
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    set_title(axis, title)
 
    axis.margins(x=0.12, y=0.14)
    axis.grid(alpha=0.25)
    axis.set_axisbelow(True)
 
    axis.legend(
        handles=[
            Line2D(
                [0], [0],
                color=COLOR_TREND, linestyle=":", linewidth=2,
                label=f"Linear trend (r = {correlation:.2f})",
            ),
            Line2D(
                [0], [0],
                marker="o", linestyle="",
                markerfacecolor=COLOR_BEST, markeredgecolor="white",
                markersize=9, label="Best model (G-Mean)",
            ),
        ],
        loc="best",
        frameon=False,
    )
 
    figure.tight_layout()
 
    place_point_labels(axis, x, y, names)
 
    save_figure(figure, filename)
 
 
def plot_scatter_fpr_fnrate(evaluation):
 
    print("\n[5/6] Creating scatter plot of FPR vs. FNR...")
 
    plot_scatter(
        evaluation,
        x_column="FPR",
        y_column="FNR",
        xlabel="False Positive Rate (%)",
        ylabel="False Negative Rate (%)",
        title="FPR vs. FNR",
        filename="scatter_fpr_fnrate.png",
    )
 
 
def plot_scatter_fnrate_gmean(evaluation):
 
    print("\n[6/6] Creating scatter plot of FNR vs. G-Mean...")
 
def _sample_averaged_predictions(predictions, k):
    """Aggregate within each repeat; do not combine predictions from fitted repeats."""
    data = predictions[
        (predictions["K"] == k)
        & (predictions["Model"] != "Nested model-selection procedure")
        & ~predictions["Model"].astype(str).str.startswith("LASSO sensitivity | ")
    ]
    return data.groupby(["Model", "Repeat", "SampleID"], as_index=False).agg(
        Actual=("Actual", "first"), Probability=("Probability", "mean")
    )


def plot_repeated_cv_curves(predictions, evaluation):
    """Create ROC, PR, and calibration figures separately for each outer K."""
    for k in sorted(pd.to_numeric(predictions["K"], errors="coerce").dropna().unique()):
        averaged = _sample_averaged_predictions(predictions, int(k))
        models = list(averaged["Model"].dropna().unique())
        colors = {name: ROC_COLORS[i % len(ROC_COLORS)] for i, name in enumerate(models)}

        roc_figure, roc_axis = plt.subplots(figsize=(7.2, 6.2))
        pr_figure, pr_axis = plt.subplots(figsize=(7.2, 6.2))
        calibration_figure, calibration_axis = plt.subplots(figsize=(7.2, 6.2))

        for (model, repeat), data in averaged.groupby(["Model", "Repeat"], sort=False):
            y_true = data["Actual"].to_numpy(dtype=int)
            probability = data["Probability"].to_numpy(dtype=float)
            if np.unique(y_true).size < 2:
                continue
            curve_label = f"{model} (repeat {int(repeat)})"

            fpr, tpr, _ = roc_curve(y_true, probability)
            roc_auc = auc(fpr, tpr)
            roc_axis.plot(
                fpr, tpr, color=colors[model], linewidth=1.8,
                linestyle="-" if int(repeat) % 2 else "--",
                label=f"{curve_label} (AUC={roc_auc:.3f})",
            )

            precision, recall, _ = precision_recall_curve(y_true, probability)
            ap = average_precision_score(y_true, probability)
            pr_axis.plot(
                recall, precision, color=colors[model], linewidth=1.8,
                linestyle="-" if int(repeat) % 2 else "--",
                label=f"{curve_label} (AP={ap:.3f})",
            )

            fraction_positive, mean_predicted = calibration_curve(
                y_true, probability, n_bins=10, strategy="quantile"
            )
            plotted_brier = float(brier_score_loss(y_true, probability))
            brier_label = f" (Brier={plotted_brier:.3f})"
            calibration_axis.plot(
                mean_predicted,
                fraction_positive,
                marker="o",
                linewidth=1.8,
                color=colors[model],
                linestyle="-" if int(repeat) % 2 else "--",
                label=f"{curve_label}{brier_label}",
            )

        roc_axis.plot([0, 1], [0, 1], "--", color="#888888", label="No-skill")
        roc_axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="False Positive Rate", ylabel="True Positive Rate")
        set_title(roc_axis, f"ROC Curves — Outer K={int(k)}")
        roc_axis.grid(alpha=0.25)
        roc_axis.legend(loc="lower right", fontsize=8)

        prevalence = float(averaged["Actual"].mean()) if not averaged.empty else 0.0
        pr_axis.axhline(prevalence, linestyle="--", color="#888888", label=f"Prevalence={prevalence:.3f}")
        pr_axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
        set_title(pr_axis, f"Precision–Recall Curves — Outer K={int(k)}")
        pr_axis.grid(alpha=0.25)
        pr_axis.legend(loc="best", fontsize=8)

        calibration_axis.plot([0, 1], [0, 1], "--", color="#888888", label="Perfect calibration")
        calibration_axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed fraction positive")
        set_title(calibration_axis, f"Calibration Curves — Outer K={int(k)}")
        calibration_axis.grid(alpha=0.25)
        calibration_axis.legend(loc="upper left", fontsize=8)

        for figure, filename in (
            (roc_figure, f"roc_curve_K{k}.png"),
            (pr_figure, f"precision_recall_curve_K{k}.png"),
            (calibration_figure, f"calibration_curve_K{k}.png"),
        ):
            figure.tight_layout()
            save_figure(figure, filename)


def plot_metric_ci_by_k(evaluation):
    metrics = ["Average_Precision", "ROC_AUC", "F1", "MCC"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    base = evaluation[evaluation["Model"] != "Nested model-selection procedure"]
    for axis, metric in zip(axes.flat, metrics):
        lower = f"{metric}_CI95_Lower"
        upper = f"{metric}_CI95_Upper"
        if metric not in base.columns:
            continue
        for index, (model, group) in enumerate(base.groupby("Model", sort=False)):
            group = group.sort_values("K")
            axis.plot(group["K"], group[metric], marker="o", label=model, color=ROC_COLORS[index % len(ROC_COLORS)])
            if lower in group.columns and upper in group.columns:
                axis.fill_between(group["K"], group[lower], group[upper], alpha=0.12, color=ROC_COLORS[index % len(ROC_COLORS)])
        axis.set_ylabel(
            "Average Precision (AP)" if metric == "Average_Precision" else metric
        )
        axis.set_xticks(sorted(base["K"].unique()))
        axis.grid(alpha=0.25)
    for axis in axes[-1, :]:
        axis.set_xlabel("Outer fold count K")
    axes[0, 0].legend(fontsize=7, loc="best")
    set_title(axes[0, 0], f"Repeated nested-CV metrics with corrected 95% CIs — K={K_FOLDS}")
    figure.tight_layout()
    save_figure(figure, "metrics_95ci_by_K.png")

    plot_scatter(
        evaluation,
        x_column="FNR",
        y_column="G-Mean",
        xlabel="False Negative Rate (%)",
        ylabel="G-Mean (%)",
        title="FNR vs. G-Mean",
        filename="scatter_fnrate_gmean.png",
    )


def _validate_decision_curve_data(data, metadata_file=PREPROCESSING_METADATA_FILE):
    if metadata_file is not None:
        metadata_path = Path(metadata_file)
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Preprocessing metadata not found for DCA validation: {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("Normalization") is not NORMALIZATION:
            raise ValueError(
                "Decision-curve plot refuses preprocessing metadata not marked Normalization=False."
            )

    required_columns = {"Normalization", "Model", "K", "Repeat", "Strategy", "Threshold", "NetBenefit"}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(
            f"Decision-curve data is missing columns: {sorted(missing)}"
        )
    if not data["Normalization"].eq(NORMALIZATION).all():
        raise ValueError(
            "Decision-curve plot refuses data not marked Normalization=False."
        )
    if set(pd.to_numeric(data["K"], errors="coerce").dropna()) != {K_FOLDS}:
        raise ValueError(f"Decision-curve data must contain only K={K_FOLDS}.")
    return data[data["K"] == K_FOLDS].copy()


def plot_decision_curve_analysis():
    if not DECISION_CURVE_FILE.is_file():
        raise FileNotFoundError(
            f"Decision curve data not found: {DECISION_CURVE_FILE}. Run evaluation.py first."
        )
    data = _validate_decision_curve_data(pd.read_csv(DECISION_CURVE_FILE))
    figure, axis = plt.subplots(figsize=(10, 7))
    model_data = data[data["Strategy"] == "Model"]
    model_data = model_data[
        ~model_data["Model"].astype(str).str.startswith("LASSO sensitivity | ")
    ]
    models = list(model_data["Model"].dropna().unique())
    colors = {name: ROC_COLORS[i % len(ROC_COLORS)] for i, name in enumerate(models)}
    for (model, repeat), group in model_data.groupby(["Model", "Repeat"], sort=False):
        group = group.sort_values("Threshold")
        axis.plot(
            group["Threshold"],
            group["NetBenefit"],
            label=f"{model} (repeat {int(repeat)})",
            color=colors[model],
            linestyle="-" if int(repeat) % 2 else "--",
        )
    baselines = data[data["Strategy"].isin(["Treat all", "Treat none"])].drop_duplicates(
        ["Strategy", "Threshold"]
    )
    for strategy, group in baselines.groupby("Strategy", sort=False):
        group = group.sort_values("Threshold")
        axis.plot(
            group["Threshold"],
            group["NetBenefit"],
            label=strategy,
            linestyle="--",
            color="#555555" if strategy == "Treat all" else "#999999",
        )
    axis.set_xlabel("Threshold probability")
    axis.set_ylabel("Net benefit")
    axis.set_xlim(0, 1)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")
    set_title(axis, f"Decision Curve Analysis — K={K_FOLDS}")
    figure.tight_layout()
    save_figure(figure, f"decision_curve_analysis_K{K_FOLDS}.png")
 
 
 
def main():
 
    print("\n" + "=" * 70)
    print("VISUALIZATION")
    print("Normalization=False | variant=no_normalization")
    print("=" * 70)
 
    predictions, evaluation, cohort = load_data()
 
    predictions = validate_prediction_data(predictions)
    predictions = validate_oof_predictions(
        predictions,
        cohort["stroke"],
        k_folds=K_FOLDS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        normalization=NORMALIZATION,
        expected_models=build_expected_oof_models(),
    )
    evaluation = validate_evaluation_data(evaluation)
 
    print(f"\nPrediction file  : {PREDICTION_FILE}")
    print(f"Evaluation file  : {EVALUATION_FILE}")
    print(f"Output folder    : {OUTPUT_DIR}")
 
    print(f"\nPrediction rows  : {len(predictions):,}")
    print(f"Number of models : {predictions['Model'].nunique()}")
    print(f"Evaluation rows  : {len(evaluation):,}")
 
    plot_repeated_cv_curves(predictions, evaluation)
    plot_metric_ci_by_k(evaluation)
    plot_decision_curve_analysis()
    plot_confusion_matrix(evaluation)
 
    print("\n" + "=" * 70)
    print("ALL FIGURES CREATED SUCCESSFULLY")
    print("=" * 70)
 
    print("\nOutput files:")
    print("ROC, PR and calibration curves: visualization/no_normalization/K_*/")
    print(f"Metric confidence intervals: {OUTPUT_DIR}/metrics_95ci_by_K.png")
    print(f"Decision curve analysis: {OUTPUT_DIR}/decision_curve_analysis_K{K_FOLDS}.png")
    print(f"Per-model mean confusion counts for K={K_FOLDS}: {OUTPUT_DIR}/confusion_matrices_K{K_FOLDS}.png")
 
    print("\nAll files saved.")
 
 
 
if __name__ == "__main__":
    main()

