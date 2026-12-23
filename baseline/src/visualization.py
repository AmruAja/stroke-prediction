"""
visualization.py
 
Generates the 6 figures used in the manuscript:
 
1. ROC curves of all models
2. One confusion matrix per repeat for the best experiment
3. G-Mean comparison across models
4. AUC comparison across models
5. Scatter plot of FPR vs. FNR
6. Scatter plot of FNR vs. G-Mean
 
Input:
- model_training/training_predictions.csv
- evaluation/evaluation_results.csv
 
Output (visualization/):
- roc_curve_all_models.png
- confusion_matrix_best_model_repeat_1.png
- confusion_matrix_best_model_repeat_2.png
- gmean_comparison.png
- auc_comparison.png
- scatter_fpr_fnrate.png
- scatter_fnrate_gmean.png
"""
 
 
import matplotlib
 
matplotlib.use("Agg")
 
 
 
from io import BytesIO
from pathlib import Path
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cv_config import K_FOLDS
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import auc, confusion_matrix, roc_curve
 
 
 
PROJECT_DIR = Path(__file__).resolve().parent.parent
 
PREDICTION_FILE = (
    PROJECT_DIR / "model_training" / f"K_{K_FOLDS}" / "training_predictions.csv"
)
EVALUATION_FILE = (
    PROJECT_DIR / "evaluation" / f"K_{K_FOLDS}" / "evaluation_results.csv"
)
OUTPUT_DIR = PROJECT_DIR / "visualization" / f"K_{K_FOLDS}"

 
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
        ("Calibration curve", EVALUATION_FILE.parent / "calibration_curve_data.csv"),
        ("Decision curve", EVALUATION_FILE.parent / "decision_curve_data.csv"),
        ("Precision-recall curve", EVALUATION_FILE.parent / "precision_recall_curve_data.csv"),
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
    calibration = pd.read_csv(EVALUATION_FILE.parent / "calibration_curve_data.csv")
    decision_curve = pd.read_csv(EVALUATION_FILE.parent / "decision_curve_data.csv")
    precision_recall = pd.read_csv(
        EVALUATION_FILE.parent / "precision_recall_curve_data.csv"
    )
    return predictions, evaluation, calibration, decision_curve, precision_recall
 
 
 
def validate_prediction_data(predictions):
 
    required_columns = [
        "Experiment", "Model", "Repeat", "Fold", "SampleID", "SampleOrder",
        "Actual", "Predicted", "Probability",
    ]
 
    missing = [c for c in required_columns if c not in predictions.columns]
 
    if missing:
        raise ValueError(
            "The following columns are missing in "
            f"training_predictions.csv:\n{missing}"
        )
 
    return predictions
 
 
def validate_evaluation_data(evaluation):
 
    metric_columns = ["G-Mean", "AUC", "FPR", "FNR", "PPV", "Sensitivity_Threshold"]
 
    required_columns = ["Experiment", "Model"] + metric_columns
 
    missing = [c for c in required_columns if c not in evaluation.columns]
 
    if missing:
        raise ValueError(
            "The following columns are missing in "
            f"evaluation_results.csv:\n{missing}"
        )
 
    evaluation = evaluation.copy()
 
    for column in metric_columns:
        if column in evaluation.columns:
            evaluation[column] = to_percent(evaluation[column])
        for bound in (f"{column}_CI_Lower", f"{column}_CI_Upper"):
            if bound in evaluation.columns:
                evaluation[bound] = to_percent(evaluation[bound])
 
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
 
    group_column = "Experiment" if "Experiment" in predictions.columns else "Model"
    for model in predictions[group_column].dropna().unique():
 
        data = predictions[predictions[group_column] == model]
        if {"SampleID", "Repeat"}.issubset(data.columns):
            data = data.groupby("SampleID", as_index=False).agg(
                Actual=("Actual", "first"),
                Probability=(score_column, "mean"),
            )
            score_column_for_group = "Probability"
        else:
            score_column_for_group = score_column
 
        y_true = pd.to_numeric(data["Actual"], errors="coerce")
        y_score = pd.to_numeric(data[score_column_for_group], errors="coerce")
 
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
        curves.append((model, fpr, tpr, auc(fpr, tpr)))
 
    curves.sort(key=lambda item: item[3], reverse=True)
 
    figure, axis = plt.subplots(figsize=(7, 6.6))
 
    for index, (model, fpr, tpr, roc_auc) in enumerate(curves):
        axis.plot(
            fpr,
            tpr,
            linewidth=2,
            color=ROC_COLORS[index % len(ROC_COLORS)],
            label=f"{model} (AUC = {roc_auc:.4f})",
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
 
 
 
def plot_confusion_matrix(evaluation, predictions):
 
    print("\n[2/6] Creating confusion matrix...")
 
    best = (
        evaluation
        .sort_values(
            by=(
                ["Rank_Score", "G-Mean"]
                if "Rank_Score" in evaluation.columns
                else ["G-Mean"]
            ),
            ascending=(
                [True, False]
                if "Rank_Score" in evaluation.columns
                else [False]
            ),
        )
        .reset_index(drop=True)
        .iloc[0]
    )
 
    best_model = best.get("Experiment", best["Model"])
    print(f"   Best experiment: {best_model}")
    experiment_rows = predictions.loc[predictions["Experiment"] == best_model]
    if experiment_rows.empty:
        raise ValueError(f"No predictions found for selected experiment {best_model!r}.")

    names = [["TN", "FP"], ["FN", "TP"]]
    class_labels = ["Non-stroke (0)", "Stroke (1)"]
    for repeat, rows in experiment_rows.groupby("Repeat", sort=True):
        cm = confusion_matrix(
            rows["Actual"].astype(int),
            rows["Predicted"].astype(int),
            labels=[0, 1],
        )
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        gmean = np.sqrt(sensitivity * specificity)
        row_percent = cm / cm.sum(axis=1, keepdims=True) * 100
        figure, axis = plt.subplots(figsize=(6.4, 5.6))
        image = axis.imshow(row_percent, cmap="Blues", vmin=0, vmax=100)
        colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label("Percentage of True Class (%)")
        colorbar.outline.set_visible(False)
        for i in range(2):
            for j in range(2):
                axis.text(
                    j, i,
                    f"{names[i][j]}\n{cm[i, j]:,}\n({row_percent[i, j]:.2f}%)",
                    ha="center", va="center", fontsize=13,
                    fontweight="bold",
                    color="white" if row_percent[i, j] > 50 else "black",
                )
        axis.set_xticks([0, 1])
        axis.set_xticklabels(class_labels)
        axis.set_yticks([0, 1])
        axis.set_yticklabels(class_labels, rotation=90, va="center")
        axis.set_xlabel("Predicted Label")
        axis.set_ylabel("True Label")
        axis.tick_params(length=0)
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(False)
        set_title(axis, f"{best_model} | Repeat {repeat}\nG-Mean = {gmean:.2%}")
        figure.tight_layout()
        save_figure(figure, f"confusion_matrix_best_model_repeat_{repeat}.png")
 
 
 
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
 
    label_column = "Experiment" if "Experiment" in data.columns else "Model"
    models = data[label_column].tolist()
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
        lower_column = f"{metric}_CI_Lower"
        upper_column = f"{metric}_CI_Upper"
        if lower_column in data.columns and upper_column in data.columns:
            lower_ci = data[lower_column].to_numpy(dtype=float)
            upper_ci = data[upper_column].to_numpy(dtype=float)
            finite = np.isfinite(lower_ci) & np.isfinite(upper_ci)
            axis.errorbar(
                values[finite], y_positions[finite],
                xerr=np.vstack([
                    np.maximum(values[finite] - lower_ci[finite], 0),
                    np.maximum(upper_ci[finite] - values[finite], 0),
                ]),
                fmt="none", ecolor="#333333", capsize=3, linewidth=1.2, zorder=4,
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
    """Scatter metrics; add a trend line only when the data supports fitting it."""
 
    data = evaluation.dropna(subset=[x_column, y_column]).copy().reset_index(drop=True)
    finite_rows = np.isfinite(data[x_column].to_numpy(dtype=float)) & np.isfinite(
        data[y_column].to_numpy(dtype=float)
    )
    data = data.loc[finite_rows].reset_index(drop=True)

    if data.empty:
        raise ValueError(
            f"No finite data to create the {x_column} vs. {y_column} scatter plot."
        )
 
    x = data[x_column].to_numpy(dtype=float)
    y = data[y_column].to_numpy(dtype=float)
    label_column = "Experiment" if "Experiment" in data.columns else "Model"
 
    names = [
        MODEL_ABBREVIATIONS.get(model, model)
        for model in data[label_column]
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
 
    trend_fitted = False
    correlation = np.nan
    if len(data) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        try:
            slope, intercept = np.polyfit(x, y, 1)
            correlation = float(np.corrcoef(x, y)[0, 1])
            if np.isfinite(slope) and np.isfinite(intercept) and np.isfinite(correlation):
                x_line = np.linspace(x.min(), x.max(), 100)
                axis.plot(
                    x_line,
                    slope * x_line + intercept,
                    linestyle=":",
                    linewidth=2,
                    color=COLOR_TREND,
                    zorder=2,
                )
                trend_fitted = True
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            trend_fitted = False
 
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    set_title(axis, title)
 
    axis.margins(x=0.12, y=0.14)
    axis.grid(alpha=0.25)
    axis.set_axisbelow(True)
 
    legend_handles = []
    if trend_fitted:
        legend_handles.append(
            Line2D(
                [0], [0],
                color=COLOR_TREND, linestyle=":", linewidth=2,
                label=f"Linear trend (r = {correlation:.2f})",
            )
        )
    legend_handles.append(
        Line2D(
            [0], [0],
            marker="o", linestyle="",
            markerfacecolor=COLOR_BEST, markeredgecolor="white",
            markersize=9, label="Best model (G-Mean)",
        )
    )
    axis.legend(handles=legend_handles, loc="best", frameon=False)
 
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
 
    plot_scatter(
        evaluation,
        x_column="FNR",
        y_column="G-Mean",
        xlabel="False Negative Rate (%)",
        ylabel="G-Mean (%)",
        title="FNR vs. G-Mean",
        filename="scatter_fnrate_gmean.png",
    )


def plot_precision_recall_curve(curve_data):
    figure, axis = plt.subplots(figsize=(7, 6))
    for index, (experiment, rows) in enumerate(curve_data.groupby("Experiment", sort=False)):
        rows = rows.sort_values("Recall")
        axis.plot(
            rows["Recall"], rows["Precision"],
            color=ROC_COLORS[index % len(ROC_COLORS)], linewidth=2, label=experiment,
        )
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision (PPV)")
    set_title(axis, "Precision-Recall Curves (Repeated OOF)")
    axis.grid(alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    save_figure(figure, "precision_recall_curve_all_models.png")


def plot_calibration_curve(calibration):
    rows = calibration.loc[calibration["Repeat"].astype(str) == "repeated_oof"]
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], "--", color="#777777", label="Perfect calibration")
    for index, (experiment, group) in enumerate(rows.groupby("Experiment", sort=False)):
        group = group.sort_values("Bin")
        axis.plot(
            group["Mean_Predicted"], group["Observed_Fraction_Positive"],
            marker="o", linewidth=1.8,
            color=ROC_COLORS[index % len(ROC_COLORS)], label=experiment,
        )
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
             ylabel="Observed fraction positive")
    set_title(axis, "Calibration Curves (Repeated OOF)")
    axis.grid(alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    save_figure(figure, "calibration_curve_all_models.png")


def plot_decision_curve(decision_curve):
    rows = decision_curve.loc[
        decision_curve["Repeat"].astype(str) == "repeated_oof"
    ]
    figure, axis = plt.subplots(figsize=(8, 6))
    model_rows = rows.loc[rows["Strategy"] == "model"]
    for index, (experiment, group) in enumerate(model_rows.groupby("Experiment", sort=False)):
        group = group.sort_values("Threshold")
        axis.plot(
            group["Threshold"], group["Net_Benefit"],
            linewidth=1.8, color=ROC_COLORS[index % len(ROC_COLORS)], label=experiment,
        )
    reference = rows.loc[rows["Strategy"].isin(["treat_all", "treat_none"])]
    for strategy, group in reference.groupby("Strategy"):
        group = group.sort_values("Threshold").drop_duplicates("Threshold")
        axis.plot(group["Threshold"], group["Net_Benefit"],
                  linestyle="--", color="#333333", label=strategy.replace("_", " "))
    axis.set(xlim=(0, 1), xlabel="Threshold probability", ylabel="Net benefit")
    set_title(axis, "Decision Curve Analysis (Repeated OOF)")
    axis.grid(alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    save_figure(figure, "decision_curve_analysis.png")


def plot_confidence_interval_comparison(evaluation):
    metrics = (("G-Mean", "G-Mean (%)"), ("AUC", "ROC-AUC (%)"))
    figure, axes = plt.subplots(1, 2, figsize=(13, 6))
    for axis, (metric, label) in zip(axes, metrics):
        data = evaluation.sort_values(metric).reset_index(drop=True)
        y = np.arange(len(data))
        values = data[metric].to_numpy(dtype=float)
        low = data[f"{metric}_CI_Lower"].to_numpy(dtype=float)
        high = data[f"{metric}_CI_Upper"].to_numpy(dtype=float)
        finite = np.isfinite(low) & np.isfinite(high)
        axis.errorbar(
            values, y,
            xerr=np.vstack([
                np.where(finite, np.maximum(values - low, 0), 0),
                np.where(finite, np.maximum(high - values, 0), 0),
            ]),
            fmt="o", color=COLOR_OTHER, ecolor="#555555", capsize=3,
        )
        axis.set_yticks(y)
        axis.set_yticklabels(data["Experiment"])
        axis.set_xlabel(label)
        axis.grid(axis="x", alpha=0.25)
    set_title(axes[0], "Corrected 95% CI: G-Mean")
    set_title(axes[1], "Corrected 95% CI: ROC-AUC")
    figure.tight_layout()
    save_figure(figure, "corrected_confidence_intervals.png")
 
 
 
def main():
 
    print("\n" + "=" * 70)
    print("VISUALIZATION")
    print("=" * 70)
 
    predictions, evaluation, calibration, decision_curve, precision_recall = load_data()
 
    predictions = validate_prediction_data(predictions)
    evaluation = validate_evaluation_data(evaluation)
 
    print(f"\nPrediction file  : {PREDICTION_FILE}")
    print(f"Evaluation file  : {EVALUATION_FILE}")
    print(f"Output folder    : {OUTPUT_DIR}")
 
    print(f"\nPrediction rows  : {len(predictions):,}")
    print(f"Number of experiments : {predictions['Experiment'].nunique()}")
    print(f"Evaluation rows  : {len(evaluation):,}")
    print(f"Normalization=True; K={K_FOLDS}; Scenario=Baseline")
 
    plot_roc_curve(predictions)
    plot_confusion_matrix(evaluation, predictions)
    plot_gmean(evaluation)
    plot_auc(evaluation)
    plot_scatter_fpr_fnrate(evaluation)
    plot_scatter_fnrate_gmean(evaluation)
    plot_precision_recall_curve(precision_recall)
    plot_calibration_curve(calibration)
    plot_decision_curve(decision_curve)
    plot_confidence_interval_comparison(evaluation)
 
    print("\n" + "=" * 70)
    print("ALL FIGURES CREATED SUCCESSFULLY")
    print("=" * 70)
 
    print("\nOutput files:")
    print(f"1. visualization/K_{K_FOLDS}/roc_curve_all_models.png")
    print(f"2. visualization/K_{K_FOLDS}/confusion_matrix_best_model_repeat_1.png")
    print(f"3. visualization/K_{K_FOLDS}/confusion_matrix_best_model_repeat_2.png")
    print(f"4. visualization/K_{K_FOLDS}/gmean_comparison.png")
    print(f"5. visualization/K_{K_FOLDS}/auc_comparison.png")
    print(f"6. visualization/K_{K_FOLDS}/scatter_fpr_fnrate.png")
    print(f"7. visualization/K_{K_FOLDS}/scatter_fnrate_gmean.png")
 
    print("\nAll files saved.")
 
 
 
if __name__ == "__main__":
    main()
 
