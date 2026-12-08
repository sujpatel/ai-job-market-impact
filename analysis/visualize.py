'''
This creates all charts (chart1 to chart6) from the processed data and results.
It reads data/processed/ and outputs/ CSVs
It writes outputs/chart1_... through chart6_... (.png)
'''


import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

EXPOSURE_COLORS = {"high": "#257de0", "middle": "#9c9c9c", "low": "#f47230"}
CLUSTER_COLORS = ["#00b894", "#6a4ce2"]
AI_SHARE_COLOR = "#6a4ce2"
PREDICTED_COLOR = "#666666"
MARKER_COLOR = "#666666"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"

EXAMPLE_SECTORS = ["Software Development", "Data & Analytics", "Marketing", "Nursing", "Construction", "Driving"]
PREDICTION_SECTORS = ["Software Development", "Marketing", "Nursing", "Construction"]
LABELED_SCATTER_SECTORS = ["Software Development", "Data & Analytics", "Customer Service", "Nursing", "Construction", "Driving"]
POSTINGS_AXIS_LABEL = "Job postings index (Feb 2020 = 100)"


def apply_chart_style():
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"],
        "font.size": 10,
        "text.color": TEXT_COLOR,
        "axes.labelcolor": SECONDARY_TEXT_COLOR,
        "axes.edgecolor": AXIS_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.8,
        "xtick.color": SECONDARY_TEXT_COLOR,
        "ytick.color": SECONDARY_TEXT_COLOR,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def mark_date(axis, date, label, show_label, label_side="right"):
    axis.axvline(pd.Timestamp(date), color=MARKER_COLOR, linestyle="--", linewidth=1)
    if show_label:
        horizontal_offset = 4 if label_side == "right" else -4
        axis.annotate(label, xy=(pd.Timestamp(date), 1), xycoords=("data", "axes fraction"),
                      xytext=(horizontal_offset, -4), textcoords="offset points", va="top",
                      ha="left" if label_side == "right" else "right",
                      fontsize=8, color=SECONDARY_TEXT_COLOR)


def exposure_legend_handles(groups):
    return [Line2D([0], [0], color=EXPOSURE_COLORS[group], linewidth=2, label=f"{group.capitalize()} AI exposure")
            for group in groups]


def save_chart(figure, file_name):
    figure.savefig(config.OUTPUTS_DIR / file_name, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {file_name}")


def chart_postings_over_time(weekly_postings):
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True)
    for axis, sector_name in zip(axes.flat, EXAMPLE_SECTORS):
        sector_rows = weekly_postings[weekly_postings["sector"] == sector_name]
        exposure_group = sector_rows["exposure"].iloc[0]
        axis.plot(sector_rows["date"], sector_rows["postings"], color=EXPOSURE_COLORS[exposure_group])
        mark_date(axis, config.CHATGPT_RELEASE_DATE, "ChatGPT", show_label=axis is axes.flat[0])
        axis.set_title(sector_name, loc="left")
    for axis in axes[:, 0]:
        axis.set_ylabel(POSTINGS_AXIS_LABEL)
    figure.legend(handles=exposure_legend_handles(["high", "low"]), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    figure.suptitle("1. Job postings over time for selected sectors", x=0.01, ha="left", y=1.06, fontweight="bold")
    figure.tight_layout()
    save_chart(figure, "chart1_postings_over_time.png")


def chart_high_vs_low(weekly_postings):
    group_means = (weekly_postings[weekly_postings["exposure"].isin(["high", "low"])]
                   .groupby(["date", "exposure"])["postings"].mean().unstack())
    figure, axis = plt.subplots(figsize=(10, 5))
    for group in ["high", "low"]:
        axis.plot(group_means.index, group_means[group], color=EXPOSURE_COLORS[group],
                  label=f"{group.capitalize()} AI exposure (16 sectors)")
        axis.annotate(f"{group.capitalize()}", xy=(group_means.index[-1], group_means[group].iloc[-1]),
                      xytext=(6, 0), textcoords="offset points", va="center",
                      color=TEXT_COLOR, fontsize=9)
    mark_date(axis, config.PLACEBO_DATE, "Placebo date", show_label=True, label_side="left")
    mark_date(axis, config.CHATGPT_RELEASE_DATE, "ChatGPT", show_label=True)
    axis.set_ylabel(POSTINGS_AXIS_LABEL)
    axis.set_title("2. Average postings: high vs. low AI exposure sectors", loc="left")
    axis.legend(loc="upper right")
    save_chart(figure, "chart2_high_vs_low_exposure.png")


def chart_ai_mentions(weekly_ai_share):
    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.plot(weekly_ai_share["date"], weekly_ai_share["AI_share_postings"], color=AI_SHARE_COLOR)
    mark_date(axis, config.CHATGPT_RELEASE_DATE, "ChatGPT", show_label=True)
    axis.set_ylabel("% of US postings mentioning AI")
    axis.set_ylim(bottom=0)
    axis.set_title("3. Share of US job postings mentioning AI", loc="left")
    save_chart(figure, "chart3_ai_mentions.png")


def chart_actual_vs_predicted(weekly_postings, predictions):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    gap_end = pd.Timestamp(config.CHATGPT_RELEASE_DATE) + pd.Timedelta(weeks=config.GAP_MEASUREMENT_WEEKS)
    for axis, sector_name in zip(axes.flat, PREDICTION_SECTORS):
        actual_rows = weekly_postings[(weekly_postings["sector"] == sector_name) & (weekly_postings["date"] >= "2021-01-01")]
        predicted_rows = predictions[predictions["sector"] == sector_name]
        exposure_group = actual_rows["exposure"].iloc[0]
        axis.axvspan(pd.Timestamp(config.CHATGPT_RELEASE_DATE), gap_end, color=GRID_COLOR, alpha=0.6, linewidth=0)
        axis.plot(actual_rows["date"], actual_rows["postings"], color=EXPOSURE_COLORS[exposure_group], label="Actual")
        axis.plot(predicted_rows["date"], predicted_rows["predicted"], color=PREDICTED_COLOR,
                  linestyle="--", label="Predicted without ChatGPT")
        mark_date(axis, config.CHATGPT_RELEASE_DATE, "ChatGPT", show_label=axis is axes.flat[0])
        axis.set_title(f"{sector_name} ({exposure_group} exposure)", loc="left")
    for axis in axes[:, 0]:
        axis.set_ylabel(POSTINGS_AXIS_LABEL)
    legend_handles = [
        Line2D([0], [0], color=EXPOSURE_COLORS["high"], label="Actual (high exposure)"),
        Line2D([0], [0], color=EXPOSURE_COLORS["low"], label="Actual (low exposure)"),
        Line2D([0], [0], color=PREDICTED_COLOR, linestyle="--", label="Predicted without ChatGPT (Ridge, rates only)"),
        Line2D([0], [0], color=GRID_COLOR, linewidth=8, label="First year after ChatGPT (gap measured here)"),
    ]
    figure.legend(handles=legend_handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    figure.suptitle("4. Actual vs. predicted postings for key sectors", x=0.01, ha="left", y=1.08, fontweight="bold")
    figure.tight_layout()
    save_chart(figure, "chart4_actual_vs_predicted.png")


def chart_sector_ranking(direct_results):
    ranked = direct_results.sort_values("change_beyond_placebo")
    figure, axis = plt.subplots(figsize=(8, 12))
    sns.barplot(data=ranked, y="sector", x="change_beyond_placebo", hue="exposure", hue_order=["high", "middle", "low"],
                palette=EXPOSURE_COLORS, dodge=False, saturation=1, ax=axis, edgecolor="white", linewidth=0.5)
    axis.axvline(0, color=AXIS_COLOR, linewidth=1)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Change after ChatGPT minus change after placebo date (percentage points, 26 weeks)")
    axis.set_ylabel("")
    axis.set_title("5. Sectors ranked by change beyond pre-existing trend (placebo-adjusted)", loc="left")
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles, [f"{label.capitalize()} AI exposure" for label in labels], loc="lower left")
    save_chart(figure, "chart5_sector_ranking.png")


def chart_pca_clusters(clusters):
    clusters = clusters.copy()
    clusters["Cluster"] = "Cluster " + (clusters["cluster"] + 1).astype(str)
    clusters["Exposure"] = clusters["exposure"].str.capitalize() + " exposure"
    cluster_names = sorted(clusters["Cluster"].unique())
    figure, axis = plt.subplots(figsize=(10, 7))
    sns.scatterplot(data=clusters, x="pc1", y="pc2", hue="Cluster", hue_order=cluster_names,
                    palette=dict(zip(cluster_names, CLUSTER_COLORS)), style="Exposure",
                    style_order=["High exposure", "Middle exposure", "Low exposure"],
                    markers={"High exposure": "o", "Middle exposure": "s", "Low exposure": "^"},
                    s=90, edgecolor="white", linewidth=1, ax=axis)
    for _, sector_row in clusters[clusters["sector"].isin(LABELED_SCATTER_SECTORS)].iterrows():
        axis.annotate(sector_row["sector"], xy=(sector_row["pc1"], sector_row["pc2"]),
                      xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT_COLOR)
    axis.set_xlabel("Principal component 1")
    axis.set_ylabel("Principal component 2")
    axis.set_title("6. Sectors by posting pattern (PCA), colored by K-Means cluster", loc="left")
    axis.legend(loc="best")
    save_chart(figure, "chart6_pca_clusters.png")


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_chart_style()

    weekly_postings = pd.read_csv(config.WEEKLY_POSTINGS_FILE, parse_dates=["date"])
    weekly_ai_share = pd.read_csv(config.WEEKLY_AI_SHARE_FILE, parse_dates=["date"])
    predictions = pd.read_csv(config.OUTPUTS_DIR / "counterfactual_predictions.csv", parse_dates=["date"])
    direct_results = pd.read_csv(config.OUTPUTS_DIR / "direct_comparison.csv")
    clusters = pd.read_csv(config.OUTPUTS_DIR / "clusters.csv")

    chart_postings_over_time(weekly_postings)
    chart_high_vs_low(weekly_postings)
    chart_ai_mentions(weekly_ai_share)
    chart_actual_vs_predicted(weekly_postings, predictions)
    chart_sector_ranking(direct_results)
    chart_pca_clusters(clusters)


if __name__ == "__main__":
    main()
