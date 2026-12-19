"""Calculate training statistics and export exploratory charts."""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import json
import pandas as pd
from matplotlib.ticker import PercentFormatter
from pathlib import Path
from settings import OUTPUT_DIR, PROCESSED_DIR, TARGET_COLUMN
from src.data_preparation import CATEGORICAL_COLUMNS, load_raw_splits, sha256, write_json


matplotlib.use("Agg")

NAVY = "#17324D"
TEAL = "#138A83"
GRAY = "#A7B4C3"
AMBER = "#C47B22"
MONTHS = [
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
]


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.titleweight": "bold",
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CAD2DC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": "#E7ECF1",
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def wilson_interval(yes, n, z=1.959963984540054):
    """Calculate Wilson intervals for binomial proportions."""
    yes, n = np.asarray(yes, dtype=float), np.asarray(n, dtype=float)
    p = np.divide(yes, n, out=np.full_like(yes, np.nan), where=n > 0)
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return np.maximum(0, center - half), np.minimum(1, center + half)


def finish(fig, folder, stem, title, subtitle, n):
    fig.suptitle(title, x=0.03, y=0.985, ha="left", fontsize=17, color=NAVY, fontweight="bold")
    fig.text(0.03, 0.925, subtitle, ha="left", fontsize=10, color="#50647A")
    fig.text(
        0.03,
        0.018,
        f"UCI bank-full.csv | TRAIN ONLY | n = {n:,} | seed 42 | descriptive associations",
        ha="left",
        fontsize=8,
        color="#617286",
    )
    grouped = len(fig.axes) == 2 and fig.get_figwidth() == 12 and fig.get_figheight() == 6.5
    fig.subplots_adjust(
        top=0.83,
        bottom=0.14,
        left=0.19 if grouped else 0.09,
        right=0.97,
        wspace=0.18 if grouped else 0.34,
        hspace=0.48,
    )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{stem}.png", dpi=200)
    fig.savefig(folder / f"{stem}.svg")
    plt.close(fig)


def grouped_rate_chart(table, folder, stem, title, n, baseline, subtitle=None):
    """Plot group counts and subscription rates with 95% Wilson intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), gridspec_kw={"width_ratios": [1, 1.2]})
    y = np.arange(len(table))
    labels = table["group"].astype(str).tolist()
    axes[0].barh(y, table["n"], color=GRAY, height=0.65)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Contact records (denominator)")
    axes[0].set_xlim(0, max(table["n"]) * 1.28)
    for i, row in table.reset_index(drop=True).iterrows():
        axes[0].text(
            row["n"] + max(table["n"]) * 0.02,
            i,
            f"{int(row['n']):,}",
            va="center",
            fontsize=9,
        )
    low = table["rate"] - table["ci_low"]
    high = table["ci_high"] - table["rate"]
    axes[1].errorbar(
        table["rate"],
        y,
        xerr=np.vstack([low, high]),
        fmt="o",
        color=TEAL,
        ecolor=TEAL,
        capsize=3,
        markersize=6,
    )
    axes[1].set_yticks(y, [""] * len(y))
    axes[1].invert_yaxis()
    axes[1].axvline(baseline, color=AMBER, ls="--", lw=1.3, label=f"Train overall {baseline:.1%}")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xlabel("Subscription rate (yes / group n)")
    xmax = min(1, max(float(table.ci_high.max()) * 1.28, baseline * 1.6))
    axes[1].set_xlim(0, xmax)
    for i, row in table.reset_index(drop=True).iterrows():
        axes[1].text(
            min(row.ci_high + xmax * 0.025, xmax * 0.89),
            i,
            f"{row.rate:.1%}",
            va="center",
            fontsize=9,
        )
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="lower right",
        bbox_to_anchor=(0.97, 0.045),
        fontsize=8,
        frameon=False,
    )
    for ax in axes:
        ax.grid(axis="x", alpha=0.6)
        ax.set_axisbelow(True)
    finish(
        fig,
        folder,
        stem,
        title,
        subtitle
        or "Dots show observed rates; whiskers show descriptive 95% Wilson intervals. Small groups are less certain.",
        n,
    )


def group_summary(df, groups, order=None):
    """Calculate subscription rates and Wilson intervals using each group size as the denominator."""
    tmp = pd.DataFrame(
        {"group": groups, "positive": df[TARGET_COLUMN].eq("yes").astype(int)},
        index=df.index,
    )
    table = tmp.groupby("group", observed=True, sort=False)["positive"].agg(n="size", yes="sum")
    if order is not None:
        table = table.reindex([g for g in order if g in table.index])
    table["no"] = table.n - table.yes
    table["rate"] = table.yes / table.n
    table["ci_low"], table["ci_high"] = wilson_interval(table.yes, table.n)
    return table.reset_index()


def run_eda():
    """Write training-only exploratory figures, tables, and summary statistics."""
    apply_style()
    df, _unused_holdout = load_raw_splits()
    del _unused_holdout
    out = Path(OUTPUT_DIR) / "eda"
    tables = out / "tables"
    figures = out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    n = len(df)
    baseline = float(df.y.eq("yes").mean())
    summaries = {}

    def save_group(key, groups, title, order=None, subtitle=None):
        table = group_summary(df, groups, order)
        table.to_csv(tables / f"{key}.csv", index=False)
        grouped_rate_chart(table, figures, key, title, n, baseline, subtitle)
        summaries[key] = table.to_dict(orient="records")
        return table

    target = group_summary(df, df.y, ["no", "yes"])
    # Use the full training size as the denominator for class prevalence.
    target = pd.DataFrame(
        {
            "label": ["no", "yes"],
            "n": [int(df.y.eq("no").sum()), int(df.y.eq("yes").sum())],
        }
    )
    target["proportion"] = target.n / n
    target.to_csv(tables / "01_target_distribution.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].bar(target.label, target.n, color=[GRAY, TEAL], width=0.55)
    for i, row in target.iterrows():
        axes[0].text(
            i,
            row.n + n * 0.018,
            f"{row.n:,}\n{row.proportion:.2%}",
            ha="center",
            fontsize=11,
        )
    axes[0].set_ylim(0, n * 1.05)
    axes[0].set_ylabel("Contact records")
    axes[1].axis("off")
    axes[1].text(0, 0.85, f"{baseline:.2%}", fontsize=38, color=TEAL, fontweight="bold")
    axes[1].text(0, 0.70, "of training records subscribed", fontsize=12)
    axes[1].text(
        0,
        0.55,
        f"Always predicting 'no': {1 - baseline:.2%} accuracy\nbut 0% positive recall and 0 positive F1.\n\nCompare precision, recall, F1 and PR-AUC;\nkeep the holdout prevalence unchanged.",
        fontsize=11,
        linespacing=1.65,
        va="top",
    )
    finish(
        fig,
        figures,
        "01_target_distribution",
        "Most contacts do not convert",
        "Class imbalance makes accuracy alone an incomplete performance measure.",
        n,
    )

    ages = pd.cut(
        df.age,
        bins=[0, 29, 39, 49, 59, 69, 120],
        labels=["<30", "30-39", "40-49", "50-59", "60-69", "70+"],
    )
    age_table = save_group(
        "02_age_group",
        ages,
        "Age groups differ in observed response",
        order=list(ages.cat.categories),
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.hist(
        [df.loc[df.y.eq("no"), "age"], df.loc[df.y.eq("yes"), "age"]],
        bins=np.arange(15, 101, 5),
        stacked=True,
        color=[GRAY, TEAL],
        label=["no", "yes"],
        edgecolor="white",
    )
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Contact records")
    ax.legend(frameon=False)
    finish(
        fig,
        figures,
        "03_age_distribution",
        "Who was contacted?",
        "Five-year bins; stacked counts retain the true class proportions.",
        n,
    )

    save_group(
        "04_job",
        df.job,
        "Occupation: volume and response differ",
        order=sorted(df.job.unique()),
    )
    save_group(
        "05_education",
        df.education,
        "Education groups have different response rates",
        order=["primary", "secondary", "tertiary", "unknown"],
    )
    save_group(
        "06_month",
        df.month,
        "Response varies across contact months",
        order=MONTHS,
        subtitle="Calendar order; pooled observations across years. Differences may reflect client mix and campaign conditions.",
    )
    balance = pd.cut(
        df.balance,
        bins=[-np.inf, -1, 0, 500, 2000, np.inf],
        labels=["Negative", "Zero", "EUR 1-500", "EUR 501-2,000", "Above EUR 2,000"],
    )
    save_group(
        "07_balance",
        balance,
        "Account balance and subscription response",
        order=list(balance.cat.categories),
    )
    campaigns = pd.cut(
        df.campaign,
        bins=[0, 1, 2, 4, 9, np.inf],
        labels=["1", "2", "3-4", "5-9", "10+"],
    )
    save_group(
        "08_campaign",
        campaigns,
        "Contact intensity is associated with response",
        order=list(campaigns.cat.categories),
        subtitle="Campaign includes the current recorded contact. Association does not establish an optimal number of calls.",
    )
    save_group(
        "09_previous_outcome",
        df.poutcome,
        "Past campaign success marks a distinct group",
        order=["unknown", "failure", "other", "success"],
        subtitle="Unknown often coincides with no prior contact; do not treat it as a random blank or as failure.",
    )
    save_group(
        "10_contact",
        df.contact,
        "Contact channel is associated with response",
        order=["cellular", "telephone", "unknown"],
    )
    # Preserve unknown in all categorical exports, including those without a main figure.
    for col in ["housing", "loan", "marital", "default"]:
        table = group_summary(df, df[col], sorted(df[col].unique()))
        table.to_csv(tables / f"additional_{col}.csv", index=False)
        summaries[f"additional_{col}"] = table.to_dict(orient="records")

    unknown = pd.DataFrame(
        {
            "field": CATEGORICAL_COLUMNS,
            "unknown_n": [int(df[c].eq("unknown").sum()) for c in CATEGORICAL_COLUMNS],
            "blank_or_null_n": [int(df[c].isna().sum()) for c in CATEGORICAL_COLUMNS],
        }
    )
    unknown["unknown_rate"] = unknown.unknown_n / n
    unknown.to_csv(tables / "11_unknown_categories.csv", index=False)
    show = unknown.loc[unknown.unknown_n.gt(0)].sort_values("unknown_rate")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.barh(show.field, show.unknown_rate, color=TEAL)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"{x:.0%}"))
    for i, row in enumerate(show.itertuples()):
        ax.text(
            row.unknown_rate + 0.015,
            i,
            f"{row.unknown_n:,} / {n:,} ({row.unknown_rate:.1%})",
            va="center",
        )
    ax.set_xlabel("Share explicitly recorded as unknown")
    finish(
        fig,
        figures,
        "11_unknown_categories",
        "Unknown is information worth retaining",
        "No raw blank cells; explicit unknown has a different meaning and is kept during encoding.",
        n,
    )

    numeric = df[["age", "balance", "day", "campaign", "pdays", "previous"]].copy()
    numeric.loc[numeric.pdays.eq(-1), "pdays"] = np.nan
    corr = numeric.corr(method="spearman")
    corr.to_csv(tables / "12_spearman_correlation.csv")
    pair_n = numeric.notna().astype(int).T.dot(numeric.notna().astype(int))
    pair_n.to_csv(tables / "12_correlation_pair_n.csv")
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="BrBG")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(
                j,
                i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if abs(corr.iloc[i, j]) > 0.6 else NAVY,
            )
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04, label="Spearman rank correlation")
    finish(
        fig,
        figures,
        "12_spearman_correlation",
        "Numeric predictors: rank associations",
        "pdays=-1 excluded from elapsed-day correlations; pdays pairs use only previously contacted records.",
        n,
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.ravel(), ["balance", "campaign", "previous", "pdays"]):
        vals = numeric[col].dropna()
        if col == "balance":
            edges = np.unique(
                np.r_[
                    -10000,
                    -5000,
                    -2000,
                    -1000,
                    -500,
                    -100,
                    0,
                    100,
                    500,
                    1000,
                    2000,
                    5000,
                    10000,
                    20000,
                    50000,
                    100000,
                    150000,
                ]
            )
            ax.hist(vals, bins=edges, color=TEAL, edgecolor="white")
            ax.set_xscale("symlog", linthresh=500)
            ax.set_xticks(
                [-10000, -1000, 0, 1000, 10000, 100000],
                ["-10k", "-1k", "0", "1k", "10k", "100k"],
            )
        else:
            ax.hist(vals, bins=40, color=TEAL, edgecolor="white")
            ax.set_yscale("log")
        ax.set_title(col)
        ax.set_xlabel(
            "EUR; symmetric-log x axis"
            if col == "balance"
            else "Days (prior contacts only)"
            if col == "pdays"
            else "Contact count"
        )
        ax.set_ylabel("Records" if col == "balance" else "Records (log scale)")
    finish(
        fig,
        figures,
        "13_numeric_tails",
        "Long tails are retained, not deleted",
        "Axis transforms improve visibility only. No clipping or logarithmic feature transformation is imposed on model inputs.",
        n,
    )
    numeric.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T.to_csv(
        tables / "13_numeric_summary.csv"
    )
    outliers = []
    for col in numeric:
        s = numeric[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outliers.append(
            {
                "field": col,
                "nonmissing_n": len(s),
                "iqr_low": lo,
                "iqr_high": hi,
                "outside_iqr_n": int(((s < lo) | (s > hi)).sum()),
                "action": "flag only; retain",
            }
        )
    pd.DataFrame(outliers).to_csv(tables / "13_outlier_audit.csv", index=False)

    duration = pd.cut(
        df.duration,
        bins=[-1, 60, 180, 300, 600, np.inf],
        labels=[
            "0-60 sec",
            "61-180 sec",
            "181-300 sec",
            "301-600 sec",
            "Above 600 sec",
        ],
    )
    save_group(
        "14_duration_EXCLUDED",
        duration,
        "Post-call diagnostic: duration is excluded",
        order=list(duration.cat.categories),
        subtitle="EXCLUDED FROM ALL MODEL INPUTS: the completed call duration is unavailable at the pre-call prediction time.",
    )
    # Group records by source row order as a diagnostic for changes in response rates.
    metadata = json.loads((Path(PROCESSED_DIR) / "metadata.json").read_text(encoding="utf-8"))
    blocks = pd.cut(
        df.index,
        bins=np.linspace(0, metadata["raw_rows"], 11),
        labels=[f"Block {i}" for i in range(1, 11)],
    )
    save_group(
        "15_source_order",
        pd.Series(blocks, index=df.index),
        "Response changes along source-file order",
        order=list(blocks.categories),
        subtitle="Ten equal raw-row intervals; TRAIN records only. Source order is a diagnostic, not a complete timestamp.",
    )
    findings = {
        "scope": "training only",
        "n": n,
        "yes": int(df.y.eq("yes").sum()),
        "no": int(df.y.eq("no").sum()),
        "positive_rate": baseline,
        "majority_to_minority_ratio": (1 - baseline) / baseline,
        "always_no_baseline": {
            "accuracy": 1 - baseline,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "pr_auc_reference": baseline,
        },
        "age": {
            "min": int(df.age.min()),
            "max": int(df.age.max()),
            "median": float(df.age.median()),
        },
        "balance": {
            "median": float(df.balance.median()),
            "mean": float(df.balance.mean()),
            "min": int(df.balance.min()),
            "max": int(df.balance.max()),
            "negative_n": int(df.balance.lt(0).sum()),
        },
        "no_previous_contact_n": int(df.pdays.eq(-1).sum()),
        "figures": 15,
        "train_file_sha256": metadata["artifact_sha256"]["train.csv"],
        "group_tables": summaries,
        "cautions": [
            "Associations do not show causation.",
            "Wilson intervals are descriptive; repeated clients are unidentified.",
            "Month and source-order effects may confound client mix with time.",
            "No model performance is claimed by EDA.",
            "Duration is post-call and is excluded.",
            "Legacy version has balance, not macroeconomic indicators.",
        ],
    }
    write_json(out / "findings.json", findings)
    return findings


if __name__ == "__main__":
    result = run_eda()
    print(
        f"EDA complete: n={result['n']}, yes={result['positive_rate']:.4%}, figures={result['figures']}"
    )
