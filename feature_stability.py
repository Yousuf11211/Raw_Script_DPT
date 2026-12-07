
"""Create Chapter 4 Table 4.9, Figure 4.5, and feature-stability discussion.

Run:
    python finalize_feature_stability.py

Inputs:
    outputs/Model_XGBoost/retrained_created_80_20/
        features.json
        binary_xgboost.json
        multiclass_xgboost.json

    Historical_Only/*.csv
        Historical-only NTLFlowLyzer CSVs (NOT mixed Beningtest files)

    Final_Test_Data/Final_*.csv
        Five independently collected laboratory captures

Only traffic categories present in BOTH sources are compared.
Each matching category receives equal weight so abundant categories
such as PortScan cannot dominate the distribution comparisons.

The original models and source CSVs are not modified.
"""

from pathlib import Path
from collections import Counter
import json
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import xgboost as xgb


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    ROOT / "outputs" / "Model_XGBoost"
    / "retrained_created_80_20"
)

HIST_DIR = ROOT / "IDS2018"

LAB_DIR = ROOT / "Final_Test_Data"

OUT = LAB_DIR / "Final_Feature_Stability"

FLAG = "delta_start_incomplete_handshake"

SEED = 42
CHUNK_ROWS = 40000
MAX_ROWS_PER_CLASS = 20000

FINAL_FILES = {
    "Final_benign.csv": "Benign",
    "Final_ssh_bruteforce.csv": "Brute_Force_SSH",
    "Final_slowloris.csv": "DoS_Slowloris",
    "Final_syn_flood.csv": "DoS_SYN_Flood",
    "Final_portscan.csv": "PortScan",
}

CATEGORIES = list(dict.fromkeys(FINAL_FILES.values()))


# ============================================================
# NORMALIZE HISTORICAL AND LABORATORY LABELS
# ============================================================

def canonical_label(value):

    s = re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )

    if s in ("benign", "normal", "0"):
        return "Benign"

    if s in (
        "bruteforcessh",
        "sshbruteforce",
        "sshbruteforceattack",
        "sshbruteforcing",
        "bruteforcesshattack",
    ):
        return "Brute_Force_SSH"

    if "slowloris" in s:
        return "DoS_Slowloris"

    if s in (
        "dossynflood",
        "synflood",
        "tcpsynflood",
    ):
        return "DoS_SYN_Flood"

    if s in (
        "portscan",
        "portscanning",
        "portscans",
    ):
        return "PortScan"

    return None


# ============================================================
# LOAD SAVED XGBOOST MODELS AND TRAINING FEATURES
# ============================================================

def load_models():

    features = json.loads(
        (MODEL_DIR / "features.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        not isinstance(features, list)
        or len(features) != 120
        or len(set(features)) != 120
    ):
        raise ValueError(
            "features.json must contain exactly "
            "120 unique training features."
        )

    models = {}

    model_files = [
        ("Binary", "binary_xgboost.json"),
        ("Multiclass", "multiclass_xgboost.json"),
    ]

    for stage, name in model_files:

        model = xgb.Booster()

        model.load_model(
            str(MODEL_DIR / name)
        )

        if model.num_features() != len(features):
            raise ValueError(
                f"{stage} feature count does not "
                "match features.json."
            )

        if (
            model.feature_names is not None
            and model.feature_names != features
        ):
            raise ValueError(
                f"{stage} feature order does not "
                "match features.json."
            )

        models[stage] = model

    return features, models


# ============================================================
# EXTRACT XGBOOST GAIN FEATURE IMPORTANCE
# ============================================================

def gain_shares(model, features):

    results = {
        feature: 0.0
        for feature in features
    }

    raw = model.get_score(
        importance_type="gain"
    )

    for key, value in raw.items():

        if key in results:
            feature = key

        elif (
            re.fullmatch(r"f\d+", key)
            and int(key[1:]) < len(features)
        ):
            feature = features[int(key[1:])]

        else:
            raise ValueError(
                f"Unrecognized model feature: {key}"
            )

        results[feature] += float(value)

    total = sum(results.values())

    if total <= 0:
        raise ValueError(
            "No positive gain importance found."
        )

    return {
        feature: 100.0 * value / total
        for feature, value in results.items()
    }


# ============================================================
# SELECT AND PLOT TOP FIVE FEATURES
# ============================================================

def top_features(features, models):

    binary = gain_shares(
        models["Binary"],
        features
    )

    multiclass = gain_shares(
        models["Multiclass"],
        features
    )

    rows = []

    for feature in features:

        rows.append({
            "feature": feature,

            "binary_gain_share_pct":
                binary[feature],

            "multiclass_gain_share_pct":
                multiclass[feature],

            "mean_gain_share_pct":
                (
                    binary[feature]
                    + multiclass[feature]
                ) / 2.0,
        })

    ranking = (
        pd.DataFrame(rows)
        .sort_values(
            "mean_gain_share_pct",
            ascending=False,
            kind="stable"
        )
    )

    ranking.to_csv(
        OUT / "all_120_gain_importance.csv",
        index=False
    )

    top = ranking.head(5).copy()

    top.to_csv(
        OUT / "top_5_gain_importance.csv",
        index=False
    )

    # Create image.
    fig, ax = plt.subplots(
        figsize=(12, 5.5)
    )

    y = np.arange(5)

    ax.barh(
        y - 0.18,
        top["binary_gain_share_pct"],
        height=0.34,
        label="Stage 1 - Binary"
    )

    ax.barh(
        y + 0.18,
        top["multiclass_gain_share_pct"],
        height=0.34,
        label="Stage 2 - Multiclass"
    )

    ax.set_yticks(
        y,
        top["feature"]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Share of total model gain (%)"
    )

    ax.set_title(
        "Top Five Features Across Both XGBoost Stages"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / "Top_5_Feature_Importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 65)
    print("TOP FIVE FEATURES")
    print("=" * 65)

    print(
        top.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    return top["feature"].tolist()


# ============================================================
# READ AND NORMALIZE CSV HEADERS
# ============================================================

def csv_header(path):

    headers = pd.read_csv(
        path,
        nrows=0
    ).columns.tolist()

    names = [
        str(h).strip().lower()
        for h in headers
    ]

    if len(set(names)) != len(names):
        raise ValueError(
            f"{path.name}: duplicate normalized columns."
        )

    return dict(zip(names, headers))


# ============================================================
# PREPROCESS MODEL FEATURES
# ============================================================

def numeric_features(chunk, chosen):

    chunk.columns = [
        str(c).strip().lower()
        for c in chunk.columns
    ]

    incomplete = None

    if "delta_start" in chunk.columns:

        incomplete = (
            chunk["delta_start"]
            .astype("string")
            .str.strip()
            .str.casefold()
            .eq("not a complete handshake")
            .fillna(False)
        )

    output = {}

    for feature in chosen:

        # Construct handshake column if absent.
        if feature == FLAG and feature not in chunk:

            if incomplete is None:
                raise ValueError(
                    "Missing handshake flag and delta_start."
                )

            output[feature] = (
                incomplete.astype("float32")
            )

            continue

        values = chunk[feature]

        if feature == FLAG:

            values = pd.to_numeric(
                values,
                errors="coerce"
            )

            if (
                values.isna().any()
                or not values.isin([0, 1]).all()
            ):
                raise ValueError(
                    "Invalid existing handshake flag."
                )

            if (
                incomplete is not None
                and (incomplete & values.ne(1)).any()
            ):
                raise ValueError(
                    "Handshake marker contradicts flag."
                )

        elif (
            feature == "delta_start"
            and incomplete is not None
        ):
            values = values.mask(incomplete)

        output[feature] = pd.to_numeric(
            values,
            errors="coerce"
        )

    result = pd.DataFrame(
        output,
        columns=chosen
    )

    # Match XGBoost training/inference preprocessing.
    result = (
        result.replace([np.inf, -np.inf], 0)
        .astype("float32")
    )

    return result


# ============================================================
# SAMPLE CSV RECORDS BY TRAFFIC CATEGORY
# ============================================================

def sample_source(
    paths,
    chosen,
    source_name,
    final_file_labels=None
):

    rng = np.random.default_rng(
        SEED if final_file_labels is None else SEED + 1
    )

    samples = {
        c: pd.DataFrame()
        for c in CATEGORIES
    }

    counts = Counter()
    manifest = []

    for path in paths:

        lookup = csv_header(path)

        needed = (
            {"label"}
            | {f for f in chosen if f in lookup}
        )

        missing = [
            f for f in chosen
            if f != FLAG and f not in lookup
        ]

        if (
            FLAG in chosen
            and FLAG not in lookup
            and "delta_start" not in lookup
        ):
            missing.append(
                "delta_start (for handshake flag)"
            )

        if missing or "label" not in lookup:
            raise ValueError(
                f"{path.name}: missing required columns: "
                f"{missing}. Use matching historical-only "
                "NTLFlowLyzer CSVs."
            )

        if FLAG in chosen and FLAG not in lookup:
            needed.add("delta_start")

        usecols = [
            lookup[name]
            for name in needed
        ]

        file_counts = Counter()

        reader = pd.read_csv(
            path,
            usecols=usecols,
            chunksize=CHUNK_ROWS,
            low_memory=False
        )

        for raw in reader:

            raw.columns = [
                str(c).strip().lower()
                for c in raw.columns
            ]

            normalized = raw["label"].map(
                canonical_label
            )

            # Check final-test labels against filenames.
            if final_file_labels is not None:

                expected = final_file_labels[path.name]

                bad = (
                    normalized.ne(expected)
                    .fillna(True)
                )

                if bad.any():

                    found = (
                        raw.loc[bad, "label"]
                        .value_counts()
                        .head()
                        .to_dict()
                    )

                    raise ValueError(
                        f"{path.name}: expected {expected}; "
                        f"found invalid labels: {found}"
                    )

            for cls in CATEGORIES:

                mask = (
                    normalized.eq(cls)
                    .fillna(False)
                    .to_numpy(dtype=bool)
                )

                n = int(mask.sum())

                if n == 0:
                    continue

                counts[cls] += n
                file_counts[cls] += n

                subset = (
                    raw.loc[mask]
                    .reset_index(drop=True)
                )

                cleaned = numeric_features(
                    subset,
                    chosen
                )

                cleaned["__random"] = rng.random(n)

                existing = samples[cls]

                if existing.empty:

                    combined = cleaned

                else:

                    combined = pd.concat(
                        [existing, cleaned],
                        ignore_index=True
                    )

                # Keep a uniform random-priority sample.
                if len(combined) > MAX_ROWS_PER_CLASS:

                    combined = combined.nsmallest(
                        MAX_ROWS_PER_CLASS,
                        "__random"
                    )

                samples[cls] = (
                    combined.reset_index(drop=True)
                )

        manifest.append({
            "source": str(path),
            "category_counts": dict(file_counts)
        })

        print(
            f"  {path.name}: "
            + (
                ", ".join(
                    f"{k}={v:,}"
                    for k, v in file_counts.items()
                )
                or "no matching labels"
            )
        )

    for cls in CATEGORIES:

        if not samples[cls].empty:

            samples[cls] = (
                samples[cls]
                .drop(columns="__random")
                .reset_index(drop=True)
            )

    print(
        f"\n{source_name} recognized flows:",
        dict(counts)
    )

    return samples, counts, manifest


# ============================================================
# CLASS-BALANCED VALUES AND WEIGHTS
# ============================================================

def values_and_weights(
    data_by_class,
    feature,
    shared
):

    valid_classes = [
        cls for cls in shared
        if (
            not data_by_class[cls].empty
            and data_by_class[cls][feature].notna().any()
        )
    ]

    if not valid_classes:

        return (
            np.array([]),
            np.array([])
        )

    x_parts = []
    weight_parts = []

    for cls in valid_classes:

        x = (
            data_by_class[cls][feature]
            .dropna()
            .to_numpy(dtype="float64")
        )

        x_parts.append(x)

        # Give each category equal total weight.
        weight_parts.append(
            np.full(
                len(x),
                1 / (len(valid_classes) * len(x))
            )
        )

    return (
        np.concatenate(x_parts),
        np.concatenate(weight_parts)
    )


# ============================================================
# WEIGHTED STATISTICAL UTILITIES
# ============================================================

def weighted_quantile(values, weights, q):

    idx = np.argsort(values)

    x = values[idx]
    w = weights[idx]

    cum = np.cumsum(w) / w.sum()

    position = min(
        np.searchsorted(
            cum,
            q,
            side="left"
        ),
        len(x) - 1
    )

    return float(x[position])


def ecdf(values, weights):

    idx = np.argsort(values)

    sorted_x = values[idx]
    sorted_w = weights[idx]

    unique_x, first = np.unique(
        sorted_x,
        return_index=True
    )

    totals = np.add.reduceat(
        sorted_w,
        first
    )

    cumulative = (
        np.cumsum(totals)
        / totals.sum()
    )

    return unique_x, cumulative


def weighted_ks(xa, wa, xb, wb):

    xa, ya = ecdf(xa, wa)
    xb, yb = ecdf(xb, wb)

    points = np.union1d(xa, xb)

    ia = (
        np.searchsorted(
            xa,
            points,
            side="right"
        ) - 1
    )

    ib = (
        np.searchsorted(
            xb,
            points,
            side="right"
        ) - 1
    )

    ca = np.where(
        ia < 0,
        0,
        ya[np.maximum(ia, 0)]
    )

    cb = np.where(
        ib < 0,
        0,
        yb[np.maximum(ib, 0)]
    )

    return float(
        np.max(np.abs(ca - cb))
    )


def balanced_missing_pct(
    dataset,
    feature,
    shared
):

    return float(
        np.mean([
            dataset[c][feature].isna().mean() * 100
            for c in shared
        ])
    )


# ============================================================
# GENERATE TABLE 4.9 AND FIGURE 4.5
# ============================================================

def analyze(
    historical,
    lab,
    shared,
    top
):

    rows = []
    by_category = []

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 13)
    )

    for i, feature in enumerate(top):

        ax = axes.flat[i]

        # Use classes that contain numeric values
        # in BOTH datasets for this feature.
        used = [
            c for c in shared
            if (
                historical[c][feature].notna().any()
                and lab[c][feature].notna().any()
            )
        ]

        missing_hist = balanced_missing_pct(
            historical,
            feature,
            shared
        )

        missing_lab = balanced_missing_pct(
            lab,
            feature,
            shared
        )

        if not used:

            rows.append({
                "feature": feature,
                "matched_classes": "none",
                "historical_median": np.nan,
                "historical_q1": np.nan,
                "historical_q3": np.nan,
                "lab_median": np.nan,
                "lab_q1": np.nan,
                "lab_q3": np.nan,
                "balanced_KS": np.nan,
                "historical_missing_pct_class_balanced":
                    missing_hist,
                "lab_missing_pct_class_balanced":
                    missing_lab,
            })

            ax.text(
                0.5,
                0.5,
                "No mutually nonmissing observations",
                ha="center",
                va="center",
                transform=ax.transAxes
            )

            ax.set_title(feature)

            continue

        ah, wh = values_and_weights(
            historical,
            feature,
            used
        )

        al, wl = values_and_weights(
            lab,
            feature,
            used
        )

        ks = weighted_ks(
            ah, wh,
            al, wl
        )

        rows.append({
            "feature": feature,
            "matched_classes": ", ".join(used),

            "historical_median":
                weighted_quantile(ah, wh, 0.5),

            "historical_q1":
                weighted_quantile(ah, wh, 0.25),

            "historical_q3":
                weighted_quantile(ah, wh, 0.75),

            "lab_median":
                weighted_quantile(al, wl, 0.5),

            "lab_q1":
                weighted_quantile(al, wl, 0.25),

            "lab_q3":
                weighted_quantile(al, wl, 0.75),

            "balanced_KS": ks,

            "historical_missing_pct_class_balanced":
                missing_hist,

            "lab_missing_pct_class_balanced":
                missing_lab,
        })

        # ----------------------------------------------------
        # Draw class-balanced empirical distributions
        # ----------------------------------------------------

        for values, weights, label in [
            (ah, wh, "Historical-only"),
            (al, wl, "Independent laboratory")
        ]:

            xx, yy = ecdf(
                values,
                weights
            )

            ax.step(
                xx,
                yy,
                where="post",
                linewidth=1.7,
                label=label
            )

        ax.set_title(
            f"({chr(97+i)}) {feature} | KS={ks:.3f}",
            fontsize=10
        )

        ax.set_ylabel(
            "Class-balanced cumulative fraction"
        )

        ax.set_xlabel(
            "Feature value"
        )

        ax.set_ylim(
            0,
            1.02
        )

        # Zoom displayed range only.
        # Calculations use all nonmissing values.
        low = min(
            weighted_quantile(ah, wh, 0.005),
            weighted_quantile(al, wl, 0.005)
        )

        high = max(
            weighted_quantile(ah, wh, 0.995),
            weighted_quantile(al, wl, 0.995)
        )

        if (
            np.isfinite(low)
            and np.isfinite(high)
            and low < high
        ):
            ax.set_xlim(low, high)

        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

        # ----------------------------------------------------
        # Additional comparisons for each traffic category
        # ----------------------------------------------------

        for c in shared:

            h = (
                historical[c][feature]
                .dropna()
                .to_numpy(dtype="float64")
            )

            l = (
                lab[c][feature]
                .dropna()
                .to_numpy(dtype="float64")
            )

            if len(h) and len(l):

                ks_by_class = weighted_ks(
                    h,
                    np.ones(len(h)),
                    l,
                    np.ones(len(l))
                )

            else:
                ks_by_class = np.nan

            by_category.append({
                "feature": feature,
                "class": c,

                "historical_rows_sampled":
                    len(historical[c]),

                "lab_rows_sampled":
                    len(lab[c]),

                "historical_valid_values":
                    len(h),

                "lab_valid_values":
                    len(l),

                "historical_missing_pct":
                    float(
                        historical[c][feature]
                        .isna()
                        .mean() * 100
                    ),

                "lab_missing_pct":
                    float(
                        lab[c][feature]
                        .isna()
                        .mean() * 100
                    ),

                "historical_median":
                    float(np.median(h))
                    if len(h) else np.nan,

                "lab_median":
                    float(np.median(l))
                    if len(l) else np.nan,

                "class_KS":
                    ks_by_class,
            })

    # Hide sixth panel.
    axes.flat[5].axis("off")

    fig.suptitle(
        "Figure 4.5. Selected Network-Flow "
        "Feature Distributions: "
        "Historical vs. Independent Laboratory",
        fontsize=13
    )

    fig.text(
        0.5,
        0.012,

        "Only categories present in both sources; "
        "each contributes equally. "
        "X-axis displays the 0.5–99.5% quantile range.\n"
        "ECDFs and statistics use nonmissing values.",

        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.055, 1, 0.955]
    )

    fig.savefig(
        OUT / "Figure_4_5_Feature_Distributions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return (
        pd.DataFrame(rows),
        pd.DataFrame(by_category)
    )


# ============================================================
# SAVE THESIS TABLE AND WRITTEN RESULTS
# ============================================================

def write_results(
    table,
    detailed,
    shared,
    hist_counts,
    lab_counts
):

    table.to_csv(
        OUT / "Table_4_9_Distributions.csv",
        index=False
    )

    detailed.to_csv(
        OUT / "Per_Category_Feature_Comparison.csv",
        index=False
    )

    def fmt(value):

        return (
            f"{value:.4g}"
            if pd.notna(value)
            else "N/A"
        )

    # --------------------------------------------------------
    # Produce thesis-ready Markdown table
    # --------------------------------------------------------

    content = [
        "**Table 4.9. Comparison of Selected Network-Flow "
        "Feature Distributions Across Historical-Only and "
        "Independent Laboratory Data "
        "(Class-Balanced Shared Categories).**",

        "",

        "| Feature | Historical median [Q1, Q3] "
        "| Laboratory median [Q1, Q3] | Balanced KS |",

        "|---|---:|---:|---:|",
    ]

    for row in table.itertuples():

        content.append(
            f"| `{row.feature}` | "
            f"{fmt(row.historical_median)} "
            f"[{fmt(row.historical_q1)}, "
            f"{fmt(row.historical_q3)}] | "
            f"{fmt(row.lab_median)} "
            f"[{fmt(row.lab_q1)}, "
            f"{fmt(row.lab_q3)}] | "
            f"{fmt(row.balanced_KS)} |"
        )

    content += [
        "",

        "**Note.** Included shared categories: "
        + ", ".join(shared) + ". "
        "Each included category has equal total weight. "
        "Missing values are excluded from quantiles and "
        "the KS calculation. Missingness is reported "
        "in the accompanying CSV. "
        "These statistics describe only the categories "
        "shared by the two datasets, not the entire "
        "68,765-record final-test dataset.",

        "",

        "**Figure 4.5.** Distribution of Selected "
        "Network-Flow Features Across Historical "
        "and Laboratory Datasets.",
    ]

    (
        OUT / "Table_4_9_Thesis_Ready.md"
    ).write_text(
        "\n".join(content) + "\n",
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Generate written interpretation
    # --------------------------------------------------------

    ranked = (
        table.dropna(subset=["balanced_KS"])
        .sort_values(
            "balanced_KS",
            ascending=False
        )
    )

    lines = [
        "FEATURE DISTRIBUTION AND STABILITY ANALYSIS",
        "",

        "The five features were selected using the mean "
        "of separately normalized XGBoost gain importance "
        "for the saved binary and multiclass classifiers. "
        "Gain is not SHAP importance.",

        "",

        "Only traffic categories represented in both "
        "the historical-only source and the independent "
        "laboratory captures were compared: "
        + ", ".join(shared) + ".",

        "",

        "Each shared category was assigned equal "
        "weight in both sources to avoid allowing "
        "highly represented classes to dominate "
        "the aggregate feature distributions.",

        "",

        "TABLE 4.9 AND FIGURE 4.5 RESULTS:",
    ]

    for row in table.itertuples():

        lines.append(
            f"- {row.feature}: "
            f"historical median="
            f"{fmt(row.historical_median)}, "
            f"laboratory median="
            f"{fmt(row.lab_median)}, "
            f"class-balanced KS="
            f"{fmt(row.balanced_KS)}; "
            f"class-balanced missingness="
            f"{fmt(row.historical_missing_pct_class_balanced)}% "
            f"versus "
            f"{fmt(row.lab_missing_pct_class_balanced)}%."
        )

    if not ranked.empty:

        strongest = ranked.iloc[0]

        lines.append(
            "Largest observed class-balanced "
            "distribution difference: "
            f"{strongest['feature']}, "
            f"KS={strongest['balanced_KS']:.4f}."
        )

    excluded = [
        c for c in CATEGORIES
        if c not in shared
    ]

    lines += [
        "",
        "LIMITATIONS:",

        "- Laboratory classes without a matching "
        "historical class were excluded: "
        + (
            ", ".join(excluded)
            if excluded else "none"
        ) + ".",

        "- Missing-value prevalence can differ sharply. "
        "Review per-category valid observation counts.",

        "- SSH brute-force has only ten final-test "
        "flow records, limiting distribution estimates.",

        "- Features were processed as float32 using "
        "the same numerical handling as XGBoost.",

        "- These comparisons assess feature "
        "distribution shift, not changes in "
        "SHAP feature attributions or causal importance.",

        "- Differences in feature distributions do "
        "not necessarily indicate model failure.",

        "- Historical_Only must contain genuine "
        "historical records. File provenance cannot "
        "be established from folder names alone.",

        "- Historical samples were limited to "
        "20,000 randomly selected records per category.",

        "",
        "SOURCE CATEGORY COUNTS:",

        "Historical: " + str(dict(hist_counts)),

        "Laboratory: " + str(dict(lab_counts)),

        "",
        "See Table_4_9_Thesis_Ready.md and "
        "Figure_4_5_Feature_Distributions.png."
    ]

    (
        OUT / "Feature_Stability_Results.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print("=" * 65)
    print("FINAL FEATURE DISTRIBUTION AND STABILITY ANALYSIS")
    print("=" * 65)

    historical_files = (
        sorted(HIST_DIR.rglob("*.csv"))
        if HIST_DIR.exists()
        else []
    )

    if not historical_files:

        raise FileNotFoundError(
            f"No historical-only CSVs found in:\n"
            f"{HIST_DIR}\n\n"
            "Place historical-only NTLFlowLyzer CSVs "
            "there. Do not use mixed Beningtest masters."
        )

    lab_files = [
        LAB_DIR / filename
        for filename in FINAL_FILES
    ]

    missing_lab = [
        str(path)
        for path in lab_files
        if not path.is_file()
    ]

    if missing_lab:

        raise FileNotFoundError(
            "Missing final-test CSV files: "
            + str(missing_lab)
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load existing trained models
    # --------------------------------------------------------

    features, models = load_models()

    print(
        "\nLoaded saved XGBoost models."
        "\nExact model feature count:",
        len(features)
    )

    # --------------------------------------------------------
    # Determine top five model features
    # --------------------------------------------------------

    top = top_features(
        features,
        models
    )

    # --------------------------------------------------------
    # Load historical-only feature data
    # --------------------------------------------------------

    print("\nReading historical-only CSVs:")

    (
        historical,
        hist_counts,
        hist_manifest
    ) = sample_source(
        historical_files,
        top,
        "Historical"
    )

    # --------------------------------------------------------
    # Load final laboratory feature data
    # --------------------------------------------------------

    print("\nReading final laboratory CSVs:")

    (
        lab,
        lab_counts,
        lab_manifest
    ) = sample_source(
        lab_files,
        top,
        "Laboratory",
        FINAL_FILES
    )

    # --------------------------------------------------------
    # Select traffic classes common to both datasets
    # --------------------------------------------------------

    shared = [
        c for c in CATEGORIES
        if (
            hist_counts[c] > 0
            and lab_counts[c] > 0
        )
    ]

    print(
        "\nSHARED CATEGORIES:",
        ", ".join(shared) if shared else "None"
    )

    # Require Benign and at least one shared attack.
    if (
        len(shared) < 2
        or "Benign" not in shared
    ):

        raise ValueError(
            "At least Benign and one matching attack "
            "category must exist in Historical_Only. "
            f"Found: {shared}. "
            "Check the original historical labels."
        )

    # --------------------------------------------------------
    # Calculate Table 4.9 and Figure 4.5
    # --------------------------------------------------------

    table, detailed = analyze(
        historical,
        lab,
        shared,
        top
    )

    # --------------------------------------------------------
    # Write thesis table and analysis report
    # --------------------------------------------------------

    write_results(
        table,
        detailed,
        shared,
        hist_counts,
        lab_counts
    )

    # --------------------------------------------------------
    # Save source metadata
    # --------------------------------------------------------

    manifest = {
        "historical_sources": hist_manifest,

        "lab_sources": lab_manifest,

        "included_shared_categories": shared,

        "excluded_lab_categories": [
            c for c in CATEGORIES
            if c not in shared
        ],

        "historical_sampled_per_class": {
            c: len(historical[c])
            for c in CATEGORIES
        },

        "lab_sampled_per_class": {
            c: len(lab[c])
            for c in CATEGORIES
        },

        "source_warning":
            "Verify Historical_Only contains "
            "historical-only NTLFlowLyzer files."
    }

    (
        OUT / "Source_Manifest.json"
    ).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Print final results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TABLE 4.9 RESULTS")
    print("=" * 65)

    print(
        table[[
            "feature",
            "historical_median",
            "lab_median",
            "balanced_KS"
        ]].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETE")
    print("=" * 65)

    print("\nAll results saved to:")
    print(OUT)

    print("\nGenerated files:")
    print("1. Top_5_Feature_Importance.png")
    print("2. top_5_gain_importance.csv")
    print("3. all_120_gain_importance.csv")
    print("4. Table_4_9_Distributions.csv")
    print("5. Table_4_9_Thesis_Ready.md")
    print("6. Figure_4_5_Feature_Distributions.png")
    print("7. Per_Category_Feature_Comparison.csv")
    print("8. Feature_Stability_Results.txt")
    print("9. Source_Manifest.json")

    print(
        "\nOriginal models and CSVs were not modified."
    )


if __name__ == "__main__":
    main()
