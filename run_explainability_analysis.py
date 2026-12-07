
#!/usr/bin/env python3

"""
Comparative feature-distribution and SHAP analysis
for XGBoost intrusion detection experiments A-F.

No model retraining is performed.

Investigates:
    1. Historical versus laboratory feature distributions.
    2. Kolmogorov-Smirnov distribution statistics.
    3. Missing-value distribution differences.
    4. Comparative global SHAP feature importance.
    5. SHAP beeswarm plots.
    6. Local SHAP waterfall explanations.
    7. Binary gatekeeper error propagation.
    8. Corrected predictions after laboratory-data replacement.

Requires:
    run_four_experiments.py
    run_matched_experiments.py
"""

from __future__ import annotations

import json
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import shap
import xgboost as xgb

from scipy.stats import ks_2samp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import run_four_experiments as base

import run_matched_experiments as matched


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

EXP = ROOT / "Experiments"

MATCHED_EXP = ROOT / "Experiments_Matched"

OUTPUT = ROOT / "Explainability_Analysis"

SEED = 42

THREADS = 4

# Maximum historical observations per shared class
# for feature-distribution analysis.

HISTORICAL_SAMPLE_PER_CLASS = 5000

TOP_KS_FEATURES = 6

TOP_SHAP_FEATURES = 15

TOP_COMPARISON_FEATURES = 12

LOCAL_CASES_PER_CATEGORY = 2

BENIGN = "Benign"

SHARED_CLASSES = [
    "Benign",
    "Brute_Force_SSH",
    "DoS_Slowloris"
]

META = [
    "__label",
    "__source",
    "__file",
    "__row",
    "__hash"
]

COLORS = {
    "A": "#28629A",
    "B": "#28629A",
    "C": "#D18E32",
    "D": "#D18E32",
    "E": "#23876E",
    "F": "#23876E"
}

MODEL_FOLDERS = {

    "A_flat": "single_stage_model",

    "B_gate": "binary_gatekeeper",

    "B_attack": "multiclass_attack_model",

    "C_flat": "single_stage_model",

    "D_gate": "binary_gatekeeper",

    "D_attack": "multiclass_attack_model",

    "E_flat": "single_stage_model",

    "F_gate": "binary_gatekeeper",

    "F_attack": "multiclass_attack_model"
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def read_json(path):

    return json.loads(

        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def save_json(path, obj):

    base.dump(path, obj)


def safe_name(text):

    return re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(text)
    ).strip("_")


def experiment_folder(name):

    parent = (

        EXP

        if name in "ABCD"

        else MATCHED_EXP
    )

    return parent / f"Experiment {name}"


def save_figure(fig, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(

        path.with_suffix(".png"),

        dpi=300,

        bbox_inches="tight",

        facecolor="white"
    )

    fig.savefig(

        path.with_suffix(".svg"),

        bbox_inches="tight",

        facecolor="white"
    )

    plt.close(fig)


# ============================================================
# VERIFY FEATURE REPRESENTATION
# ============================================================

def load_features():

    features = read_json(
        EXP / "features_used.json"
    )

    require(
        len(features) == 120,
        "Expected 120 input features."
    )

    require(
        len(set(features)) == 120,
        "Duplicate feature names."
    )

    require(
        "delta_start_incomplete_handshake" in features,
        "Handshake feature missing."
    )

    for name in "ABCDEF":

        other = read_json(

            experiment_folder(name)
            / "features_used.json"
        )

        require(

            features == other,

            f"Feature ordering mismatch: {name}"
        )

    print(
        "\nVerified identical 120-feature ordering "
        "across Experiments A-F."
    )

    return features


# ============================================================
# LOAD AND VERIFY PREVIOUS TEST PREDICTIONS
# ============================================================

def load_predictions():

    predictions = {}

    reference = None

    for name in "ABCDEF":

        folder = experiment_folder(name)

        path = (
            folder
            / "all_final_test_predictions.csv"
        )

        require(
            path.is_file(),
            f"Prediction file missing: {path}"
        )

        df = pd.read_csv(

            path,

            dtype={
                "__hash": str
            }
        )

        df["__hash"] = df[
            "__hash"
        ].astype(np.uint64)

        require(

            len(df) == 68765,

            f"Unexpected test count in Experiment {name}."
        )

        require(

            df["actual_label"].equals(
                df["__label"]
            ),

            f"Ground-truth mismatch in Experiment {name}."
        )

        if reference is None:

            reference = df[META].copy()

        else:

            matched.compare_manifests(

                reference,

                df[META],

                f"Test manifest mismatch in Experiment {name}."
            )

        predictions[name] = (
            df.reset_index(drop=True)
        )

    require(

        not reference.duplicated(
            ["__file", "__row"]
        ).any(),

        "Duplicate test source-row identifiers."
    )

    expected_counts = {

        "Benign": 120,

        "Brute_Force_SSH": 10,

        "DoS_Slowloris": 98,

        "DoS_SYN_Flood": 3000,

        "PortScan": 65537
    }

    require(

        base.counts(reference["__label"])
        == expected_counts,

        "Unexpected final test class composition."
    )

    print(
        "\nOriginal test predictions verified "
        "for all six experiments."
    )

    return predictions, reference


# ============================================================
# SELECT DATA FOR DISTRIBUTION ANALYSIS
# ============================================================

def prepare_distribution_manifest():

    historical, laboratory = (
        matched.load_previous_manifests()
    )

    rng = np.random.default_rng(SEED)

    selected = []

    for label in SHARED_CLASSES:

        hist_class = historical.loc[

            historical["__label"] == label

        ].copy()

        lab_class = laboratory.loc[

            laboratory["__label"] == label

        ].copy()

        require(

            not hist_class.empty
            and not lab_class.empty,

            f"Missing training class: {label}"
        )

        n = min(

            HISTORICAL_SAMPLE_PER_CLASS,

            len(hist_class)
        )

        indices = rng.choice(

            hist_class.index.to_numpy(),

            size=n,

            replace=False
        )

        hist_selected = historical.loc[
            sorted(indices)
        ]

        # Retain all available selected laboratory
        # records for the shared traffic classes.

        selected.extend([
            hist_selected,
            lab_class
        ])

    manifest = pd.concat(

        selected,

        ignore_index=True
    )

    require(

        not manifest["__hash"].duplicated().any(),

        "Duplicate fingerprints in distribution sample."
    )

    manifest.to_csv(

        OUTPUT / "distribution_sample_manifest.csv.gz",

        index=False,

        compression="gzip"
    )

    composition = (

        manifest.groupby(
            ["__source", "__label"]
        ).size()

        .rename("rows")

        .reset_index()
    )

    composition.to_csv(

        OUTPUT / "distribution_sample_composition.csv",

        index=False
    )

    print(
        "\nFeature-distribution sample composition:"
    )

    print(
        composition.to_string(index=False)
    )

    return manifest


# ============================================================
# RECONSTRUCT VERIFIED FEATURE RECORDS
# ============================================================

def reconstruct_inputs(
    features,
    distribution_manifest,
    test_manifest
):

    old_config = read_json(

        EXP / "run_configuration.json"
    )["configuration"]

    import argparse

    args = argparse.Namespace(
        **old_config
    )

    old_audit = read_json(

        EXP / "input_file_audit.json"
    )["files"]

    source_audit = {

        a["file"]: a

        for a in old_audit
    }

    # --------------------------------------------------------
    # Recover the selected historical and laboratory
    # training observations.
    #
    # This reuses the fingerprint-verification logic from
    # run_matched_experiments.py.
    # --------------------------------------------------------

    development, dev_audit = (
        matched.reconstruct_rows(

            distribution_manifest,

            features,

            source_audit,

            args,

            "feature-distribution development sample"
        )
    )

    # --------------------------------------------------------
    # Recover all 228 shared-class test records.
    #
    # Primary SHAP analysis focuses on classes supported
    # by every model.
    # --------------------------------------------------------

    shared_manifest = test_manifest.loc[

        test_manifest["__label"].isin(
            SHARED_CLASSES
        )

    ].reset_index(drop=True)

    require(

        len(shared_manifest) == 228,

        "Expected 228 shared-class test observations."
    )

    test, test_audit = (
        matched.reconstruct_rows(

            shared_manifest,

            features,

            source_audit,

            args,

            "shared-class explanation dataset"
        )
    )

    require(

        not development["__hash"].isin(
            test["__hash"]
        ).any(),

        "Development/test numerical fingerprint overlap."
    )

    save_json(

        OUTPUT / "reconstruction_audit.json",

        {
            "development_files": dev_audit,

            "test_files": test_audit,

            "development_rows": len(development),

            "explanation_test_rows": len(test),

            "development_test_overlap": 0
        }
    )

    test[META].to_csv(

        OUTPUT / "explanation_test_manifest.csv",

        index=False
    )

    return development, test


# ============================================================
# FEATURE-DISTRIBUTION STATISTICS
# ============================================================

def numeric_values(series):

    values = series.to_numpy(
        dtype=np.float64
    )

    return values[
        np.isfinite(values)
    ]


def distribution_summary(values):

    if len(values) == 0:

        return {
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "q25": np.nan,
            "q75": np.nan
        }

    return {

        "mean": float(
            np.mean(values)
        ),

        "median": float(
            np.median(values)
        ),

        "std": float(
            np.std(values)
        ),

        "q25": float(
            np.percentile(values, 25)
        ),

        "q75": float(
            np.percentile(values, 75)
        )
    }


def ks_record(
    label,
    feature,
    source_a,
    source_b,
    frame_a,
    frame_b
):

    a = numeric_values(
        frame_a[feature]
    )

    b = numeric_values(
        frame_b[feature]
    )

    if len(a) and len(b):

        ks = float(

            ks_2samp(

                a,

                b,

                alternative="two-sided",

                method="auto"

            ).statistic
        )

    else:

        ks = np.nan

    stats_a = distribution_summary(a)

    stats_b = distribution_summary(b)

    missing_a = (
        1 - len(a) / len(frame_a)
    )

    missing_b = (
        1 - len(b) / len(frame_b)
    )

    return {

        "traffic_class": label,

        "feature": feature,

        "source_a": source_a,

        "source_b": source_b,

        "comparison": (
            source_a + "_vs_" + source_b
        ),

        "rows_a": len(frame_a),

        "rows_b": len(frame_b),

        "finite_values_a": len(a),

        "finite_values_b": len(b),

        "ks_statistic": ks,

        "missing_rate_a": missing_a,

        "missing_rate_b": missing_b,

        "missing_rate_difference": (
            abs(missing_a - missing_b)
        ),

        **{
            "a_" + k: v
            for k, v in stats_a.items()
        },

        **{
            "b_" + k: v
            for k, v in stats_b.items()
        }
    }


# ============================================================
# EMPIRICAL CUMULATIVE DISTRIBUTION PLOTS
# ============================================================

def ecdf(ax, values, label, color):

    if len(values) == 0:

        return

    x = np.sort(values)

    y = np.arange(
        1,
        len(x) + 1
    ) / len(x)

    ax.step(

        x,

        y,

        where="post",

        linewidth=1.8,

        label=label,

        color=color
    )


def plot_distributions(
    results,
    development,
    test,
    out
):

    rankings = results.loc[

        results["comparison"]
        == "historical_vs_lab_development"
    ]

    for label in SHARED_CLASSES:

        hist = development.loc[

            (development["__source"] == "historical")
            &
            (development["__label"] == label)
        ]

        lab = development.loc[

            (development["__source"] == "lab")
            &
            (development["__label"] == label)
        ]

        final = test.loc[

            test["__label"] == label
        ]

        ranked = rankings.loc[

            rankings["traffic_class"] == label

        ].dropna(

            subset=["ks_statistic"]

        ).sort_values(

            "ks_statistic",

            ascending=False
        )

        ranked.to_csv(

            out
            / f"{safe_name(label)}_ks_ranking.csv",

            index=False
        )

        top = ranked.head(
            TOP_KS_FEATURES
        )

        if top.empty:

            continue

        # ----------------------------------------------------
        # KS ranking bar plot
        # ----------------------------------------------------

        g = ranked.head(15).iloc[::-1]

        fig, ax = plt.subplots(

            figsize=(12, 7.5)
        )

        bars = ax.barh(

            g["feature"],

            g["ks_statistic"],

            color="#28629A",

            edgecolor="black",

            linewidth=0.4
        )

        ax.bar_label(

            bars,

            fmt="%.3f",

            padding=3,

            fontsize=9
        )

        ax.set_xlim(0, 1.12)

        ax.set_xlabel(
            "Kolmogorov-Smirnov statistic"
        )

        ax.set_title(

            f"{label}: Historical versus laboratory "
            "feature distributions"
        )

        ax.grid(

            axis="x",

            alpha=0.25
        )

        fig.tight_layout()

        save_figure(

            fig,

            out / f"{safe_name(label)}_top_ks"
        )

        # ----------------------------------------------------
        # ECDF comparison plots
        # ----------------------------------------------------

        rows = int(
            np.ceil(len(top) / 2)
        )

        fig, axes = plt.subplots(

            rows,

            2,

            figsize=(14, 4.3 * rows),

            squeeze=False
        )

        for ax, (_, item) in zip(

            axes.flat,

            top.iterrows()
        ):

            feature = item["feature"]

            ecdf(

                ax,

                numeric_values(hist[feature]),

                "Historical development",

                "#28629A"
            )

            ecdf(

                ax,

                numeric_values(lab[feature]),

                "Laboratory development",

                "#D18E32"
            )

            ecdf(

                ax,

                numeric_values(final[feature]),

                "Separate laboratory test",

                "#23876E"
            )

            ax.set_title(

                f"{feature}\n"
                f"Historical–lab KS = "
                f"{item['ks_statistic']:.3f}",

                fontsize=11
            )

            ax.set_xlabel(
                "Feature value"
            )

            ax.set_ylabel(
                "Empirical cumulative probability"
            )

            ax.set_ylim(
                0,
                1.03
            )

            ax.grid(
                alpha=0.2
            )

            ax.legend(
                fontsize=8
            )

        for ax in list(axes.flat)[len(top):]:

            ax.set_visible(False)

        fig.suptitle(

            f"Feature-distribution comparison: {label}",

            fontsize=15
        )

        fig.tight_layout()

        save_figure(

            fig,

            out / f"{safe_name(label)}_ecdf"
        )


# ============================================================
# RUN ALL FEATURE-DISTRIBUTION COMPARISONS
# ============================================================

def feature_distribution_analysis(
    development,
    test,
    features
):

    out = (
        OUTPUT / "Feature_Distributions"
    )

    out.mkdir()

    records = []

    for label in SHARED_CLASSES:

        hist = development.loc[

            (development["__source"] == "historical")
            &
            (development["__label"] == label)
        ]

        lab = development.loc[

            (development["__source"] == "lab")
            &
            (development["__label"] == label)
        ]

        final = test.loc[

            test["__label"] == label
        ]

        comparisons = [

            (
                "historical",
                "lab_development",
                hist,
                lab
            ),

            (
                "historical",
                "lab_test",
                hist,
                final
            ),

            (
                "lab_development",
                "lab_test",
                lab,
                final
            )
        ]

        for name_a, name_b, a, b in comparisons:

            for feature in features:

                records.append(

                    ks_record(

                        label,

                        feature,

                        name_a,

                        name_b,

                        a,

                        b
                    )
                )

    results = pd.DataFrame(
        records
    )

    results.to_csv(

        out / "all_feature_distribution_statistics.csv",

        index=False
    )

    plot_distributions(

        results,

        development,

        test,

        out
    )

    print(
        "\nFeature-distribution analysis completed."
    )

    return results


# ============================================================
# LOAD TRAINED XGBOOST MODELS
# ============================================================

def load_models(features):

    models = {}

    for key, subfolder in MODEL_FOLDERS.items():

        name = key.split("_")[0]

        folder = (

            experiment_folder(name)

            / subfolder
        )

        path = folder / "model.ubj"

        info = read_json(

            folder / "training_info.json"
        )

        require(

            base.sha256(path)
            == info["model_sha256"],

            f"Model checksum mismatch: {key}"
        )

        other_features = read_json(

            folder / "features_used.json"
        )

        require(

            features == other_features,

            f"Feature mapping mismatch: {key}"
        )

        mapping = read_json(

            folder / "label_mapping.json"
        )

        names = [

            mapping[str(i)]

            for i in range(len(mapping))
        ]

        model = xgb.Booster()

        model.load_model(
            str(path)
        )

        model.set_param({

            "device": "cpu",

            "nthread": THREADS
        })

        require(

            model.feature_names == features,

            f"Model feature mismatch: {key}"
        )

        is_binary = key.endswith("_gate")

        if is_binary:

            require(

                names == ["Benign", "Attack"],

                f"Unexpected binary mapping: {key}"
            )

        models[key] = {

            "model": model,

            "labels": names,

            "binary": is_binary,

            "experiment": name
        }

        print(
            f"Loaded {key}: {len(names)} labels."
        )

    return models


# ============================================================
# ALIGN SAVED PREDICTIONS WITH THE SHARED TEST DATASET
# ============================================================

def align_shared_predictions(
    predictions,
    test
):

    aligned = {}

    for name, frame in predictions.items():

        subset = frame.loc[

            frame["actual_label"].isin(
                SHARED_CLASSES
            )

        ].reset_index(drop=True)

        matched.compare_manifests(

            subset[META],

            test[META],

            f"Shared-test manifest mismatch for {name}."
        )

        aligned[name] = subset

    return aligned


# ============================================================
# REPRODUCE SAVED CLASSIFICATION RESULTS
# ============================================================

def verify_predictions(
    models,
    matrix,
    saved
):

    audit_rows = []

    for key, item in models.items():

        model = item["model"]

        labels = item["labels"]

        name = item["experiment"]

        probabilities = model.predict(
            matrix
        )

        if item["binary"]:

            y = np.where(

                probabilities.reshape(-1) >= 0.5,

                "Attack",

                "Benign"
            )

            expected = saved[name][
                "binary_prediction"
            ].to_numpy()

        else:

            y = np.array(labels)[

                np.argmax(

                    probabilities,

                    axis=1
                )
            ]

            if key.endswith("_flat"):

                expected = saved[name][
                    "final_prediction"
                ].to_numpy()

            else:

                expected = saved[name][
                    "forced_attack_prediction"
                ].to_numpy()

        same = np.array_equal(
            y,
            expected
        )

        audit_rows.append({

            "model": key,

            "rows_verified": len(y),

            "predictions_match": same
        })

        require(

            same,

            f"Saved predictions not reproduced: {key}"
        )

    pd.DataFrame(
        audit_rows
    ).to_csv(

        OUTPUT / "prediction_verification.csv",

        index=False
    )

    print(
        "\nAll nine trained models reproduced "
        "their saved shared-class predictions."
    )


# ============================================================
# COMPUTE EXACT TREE SHAP CONTRIBUTIONS
#
# XGBoost's native pred_contribs implements TreeSHAP.
#
# For multiclass models:
#   Shape = observations x classes x (features + bias)
#
# For binary logistic models:
#   Shape = observations x 1 x (features + bias)
#
# SHAP contributions explain raw model margins,
# not changes in prediction probability.
# ============================================================

def calculate_shap(
    models,
    matrix,
    features
):

    out = (
        OUTPUT / "SHAP_Raw_Values"
    )

    out.mkdir()

    audit = []

    for key, item in models.items():

        print(
            f"\nCalculating TreeSHAP: {key}",
            flush=True
        )

        model = item["model"]

        contributions = model.predict(

            matrix,

            pred_contribs=True,

            approx_contribs=False,

            strict_shape=True
        )

        margin = model.predict(

            matrix,

            output_margin=True,

            strict_shape=True
        )

        require(

            contributions.ndim == 3,

            f"Unexpected SHAP dimensions: {key}"
        )

        require(

            contributions.shape[2]
            == len(features) + 1,

            f"Unexpected SHAP feature count: {key}"
        )

        reconstructed_margin = (

            contributions.astype(
                np.float64
            ).sum(axis=2)
        )

        maximum_error = float(

            np.max(

                np.abs(

                    reconstructed_margin

                    - margin
                )
            )
        )

        require(

            np.allclose(

                reconstructed_margin,

                margin,

                rtol=1e-4,

                atol=1e-4
            ),

            f"SHAP additivity check failed: {key}"
        )

        output_labels = (

            ["Attack"]

            if item["binary"]

            else item["labels"]
        )

        require(

            len(output_labels)
            == contributions.shape[1],

            f"SHAP output mapping mismatch: {key}"
        )

        item["contributions"] = contributions

        item["margin"] = margin

        item["output_labels"] = output_labels

        # Save all 120 feature contributions and the
        # expected-value/bias term.

        np.savez_compressed(

            out / f"{key}_shap.npz",

            contributions=contributions,

            margins=margin,

            feature_names=np.asarray(features),

            output_labels=np.asarray(output_labels)
        )

        audit.append({

            "model": key,

            "rows": contributions.shape[0],

            "model_outputs": contributions.shape[1],

            "input_features": len(features),

            "maximum_additivity_error": maximum_error,

            "additivity_verified": True,

            "shap_method":
                "XGBoost exact TreeSHAP pred_contribs",

            "output_scale": "raw_margin"
        })

        print(

            f"  Additivity verified. "
            f"Maximum error: {maximum_error:.8f}"
        )

    pd.DataFrame(
        audit
    ).to_csv(

        OUTPUT / "shap_additivity_audit.csv",

        index=False
    )


# ============================================================
# CONSTRUCT SHAP EXPLANATIONS
# ============================================================

def explanation(
    item,
    target,
    ids,
    X,
    features
):

    require(

        target in item["output_labels"],

        f"Unrecognized SHAP output: {target}"
    )

    output_index = item[
        "output_labels"
    ].index(target)

    ids = np.asarray(
        ids,
        dtype=np.int64
    )

    values = item[
        "contributions"
    ][ids, output_index, :-1]

    bias = item[
        "contributions"
    ][ids, output_index, -1]

    return shap.Explanation(

        values=values,

        base_values=bias,

        data=X[ids],

        feature_names=features
    )


# ============================================================
# GLOBAL SHAP ANALYSIS
#
# Each comparison explains an identical model output
# on identical observations.
#
# Flat models:
#   True-class margin, separately for each traffic class.
#
# Gatekeepers:
#   Attack margin.
#
# Stage-2 models:
#   True attack-class margin.
#   Forced explanations are counterfactual for rows
#   that did not pass the gatekeeper.
# ============================================================

def global_shap_analysis(
    models,
    test,
    X,
    features
):

    out = (
        OUTPUT / "Global_SHAP"
    )

    out.mkdir()

    actual = test[
        "__label"
    ].to_numpy()

    records = []

    for key, item in models.items():

        model_dir = out / key

        model_dir.mkdir()

        targets = []

        # ----------------------------------------------------
        # Binary gatekeeper: pooled shared-class analysis
        # and class-specific explanations.
        # ----------------------------------------------------

        if key.endswith("_gate"):

            targets.append((

                "all_shared_classes",

                "Attack",

                np.arange(len(test))
            ))

            for label in SHARED_CLASSES:

                targets.append((

                    label,

                    "Attack",

                    np.flatnonzero(
                        actual == label
                    )
                ))

        # ----------------------------------------------------
        # Single-stage: explain each true class.
        # ----------------------------------------------------

        elif key.endswith("_flat"):

            for label in SHARED_CLASSES:

                targets.append((

                    label,

                    label,

                    np.flatnonzero(
                        actual == label
                    )
                ))

        # ----------------------------------------------------
        # Stage 2: explain each actual attack category.
        # ----------------------------------------------------

        else:

            for label in SHARED_CLASSES:

                if label == BENIGN:

                    continue

                targets.append((

                    label,

                    label,

                    np.flatnonzero(
                        actual == label
                    )
                ))

        for cohort, target, ids in targets:

            if not len(ids):

                continue

            e = explanation(

                item,

                target,

                ids,

                X,

                features
            )

            importance = np.mean(

                np.abs(e.values),

                axis=0
            )

            signed_mean = np.mean(

                e.values,

                axis=0
            )

            if importance.sum() > 0:

                normalized = (

                    importance
                    / importance.sum()
                )

            else:

                normalized = np.zeros_like(
                    importance
                )

            group_records = []

            for i, feature in enumerate(features):

                row = {

                    "model": key,

                    "experiment": item["experiment"],

                    "cohort": cohort,

                    "explained_output": target,

                    "observations": len(ids),

                    "feature": feature,

                    "mean_absolute_shap": float(
                        importance[i]
                    ),

                    "mean_signed_shap": float(
                        signed_mean[i]
                    ),

                    "normalized_absolute_shap": float(
                        normalized[i]
                    )
                }

                records.append(row)

                group_records.append(row)

            table = pd.DataFrame(

                group_records

            ).sort_values(

                "mean_absolute_shap",

                ascending=False
            )

            stem = safe_name(

                f"{cohort}_{target}"
            )

            table.to_csv(

                model_dir
                / f"{stem}_importance.csv",

                index=False
            )

            # ------------------------------------------------
            # Global SHAP importance bar chart
            # ------------------------------------------------

            top = table.head(
                TOP_SHAP_FEATURES
            ).iloc[::-1]

            fig, ax = plt.subplots(

                figsize=(12, 8)
            )

            bars = ax.barh(

                top["feature"],

                top["mean_absolute_shap"],

                color=COLORS[
                    item["experiment"]
                ],

                edgecolor="black",

                linewidth=0.4
            )

            ax.bar_label(

                bars,

                fmt="%.3f",

                padding=3,

                fontsize=9
            )

            ax.margins(x=0.2)

            ax.set_xlabel(

                "Mean absolute SHAP value "
                "(raw-margin units)"
            )

            ax.set_title(

                f"{key}: {cohort}\n"

                f"Explained output: {target} | "

                f"n = {len(ids)}"
            )

            ax.grid(

                axis="x",

                alpha=0.2
            )

            fig.tight_layout()

            save_figure(

                fig,

                model_dir
                / f"{stem}_bar"
            )

            # ------------------------------------------------
            # SHAP beeswarm plot
            # ------------------------------------------------

            # Fix the layout jitter seed so repeated analysis
            # produces consistent visualizations.

            np.random.seed(SEED)

            shap.plots.beeswarm(

                e,

                max_display=TOP_SHAP_FEATURES,

                show=False,

                plot_size=(12, 8)
            )

            fig = plt.gcf()

            fig.suptitle(

                f"{key}: {cohort}\n"

                f"Output: {target} | n = {len(ids)}",

                fontsize=13
            )

            save_figure(

                fig,

                model_dir
                / f"{stem}_beeswarm"
            )

    result = pd.DataFrame(
        records
    )

    result.to_csv(

        out / "all_global_shap_importance.csv",

        index=False
    )

    print(
        "\nGlobal SHAP analysis completed."
    )

    return result


# ============================================================
# COMPARATIVE SHAP FEATURE IMPORTANCE
# ============================================================

def comparative_shap_plots(global_results):

    out = OUTPUT / "Comparative_SHAP"

    out.mkdir()

    groups = [

        (
            "single_stage",
            ["A_flat", "C_flat", "E_flat"]
        ),

        (
            "binary_gatekeeper",
            ["B_gate", "D_gate", "F_gate"]
        ),

        (
            "attack_classifier",
            ["B_attack", "D_attack", "F_attack"]
        )
    ]

    for group_name, keys in groups:

        selected = global_results.loc[

            global_results["model"].isin(keys)
        ]

        for (cohort, target), frame in selected.groupby(

            ["cohort", "explained_output"]
        ):

            pivot = frame.pivot(

                index="feature",

                columns="model",

                values="mean_absolute_shap"
            )

            pivot = pivot.reindex(

                columns=keys
            )

            require(

                not pivot.isna().any().any(),

                f"Incomplete comparative SHAP data: "
                f"{group_name}"
            )

            stem = safe_name(

                f"{group_name}_{cohort}_{target}"
            )

            pivot.to_csv(

                out / f"{stem}.csv"
            )

            # Rank by largest importance in any model
            # to avoid hiding model-specific features.

            ranking = pivot.max(axis=1)

            top_names = ranking.nlargest(

                TOP_COMPARISON_FEATURES

            ).index

            top = pivot.loc[
                top_names
            ].iloc[::-1]

            fig, ax = plt.subplots(

                figsize=(13, 9)
            )

            positions = np.arange(
                len(top)
            )

            width = 0.24

            for i, key in enumerate(keys):

                ax.barh(

                    positions

                    + (i - 1) * width,

                    top[key],

                    height=width,

                    color=COLORS[
                        key[0]
                    ],

                    label=key,

                    edgecolor="black",

                    linewidth=0.4
                )

            ax.set_yticks(
                positions
            )

            ax.set_yticklabels(
                top.index
            )

            ax.set_xlabel(

                "Mean absolute SHAP value "
                "(raw-margin units)"
            )

            ax.set_title(

                f"{group_name.replace('_', ' ').title()}\n"

                f"Cohort: {cohort} | Output: {target}"
            )

            ax.legend()

            ax.grid(

                axis="x",

                alpha=0.2
            )

            fig.tight_layout()

            save_figure(

                fig,

                out / stem
            )

    print(
        "\nComparative SHAP charts completed."
    )


# ============================================================
# GATEKEEPER ERROR PROPAGATION
#
# Uses all 68,765 original test observations.
#
# Distinguishes:
#   1. Attacks rejected by Stage 1.
#   2. Correctly recognized attacks forwarded by Stage 1.
#   3. Attacks passed by Stage 1 but misclassified by Stage 2.
#   4. Attacks that Stage 2 could correctly recognize
#      if they were not blocked.
# ============================================================

def gatekeeper_analysis(predictions):

    out = (
        OUTPUT / "Gatekeeper_Error_Analysis"
    )

    out.mkdir()

    rows = []

    blocked = []

    for name in ["B", "D", "F"]:

        df = predictions[name]

        for label, group in df.groupby(
            "actual_label"
        ):

            actual_attack = (
                label != BENIGN
            )

            gate_positive = (

                group["binary_prediction"]
                == "Attack"
            )

            final_correct = (

                group["final_prediction"]
                == label
            )

            standalone_correct = (

                group["forced_attack_prediction"]
                == label
            )

            n = len(group)

            record = {

                "experiment": name,

                "traffic_class": label,

                "test_rows": n,

                "gate_passed": int(
                    gate_positive.sum()
                ),

                "gate_rejected": int(
                    (~gate_positive).sum()
                ),

                "final_correct": int(
                    final_correct.sum()
                ),

                "end_to_end_recall": float(
                    final_correct.mean()
                ),

                "gate_forwarding_rate": float(
                    gate_positive.mean()
                )
            }

            if actual_attack:

                recoverable = (

                    ~gate_positive

                    & standalone_correct
                )

                forwarded_wrong = (

                    gate_positive

                    & ~standalone_correct
                )

                record.update({

                    "standalone_correct": int(
                        standalone_correct.sum()
                    ),

                    "standalone_recall": float(
                        standalone_correct.mean()
                    ),

                    "gatekeeper_false_negatives": int(
                        (~gate_positive).sum()
                    ),

                    "blocked_but_stage2_correct": int(
                        recoverable.sum()
                    ),

                    "forwarded_but_stage2_wrong": int(
                        forwarded_wrong.sum()
                    )
                })

                selected = group.loc[
                    recoverable
                ].copy()

                selected.insert(

                    0,

                    "experiment",

                    name
                )

                blocked.append(
                    selected
                )

                require(

                    int(
                        (
                            gate_positive
                            & standalone_correct
                        ).sum()
                    )

                    == int(final_correct.sum()),

                    f"Gatekeeper decomposition mismatch: "
                    f"{name}, {label}"
                )

            else:

                record.update({

                    "false_positives": int(
                        gate_positive.sum()
                    ),

                    "false_positive_rate": float(
                        gate_positive.mean()
                    )
                })

            rows.append(record)

    result = pd.DataFrame(
        rows
    )

    result.to_csv(

        out / "gatekeeper_error_summary.csv",

        index=False
    )

    pd.concat(

        blocked,

        ignore_index=True

    ).to_csv(

        out / "blocked_but_stage2_correct.csv",

        index=False
    )

    # --------------------------------------------------------
    # Visualize Slowloris error propagation.
    # --------------------------------------------------------

    slow = result.loc[

        result["traffic_class"]
        == "DoS_Slowloris"

    ].set_index(

        "experiment"

    ).loc[["B", "D", "F"]]

    correct = slow[
        "final_correct"
    ].to_numpy()

    recoverable = slow[
        "blocked_but_stage2_correct"
    ].to_numpy()

    rejected_other = (

        slow["gatekeeper_false_negatives"]

        - slow["blocked_but_stage2_correct"]

    ).to_numpy()

    stage2_wrong = slow[
        "forwarded_but_stage2_wrong"
    ].to_numpy()

    fig, ax = plt.subplots(

        figsize=(10, 6.5)
    )

    x = np.arange(3)

    categories = [

        (
            correct,
            "Correct end-to-end",
            "#23876E"
        ),

        (
            recoverable,
            "Blocked, but Stage 2 correct",
            "#D18E32"
        ),

        (
            rejected_other,
            "Blocked, Stage 2 also wrong",
            "#C36B62"
        ),

        (
            stage2_wrong,
            "Forwarded, Stage 2 wrong",
            "#718096"
        )
    ]

    bottom = np.zeros(3)

    for values, label, color in categories:

        values = np.asarray(
            values,
            dtype=float
        )

        bars = ax.bar(

            x,

            values,

            bottom=bottom,

            label=label,

            color=color,

            edgecolor="black",

            linewidth=0.7
        )

        for rect, value in zip(
            bars, values
        ):

            if value > 0:

                ax.text(

                    rect.get_x()
                    + rect.get_width() / 2,

                    rect.get_y()
                    + rect.get_height() / 2,

                    str(int(value)),

                    ha="center",

                    va="center",

                    fontsize=10,

                    fontweight="bold"
                )

        bottom += values

    ax.set_xticks(

        x,

        [

            "B: Historical",

            "D: Combined",

            "F: Matched"
        ]
    )

    ax.set_ylabel(
        "Number of Slowloris flows"
    )

    ax.set_title(

        "Slowloris Error Propagation "
        "in Two-Stage Classifiers"
    )

    ax.legend(

        loc="upper center",

        bbox_to_anchor=(0.5, -0.12),

        ncol=2
    )

    ax.set_ylim(

        0,

        max(bottom) * 1.1
    )

    fig.tight_layout()

    save_figure(

        fig,

        out / "slowloris_error_propagation"
    )

    print(
        "\nGatekeeper error analysis completed."
    )

    return result


# ============================================================
# SELECT IDENTICAL FLOWS FOR LOCAL SHAP ANALYSIS
# ============================================================

def select_local_cases(
    saved,
    test
):

    actual = test[
        "__label"
    ].to_numpy()

    def final(name):

        return saved[name][
            "final_prediction"
        ].to_numpy()

    def gate(name):

        return saved[name][
            "binary_prediction"
        ].to_numpy()

    def forced(name):

        return saved[name][
            "forced_attack_prediction"
        ].to_numpy()

    cases = []

    group_counts = []

    def add_cases(
        category,
        mask,
        model_keys
    ):

        candidates = np.flatnonzero(
            mask
        )

        # Select distinct feature fingerprints.
        # Use original row order, rather than selecting
        # visually favorable explanations.

        unique = test.iloc[
            candidates
        ].drop_duplicates(
            "__hash"
        ).index.to_numpy()

        selected = unique[
            :LOCAL_CASES_PER_CATEGORY
        ]

        group_counts.append({

            "case_category": category,

            "eligible_records": len(candidates),

            "eligible_unique_fingerprints": len(unique),

            "selected_records": len(selected)
        })

        for i, idx in enumerate(selected):

            cases.append({

                "case_id": (

                    f"{safe_name(category)}_{i + 1:02d}"
                ),

                "category": category,

                "test_index": int(idx),

                "actual_label": actual[idx],

                "models": model_keys
            })

    # --------------------------------------------------------
    # A versus E:
    # Effect of matched replacement on single-stage models.
    # --------------------------------------------------------

    for label in [

        "Brute_Force_SSH",

        "DoS_Slowloris"
    ]:

        add_cases(

            f"A_to_E_corrected_{label}",

            (actual == label)

            & (final("A") != actual)

            & (final("E") == actual),

            ["A_flat", "E_flat"]
        )

    # --------------------------------------------------------
    # B versus F:
    # Effect of matched replacement on two-stage models.
    # --------------------------------------------------------

    for label in [

        "Brute_Force_SSH",

        "DoS_Slowloris"
    ]:

        add_cases(

            f"B_to_F_corrected_{label}",

            (actual == label)

            & (final("B") != actual)

            & (final("F") == actual),

            [

                "B_gate",

                "B_attack",

                "F_gate",

                "F_attack"
            ]
        )

    # --------------------------------------------------------
    # Single-stage versus two-stage differences.
    # --------------------------------------------------------

    add_cases(

        "C_correct_D_wrong",

        (actual != BENIGN)

        & (final("C") == actual)

        & (final("D") != actual),

        [

            "C_flat",

            "D_gate",

            "D_attack"
        ]
    )

    add_cases(

        "D_correct_C_wrong",

        (actual != BENIGN)

        & (final("D") == actual)

        & (final("C") != actual),

        [

            "C_flat",

            "D_gate",

            "D_attack"
        ]
    )

    # --------------------------------------------------------
    # Gatekeeper rejects a correctly identifiable attack.
    # --------------------------------------------------------

    for name in ["D", "F"]:

        add_cases(

            f"{name}_Slowloris_blocked_by_gatekeeper",

            (actual == "DoS_Slowloris")

            & (gate(name) == BENIGN)

            & (forced(name) == actual),

            [

                f"{name}_gate",

                f"{name}_attack"
            ]
        )

        add_cases(

            f"{name}_Slowloris_correct",

            (actual == "DoS_Slowloris")

            & (final(name) == actual),

            [

                f"{name}_gate",

                f"{name}_attack"
            ]
        )

    # --------------------------------------------------------
    # Benign observations incorrectly flagged after
    # incorporating laboratory traffic.
    # --------------------------------------------------------

    add_cases(

        "A_correct_E_benign_false_positive",

        (actual == BENIGN)

        & (final("A") == BENIGN)

        & (final("E") != BENIGN),

        ["A_flat", "E_flat"]
    )

    add_cases(

        "B_correct_F_benign_false_positive",

        (actual == BENIGN)

        & (final("B") == BENIGN)

        & (gate("F") == "Attack"),

        ["B_gate", "F_gate"]
    )

    return cases, group_counts


# ============================================================
# LOCAL SHAP WATERFALL ANALYSIS
# ============================================================

def local_shap_analysis(
    models,
    saved,
    test,
    X,
    features
):

    out = (
        OUTPUT / "Local_SHAP"
    )

    out.mkdir()

    cases, case_counts = select_local_cases(

        saved,

        test
    )

    pd.DataFrame(

        case_counts

    ).to_csv(

        out / "case_selection_counts.csv",

        index=False
    )

    summary = []

    contributions = []

    for case in cases:

        idx = case[
            "test_index"
        ]

        actual = case[
            "actual_label"
        ]

        case_dir = out / case[
            "case_id"
        ]

        case_dir.mkdir()

        source = test.iloc[idx]

        for key in case["models"]:

            item = models[key]

            name = item["experiment"]

            prediction = saved[name].iloc[
                idx
            ]

            # ------------------------------------------------
            # Select the model output to explain.
            # ------------------------------------------------

            targets = []

            if key.endswith("_gate"):

                targets = [
                    "Attack"
                ]

            elif key.endswith("_attack"):

                if actual != BENIGN:

                    targets = [
                        actual
                    ]

                    wrong = prediction[
                        "forced_attack_prediction"
                    ]

                    if wrong != actual:

                        targets.append(wrong)

            else:

                targets = [
                    actual
                ]

                wrong = prediction[
                    "final_prediction"
                ]

                if wrong != actual:

                    targets.append(wrong)

            for target in targets:

                if target not in item["output_labels"]:

                    continue

                e = explanation(

                    item,

                    target,

                    [idx],

                    X,

                    features
                )[0]

                output_index = item[
                    "output_labels"
                ].index(target)

                margin = float(

                    item["margin"][
                        idx,
                        output_index
                    ]
                )

                is_counterfactual = (

                    key.endswith("_attack")

                    and prediction["binary_prediction"]
                    == BENIGN
                )

                if key.endswith("_gate"):

                    decision = prediction[
                        "binary_prediction"
                    ]

                elif key.endswith("_attack"):

                    decision = prediction[
                        "forced_attack_prediction"
                    ]

                else:

                    decision = prediction[
                        "final_prediction"
                    ]

                row = {

                    "case_id": case["case_id"],

                    "category": case["category"],

                    "model": key,

                    "test_file": source["__file"],

                    "test_row": int(source["__row"]),

                    "feature_fingerprint": str(
                        source["__hash"]
                    ),

                    "actual_label": actual,

                    "explained_output": target,

                    "model_decision": decision,

                    "final_prediction":
                        prediction["final_prediction"],

                    "binary_prediction":
                        prediction["binary_prediction"],

                    "forced_attack_prediction":
                        prediction["forced_attack_prediction"],

                    "saved_attack_probability": float(
                        prediction["attack_probability"]
                    ),

                    "expected_margin": float(
                        e.base_values
                    ),

                    "sum_shap_values": float(
                        np.sum(e.values)
                    ),

                    "output_margin": margin,

                    "counterfactual_stage2":
                        bool(is_counterfactual)
                }

                summary.append(row)

                for j, feature in enumerate(features):

                    contributions.append({

                        "case_id": case["case_id"],

                        "model": key,

                        "actual_label": actual,

                        "explained_output": target,

                        "feature": feature,

                        "feature_value": float(
                            X[idx, j]
                        ),

                        "shap_value": float(
                            e.values[j]
                        ),

                        "absolute_shap_value": float(
                            abs(e.values[j])
                        )
                    })

                # --------------------------------------------
                # Save waterfall plot for this exact flow.
                # --------------------------------------------

                shap.plots.waterfall(

                    e,

                    max_display=TOP_SHAP_FEATURES,

                    show=False
                )

                fig = plt.gcf()

                fig.set_size_inches(

                    12,

                    9
                )

                note = (
                    "\nCounterfactual Stage-2 explanation "
                    "(gatekeeper rejected this flow)"
                    if is_counterfactual
                    else ""
                )

                fig.suptitle(

                    f"{key} | Actual: {actual}\n"

                    f"Explained output: {target}\n"

                    f"Model decision: {decision}"

                    + note,

                    fontsize=12
                )

                fig.subplots_adjust(
                    top=0.83
                )

                stem = safe_name(

                    f"{key}_{target}_waterfall"
                )

                save_figure(

                    fig,

                    case_dir / stem
                )

        # ----------------------------------------------------
        # Save the identical input observation for
        # reproducibility.
        # ----------------------------------------------------

        pd.DataFrame({

            "feature": features,

            "feature_value": X[idx]
        }).to_csv(

            case_dir / "input_feature_values.csv",

            index=False
        )

    summary_df = pd.DataFrame(
        summary
    )

    summary_df.to_csv(

        out / "local_case_summary.csv",

        index=False
    )

    contributions_df = pd.DataFrame(
        contributions
    )

    contributions_df.to_csv(

        out / "all_local_shap_contributions.csv",

        index=False
    )

    if not contributions_df.empty:

        top = (

            contributions_df.sort_values(

                "absolute_shap_value",

                ascending=False

            ).groupby(

                [

                    "case_id",

                    "model",

                    "explained_output"
                ],

                sort=False

            ).head(15)
        )

        top.to_csv(

            out / "top_local_shap_contributions.csv",

            index=False
        )

    print(

        f"\nLocal SHAP analysis completed: "

        f"{len(cases)} selected cases."
    )

    return summary_df


# ============================================================
# RELATE FEATURE SHIFT TO SHAP IMPORTANCE
#
# This is descriptive evidence.
# It does not establish that a distribution difference
# caused a particular classification error.
# ============================================================

def combine_shift_and_shap(
    distributions,
    global_results
):

    out = (
        OUTPUT / "Shift_And_SHAP"
    )

    out.mkdir()

    ks = distributions.loc[

        distributions["comparison"]
        == "historical_vs_lab_development"
    ].copy()

    results = []

    # Compare before/after replacement using the same
    # observations and same explained output.

    pairs = [

        ("A_flat", "E_flat"),

        ("B_gate", "F_gate"),

        ("B_attack", "F_attack")
    ]

    for before, after in pairs:

        a = global_results.loc[

            global_results["model"] == before
        ]

        b = global_results.loc[

            global_results["model"] == after
        ]

        keys = [

            "cohort",

            "explained_output",

            "feature"
        ]

        merged = a.merge(

            b,

            on=keys,

            suffixes=("_before", "_after"),

            validate="one_to_one"
        )

        merged = merged.loc[

            merged["cohort"].isin(
                SHARED_CLASSES
            )
        ]

        merged = merged.merge(

            ks,

            left_on=[
                "cohort",
                "feature"
            ],

            right_on=[
                "traffic_class",
                "feature"
            ],

            validate="many_to_one"
        )

        merged["model_before"] = before

        merged["model_after"] = after

        merged["shap_change"] = (

            merged["mean_absolute_shap_after"]

            - merged["mean_absolute_shap_before"]
        )

        merged["absolute_shap_change"] = (

            merged["shap_change"].abs()
        )

        results.append(merged)

        for (cohort, target), group in merged.groupby(

            ["cohort", "explained_output"]
        ):

            plot_data = group.dropna(

                subset=["ks_statistic"]
            )

            fig, ax = plt.subplots(

                figsize=(10, 7)
            )

            ax.scatter(

                plot_data["ks_statistic"],

                plot_data["absolute_shap_change"],

                color="#28629A",

                alpha=0.7,

                s=35,

                edgecolors="white",

                linewidths=0.4
            )

            important = plot_data.nlargest(

                5,

                "absolute_shap_change"
            )

            offsets = [

                (6, 7),

                (6, -12),

                (6, 17),

                (6, -22),

                (6, 28)
            ]

            for i, (_, row) in enumerate(

                important.iterrows()
            ):

                ax.annotate(

                    row["feature"],

                    (

                        row["ks_statistic"],

                        row["absolute_shap_change"]
                    ),

                    xytext=offsets[i],

                    textcoords="offset points",

                    fontsize=8
                )

            ax.set_xlim(

                -0.03,

                1.15
            )

            ax.set_xlabel(

                "Historical–laboratory KS statistic"
            )

            ax.set_ylabel(

                "Absolute change in mean "
                "|SHAP| contribution"
            )

            ax.set_title(

                f"{before} versus {after}\n"

                f"{cohort} | Explained output: {target}"
            )

            ax.grid(
                alpha=0.2
            )

            fig.tight_layout()

            stem = safe_name(

                f"{before}_{after}_{cohort}_{target}"
            )

            save_figure(

                fig,

                out / f"{stem}_shift_shap"
            )

    combined = pd.concat(

        results,

        ignore_index=True
    )

    combined.to_csv(

        out / "feature_shift_shap_relationship.csv",

        index=False
    )

    print(
        "\nFeature-shift and SHAP relationship "
        "analysis completed."
    )


# ============================================================
# SAVE FINAL ANALYSIS CONFIGURATION
# ============================================================

def save_configuration(features):

    save_json(

        OUTPUT / "analysis_configuration.json",

        {

            "random_seed": SEED,

            "threads": THREADS,

            "features": features,

            "feature_count": len(features),

            "models": MODEL_FOLDERS,

            "historical_sample_per_class":
                HISTORICAL_SAMPLE_PER_CLASS,

            "shared_classes": SHARED_CLASSES,

            "shap_observations": 228,

            "gatekeeper_analysis_observations":
                68765,

            "local_cases_per_category":
                LOCAL_CASES_PER_CATEGORY,

            "local_selection_policy":

                "First eligible distinct fingerprints "
                "in original test order; no selection "
                "based on SHAP values.",

            "distribution_analysis":

                "Within-class descriptive comparisons "
                "using selected development manifests "
                "and separate laboratory test observations.",

            "ks_interpretation":

                "Descriptive distribution distance "
                "between 0 and 1. Nonfinite values "
                "excluded and missingness reported "
                "separately. No inferential p-value claims.",

            "shap_method":

                "Exact XGBoost TreeSHAP contributions "
                "using native pred_contribs.",

            "shap_output_scale":

                "Raw prediction margins, not probability "
                "contributions.",

            "shap_background":

                "Model-specific tree-path statistics. "
                "Expected margins and background distributions "
                "may differ between trained models.",

            "shap_scope":

                "All 228 shared-class test observations. "
                "Repeated observations retained for "
                "global analysis.",

            "stage2_explanations":

                "Standalone attack-classifier explanations. "
                "Explanations for rejected flows are "
                "counterfactual and not actual pipeline "
                "decisions.",

            "models_retrained": False,

            "source_csvs_modified": False,

            "previous_results_modified": False,

            "test_previously_examined": True,

            "versions": {

                "python": sys.version,

                "numpy": np.__version__,

                "pandas": pd.__version__,

                "xgboost": xgb.__version__,

                "scipy": scipy.__version__,

                "shap": shap.__version__,

                "matplotlib": matplotlib.__version__
            },

            "limitations": [

                "Historical and laboratory observations "
                "are sampled from selected development "
                "records rather than the complete raw datasets.",

                "The shared-class evaluation includes only "
                "10 SSH brute-force observations.",

                "Global SHAP results are descriptive of "
                "the evaluated observations.",

                "Feature-distribution differences and "
                "SHAP changes do not establish causation.",

                "The test environment was previously "
                "examined and uses the same laboratory "
                "infrastructure.",

                "Cross-architecture SHAP margins have "
                "different objectives and are not directly "
                "comparable as probability differences."
            ]
        }
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "COMPARATIVE FEATURE-DISTRIBUTION "
        "AND SHAP ANALYSIS"
    )

    print("=" * 75)

    require(

        EXP.is_dir(),

        "Experiments directory not found."
    )

    require(

        MATCHED_EXP.is_dir(),

        "Experiments_Matched directory not found."
    )

    require(

        not OUTPUT.exists(),

        f"Output directory already exists: {OUTPUT}. "
        "Rename it before rerunning."
    )

    OUTPUT.mkdir(

        parents=True,

        exist_ok=False
    )

    try:

        # ----------------------------------------------------
        # STEP 1: Verify previous experimental artifacts.
        # ----------------------------------------------------

        features = load_features()

        predictions, test_manifest = (
            load_predictions()
        )

        save_configuration(
            features
        )

        save_json(

            OUTPUT / "features_used.json",

            features
        )

        # ----------------------------------------------------
        # STEP 2: Gatekeeper error analysis.
        #
        # Uses existing saved predictions only.
        # ----------------------------------------------------

        gate_summary = gatekeeper_analysis(
            predictions
        )

        # ----------------------------------------------------
        # STEP 3: Recover selected numerical features.
        # ----------------------------------------------------

        distribution_manifest = (
            prepare_distribution_manifest()
        )

        development, test = reconstruct_inputs(

            features,

            distribution_manifest,

            test_manifest
        )

        # ----------------------------------------------------
        # STEP 4: Compare the feature distributions.
        # ----------------------------------------------------

        distributions = feature_distribution_analysis(

            development,

            test,

            features
        )

        # ----------------------------------------------------
        # STEP 5: Load all nine model components.
        # ----------------------------------------------------

        models = load_models(
            features
        )

        X = test[
            features
        ].to_numpy(
            dtype=np.float32
        )

        matrix = xgb.DMatrix(

            X,

            feature_names=features,

            missing=np.nan,

            nthread=THREADS
        )

        saved = align_shared_predictions(

            predictions,

            test
        )

        verify_predictions(

            models,

            matrix,

            saved
        )

        # ----------------------------------------------------
        # STEP 6: Calculate exact TreeSHAP contributions.
        # ----------------------------------------------------

        calculate_shap(

            models,

            matrix,

            features
        )

        # ----------------------------------------------------
        # STEP 7: Global SHAP analysis.
        # ----------------------------------------------------

        global_results = global_shap_analysis(

            models,

            test,

            X,

            features
        )

        comparative_shap_plots(
            global_results
        )

        # ----------------------------------------------------
        # STEP 8: Local SHAP explanations.
        # ----------------------------------------------------

        local_results = local_shap_analysis(

            models,

            saved,

            test,

            X,

            features
        )

        # ----------------------------------------------------
        # STEP 9: Connect distribution shifts with changes
        # in model feature contributions.
        # ----------------------------------------------------

        combine_shift_and_shap(

            distributions,

            global_results
        )

        # ----------------------------------------------------
        # STEP 10: Save completion report.
        # ----------------------------------------------------

        save_json(

            OUTPUT / "COMPLETED.json",

            {

                "status": "completed",

                "models_analyzed": len(models),

                "models_retrained": 0,

                "feature_count": len(features),

                "distribution_statistics":
                    len(distributions),

                "development_sample_rows":
                    len(development),

                "shared_class_test_rows":
                    len(test),

                "full_test_prediction_rows":
                    len(test_manifest),

                "global_shap_records":
                    len(global_results),

                "local_explanations":
                    len(local_results),

                "gatekeeper_summary_rows":
                    len(gate_summary),

                "source_files_verified": True,

                "model_checksums_verified": True,

                "saved_predictions_reproduced": True,

                "shap_additivity_verified": True
            }
        )

        print("\n" + "=" * 75)

        print(
            "ALL EXPLAINABILITY ANALYSES COMPLETED"
        )

        print("=" * 75)

        print(
            f"Models analyzed: {len(models)}"
        )

        print(
            f"Training observations sampled: "
            f"{len(development):,}"
        )

        print(
            f"Shared-class SHAP observations: "
            f"{len(test):,}"
        )

        print(
            f"Local explanations generated: "
            f"{len(local_results):,}"
        )

        print(
            f"Results saved in: {OUTPUT}"
        )

        print("=" * 75)

    except Exception as exc:

        save_json(

            OUTPUT / "FAILED.json",

            {

                "error_type": type(exc).__name__,

                "error": str(exc)
            }
        )

        raise


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
