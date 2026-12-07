
"""Generate thesis Figures 4.6 and 4.7 using saved XGBoost TreeSHAP.

No retraining and no web application required.
Run: python generate_shap_figures.py
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    ROOT / "outputs" / "Model_XGBoost"
    / "retrained_created_80_20"
)

INPUT_FILE = (
    ROOT / "Final_Test_Data"
    / "Final_slowloris.csv"
)

OUT = (
    ROOT / "Final_Test_Data"
    / "SHAP_Analysis"
)

FLAG = "delta_start_incomplete_handshake"
ATTACK_LABEL = "DoS_Slowloris"
TOP_N = 12


# ============================================================
# LOAD FINAL TEST DATA WITH EXACT TRAINING FEATURES
# ============================================================

def load_input(features):

    original = pd.read_csv(
        INPUT_FILE, nrows=0
    ).columns.tolist()

    lower = [
        str(c).strip().lower()
        for c in original
    ]

    if len(lower) != len(set(lower)):
        raise ValueError(
            "Duplicate feature names after normalization"
        )

    lookup = dict(zip(lower, original))

    required = set(features) | {"label"}

    if FLAG not in lookup:
        required.remove(FLAG)
        required.add("delta_start")

    absent = required - set(lookup)

    if absent:
        raise ValueError(
            f"Missing required columns: {sorted(absent)}"
        )

    data = pd.read_csv(
        INPUT_FILE,
        usecols=[lookup[c] for c in required],
        low_memory=False
    )

    data.columns = (
        data.columns.str.strip().str.lower()
    )

    labels = (
        data["label"]
        .astype("string")
        .str.strip()
    )

    if (
        labels.isna().any()
        or not labels.str.casefold()
        .eq(ATTACK_LABEL.casefold()).all()
    ):
        raise ValueError(
            "Unexpected labels in Final_slowloris.csv"
        )

    # Detect incomplete handshakes.
    if "delta_start" in data:

        incomplete = (
            data["delta_start"]
            .astype("string")
            .str.strip()
            .str.casefold()
            .eq("not a complete handshake")
            .fillna(False)
        )

    else:
        incomplete = pd.Series(
            False, index=data.index
        )

    # Generate handshake flag in memory.
    if FLAG not in data:

        data[FLAG] = incomplete.astype("int8")

    else:

        flag_values = pd.to_numeric(
            data[FLAG], errors="coerce"
        )

        if (
            flag_values.isna().any()
            or not flag_values.isin([0, 1]).all()
        ):
            raise ValueError(
                "Invalid handshake flag values"
            )

        if (incomplete & flag_values.ne(1)).any():
            raise ValueError(
                "Handshake feature is inconsistent"
            )

        data[FLAG] = flag_values

    # Apply the SAME preprocessing as model training.
    converted = {}

    for name in features:

        raw = data[name]

        if name == "delta_start":
            raw = raw.mask(incomplete)

        converted[name] = pd.to_numeric(
            raw, errors="coerce"
        )

    X = pd.DataFrame(
        converted,
        columns=features
    )

    X = (
        X.replace([np.inf, -np.inf], 0)
        .astype("float32")
    )

    if X.empty or list(X.columns) != features:
        raise ValueError(
            "Empty data or incorrect feature ordering"
        )

    print(
        f"Loaded {len(X):,} Slowloris flows "
        f"with exactly {X.shape[1]} features."
    )

    return X


# ============================================================
# LOAD SAVED MODELS AND LABEL MAPPING
# ============================================================

def load_models():

    features = json.loads(
        (MODEL_DIR / "features.json")
        .read_text(encoding="utf-8")
    )

    mapping = json.loads(
        (MODEL_DIR / "multiclass_labels.json")
        .read_text(encoding="utf-8")
    )

    if (
        len(features) != 120
        or len(set(features)) != 120
        or FLAG not in features
    ):
        raise ValueError(
            "Expected 120 features including handshake flag"
        )

    classes = [
        mapping[str(i)]
        for i in range(len(mapping))
    ]

    if ATTACK_LABEL not in classes:
        raise ValueError(
            f"{ATTACK_LABEL} is absent from label mapping"
        )

    binary = xgb.Booster()
    binary.load_model(
        str(MODEL_DIR / "binary_xgboost.json")
    )

    multiclass = xgb.Booster()
    multiclass.load_model(
        str(MODEL_DIR / "multiclass_xgboost.json")
    )

    for name, model in [
        ("Binary", binary),
        ("Multiclass", multiclass)
    ]:

        if model.num_features() != len(features):
            raise ValueError(
                f"{name} model feature count mismatch"
            )

        if (
            model.feature_names is not None
            and model.feature_names != features
        ):
            raise ValueError(
                f"{name} model feature order mismatch"
            )

    print("Both trained XGBoost models loaded.")

    return features, classes, binary, multiclass


# ============================================================
# VERIFY SHAP ADDITIVITY
# ============================================================

def check_additivity(contributions, margin, stage):

    total = np.sum(contributions)

    if not np.isclose(
        total,
        margin,
        atol=1e-3,
        rtol=1e-4
    ):
        raise ValueError(
            f"{stage}: SHAP contributions do not "
            "sum to the model's raw output."
        )


def format_value(value):

    if pd.isna(value):
        return "missing"

    return f"{value:.4g}"


# ============================================================
# FIGURE 4.6: BINARY SHAP WATERFALL
# ============================================================

def plot_binary_waterfall(
    shap_values,
    baseline,
    features,
    sample,
    raw_margin,
    probability
):

    ranked = np.argsort(
        np.abs(shap_values)
    )[::-1]

    active = ranked[
        np.abs(shap_values[ranked]) > 1e-6
    ]

    leaders = active[:TOP_N]
    other = active[TOP_N:]

    items = []

    for index in leaders:

        feature_label = (
            f"{features[index]} = "
            f"{format_value(sample.iloc[index])}"
        )

        items.append(
            (feature_label, float(shap_values[index]))
        )

    if len(other):

        items.append((
            f"Other {len(other)} contributing features",
            float(shap_values[other].sum())
        ))

    fig, ax = plt.subplots(
        figsize=(
            13,
            max(6, 0.48 * len(items) + 2)
        )
    )

    current = float(baseline)

    for row, (feature_name, contribution) in enumerate(items):

        new_value = current + contribution

        left = min(current, new_value)

        color = (
            "#cf4f48"
            if contribution >= 0
            else "#3679b5"
        )

        ax.barh(
            row,
            abs(contribution),
            left=left,
            height=0.70,
            color=color
        )

        ax.plot(
            [new_value, new_value],
            [row - 0.35, row + 0.35],
            color="black",
            linewidth=0.7
        )

        label = f"{contribution:+.3f}"

        ax.text(
            new_value,
            row,
            f" {label}" if contribution >= 0 else f"{label} ",
            ha="left" if contribution >= 0 else "right",
            va="center",
            fontsize=8
        )

        current = new_value

    ax.axvline(
        baseline,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"Baseline = {baseline:.3f}"
    )

    ax.axvline(
        raw_margin,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label=f"Final score = {raw_margin:.3f}"
    )

    ax.set_yticks(
        range(len(items)),
        [item[0] for item in items],
        fontsize=9
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Binary XGBoost raw output (log-odds)"
    )

    ax.set_title(
        "Figure 4.6. SHAP Waterfall Explanation "
        "for Binary XGBoost\n"
        f"Predicted Attack | "
        f"Attack probability: {probability:.3%}"
    )

    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "Figure_4_6_Binary_SHAP_Waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# FIGURE 4.7: MULTICLASS SHAP CONTRIBUTIONS
# ============================================================

def plot_multiclass(
    shap_values,
    features,
    sample,
    prediction,
    confidence,
    raw_score,
    baseline
):

    ranked = np.argsort(
        np.abs(shap_values)
    )[::-1]

    top = ranked[
        np.abs(shap_values[ranked]) > 1e-6
    ][:TOP_N][::-1]

    values = shap_values[top]

    labels = [
        f"{features[i]} = "
        f"{format_value(sample.iloc[i])}"
        for i in top
    ]

    colors = [
        "#cf4f48" if v > 0 else "#3679b5"
        for v in values
    ]

    fig, ax = plt.subplots(
        figsize=(
            12,
            max(5.5, 0.48 * len(top) + 1.8)
        )
    )

    ax.barh(
        range(len(top)),
        values,
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_yticks(
        range(len(top)),
        labels,
        fontsize=9
    )

    ax.set_xlabel(
        "SHAP contribution to DoS_Slowloris "
        "raw class score"
    )

    ax.set_title(
        "Figure 4.7. SHAP Feature Contributions "
        "for Multiclass XGBoost\n"
        f"Predicted {prediction} ({confidence:.3%}) | "
        f"Baseline: {baseline:.3f} | "
        f"Class score: {raw_score:.3f}"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "Figure_4_7_Multiclass_SHAP_Contributions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print("=" * 65)
    print("SHAP ANALYSIS FOR TWO-STAGE XGBOOST")
    print("=" * 65)

    # Load models and the final Slowloris dataset.
    features, classes, binary, multiclass = (
        load_models()
    )

    X = load_input(features)

    D = xgb.DMatrix(
        X,
        feature_names=features,
        missing=np.nan
    )

    # --------------------------------------------------------
    # STEP 1: Predict all Slowloris flows.
    # --------------------------------------------------------

    attack_prob = np.asarray(
        binary.predict(D),
        dtype=float
    ).reshape(-1)

    class_prob = np.asarray(
        multiclass.predict(D),
        dtype=float
    )

    if class_prob.shape != (
        len(X), len(classes)
    ):
        raise ValueError(
            "Unexpected multiclass prediction shape"
        )

    predicted_idx = class_prob.argmax(axis=1)

    target_idx = classes.index(
        ATTACK_LABEL
    )

    # --------------------------------------------------------
    # STEP 2: Select a flow correctly classified
    # by BOTH stages.
    # --------------------------------------------------------

    # Read packet counts from the original CSV.
    packet_counts = pd.read_csv(
        INPUT_FILE,
        usecols=lambda col: col.strip().lower() == "packets_count"
    )

    packet_counts.columns = (
        packet_counts.columns.str.strip().str.lower()
    )

    packet_counts = pd.to_numeric(
        packet_counts["packets_count"],
        errors="coerce"
    ).to_numpy()

    # Select only correctly classified flows
    # containing at least two packets.
    correct = np.flatnonzero(
        (attack_prob >= 0.50)
        & (predicted_idx == target_idx)
        & (packet_counts >= 2)
    )

    if len(correct) == 0:
        raise ValueError(
            "No Slowloris flow was correctly "
            "classified by both stages."
        )

    # Choose an example near the median Stage 2
    # confidence instead of cherry-picking the
    # highest-confidence observation.
    confidence_values = class_prob[
        correct, target_idx
    ]

    median_confidence = np.median(
        confidence_values
    )

    selected = int(
        correct[
            np.argmin(
                np.abs(
                    confidence_values - median_confidence
                )
            )
        ]
    )

    sample = X.iloc[selected]

    selected_D = xgb.DMatrix(
        X.iloc[[selected]],
        feature_names=features,
        missing=np.nan
    )

    print(
        f"\nSelected Slowloris data row: {selected + 1}"
    )

    print(
        f"Stage 1 Attack probability: "
        f"{attack_prob[selected]:.4%}"
    )

    print(
        f"Stage 2 Slowloris confidence: "
        f"{class_prob[selected, target_idx]:.4%}"
    )

    # --------------------------------------------------------
    # STEP 3: Calculate binary SHAP values.
    # --------------------------------------------------------

    binary_margin = float(
        binary.predict(
            selected_D,
            output_margin=True
        ).reshape(-1)[0]
    )

    binary_contributions = np.asarray(
        binary.predict(
            selected_D,
            pred_contribs=True
        )
    )[0]

    if binary_contributions.shape != (
        len(features) + 1,
    ):
        raise ValueError(
            "Unexpected binary SHAP dimensions"
        )

    check_additivity(
        binary_contributions,
        binary_margin,
        "Binary"
    )

    # --------------------------------------------------------
    # STEP 4: Calculate multiclass SHAP values.
    # --------------------------------------------------------

    multiclass_margin = np.asarray(
        multiclass.predict(
            selected_D,
            output_margin=True
        )
    )

    multiclass_contributions = np.asarray(
        multiclass.predict(
            selected_D,
            pred_contribs=True
        )
    )

    # XGBoost versions may expose different axis orders.
    if multiclass_contributions.shape == (
        1,
        len(classes),
        len(features) + 1
    ):

        class_shap = multiclass_contributions[
            0, target_idx, :
        ]

    elif multiclass_contributions.shape == (
        1,
        len(features) + 1,
        len(classes)
    ):

        class_shap = multiclass_contributions[
            0, :, target_idx
        ]

    else:

        raise ValueError(
            "Unexpected multiclass SHAP dimensions: "
            f"{multiclass_contributions.shape}"
        )

    raw_class_score = float(
        multiclass_margin[0, target_idx]
    )

    check_additivity(
        class_shap,
        raw_class_score,
        "Multiclass"
    )

    # --------------------------------------------------------
    # STEP 5: Save images.
    # --------------------------------------------------------

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    plot_binary_waterfall(
        shap_values=binary_contributions[:-1],
        baseline=float(binary_contributions[-1]),
        features=features,
        sample=sample,
        raw_margin=binary_margin,
        probability=float(attack_prob[selected])
    )

    plot_multiclass(
        shap_values=class_shap[:-1],
        features=features,
        sample=sample,
        prediction=classes[target_idx],
        confidence=float(
            class_prob[selected, target_idx]
        ),
        raw_score=raw_class_score,
        baseline=float(class_shap[-1])
    )

    # --------------------------------------------------------
    # STEP 6: Save exact SHAP contribution values.
    # --------------------------------------------------------

    contributions = pd.DataFrame({
        "feature": features,

        "feature_value": sample.to_numpy(),

        "stage1_binary_SHAP_raw_margin":
            binary_contributions[:-1],

        "stage2_slowloris_SHAP_raw_class_score":
            class_shap[:-1]
    })

    contributions.to_csv(
        OUT / "Selected_Flow_SHAP_Contributions.csv",
        index=False
    )

    # --------------------------------------------------------
    # STEP 7: Save prediction metadata.
    # --------------------------------------------------------

    details = {
        "source_file": INPUT_FILE.name,

        "csv_data_row_number_1_based":
            selected + 1,

        "actual_label": ATTACK_LABEL,

        "stage1_prediction": "Attack",

        "stage1_attack_probability":
            float(attack_prob[selected]),

        "stage1_baseline_raw_margin":
            float(binary_contributions[-1]),

        "stage1_raw_margin":
            binary_margin,

        "stage2_prediction":
            classes[target_idx],

        "stage2_class_probability":
            float(class_prob[selected, target_idx]),

        "stage2_baseline_raw_class_score":
            float(class_shap[-1]),

        "stage2_raw_class_score":
            raw_class_score,

        "correctly_classified_flow_count":
            int(len(correct)),

        "selection_method":
            "Flow closest to median Stage 2 confidence "
            "among examples correct at both stages",

        "SHAP_units":
            "Raw XGBoost model output; not probabilities",

        "model_retrained": False
    }

    (
        OUT / "Selected_Flow_Details.json"
    ).write_text(
        json.dumps(details, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("SHAP ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nOutputs saved to:")
    print(OUT)

    print("\nGenerated files:")

    print(
        "1. Figure_4_6_Binary_SHAP_Waterfall.png"
    )

    print(
        "2. Figure_4_7_Multiclass_SHAP_Contributions.png"
    )

    print(
        "3. Selected_Flow_SHAP_Contributions.csv"
    )

    print(
        "4. Selected_Flow_Details.json"
    )

    print("\nNo model retraining was performed.")


if __name__ == "__main__":
    main()
