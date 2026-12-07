
"""Test previously trained XGBoost models on five FINAL laboratory CSVs.

This script never retrains models or modifies the original CSVs.
It loads the 120 training features and both trained models from:
outputs/Model_XGBoost/retrained_created_80_20/

Reports are saved to:
Final_Test_Data/Validation_Reports/
"""

from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    ROOT / "outputs" / "Model_XGBoost"
    / "retrained_created_80_20"
)

TEST_DIR = ROOT / "Final_Test_Data"

REPORT_DIR = TEST_DIR / "Validation_Reports"

FLAG = "delta_start_incomplete_handshake"

HANDSHAKE_TEXT = "not a complete handshake"

THRESHOLD = 0.50

# Expected filename -> correct ground-truth class
FINAL_FILES = {
    "Final_benign.csv": "Benign",
    "Final_ssh_bruteforce.csv": "Brute_Force_SSH",
    "Final_slowloris.csv": "DoS_Slowloris",
    "Final_syn_flood.csv": "DoS_SYN_Flood",
    "Final_portscan.csv": "PortScan",
}


# ============================================================
# FILE UTILITIES
# ============================================================

def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, default=str),
        encoding="utf-8"
    )


def read_header(path):
    original = pd.read_csv(
        path, nrows=0
    ).columns.tolist()

    normalized = [
        str(x).strip().lower()
        for x in original
    ]

    if len(normalized) != len(set(normalized)):
        raise ValueError(
            f"Repeated column names after normalization: "
            f"{path.name}"
        )

    return dict(zip(normalized, original))


# ============================================================
# LOAD SAVED XGBOOST MODELS
# ============================================================

def load_models():

    required = [
        "binary_xgboost.json",
        "multiclass_xgboost.json",
        "features.json",
        "multiclass_labels.json"
    ]

    missing = [
        name for name in required
        if not (MODEL_DIR / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing model files in {MODEL_DIR}: {missing}"
        )

    # Read the EXACT training feature names and order.
    features = json.loads(
        (MODEL_DIR / "features.json").read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(features, list) or len(features) != 120:
        raise ValueError(
            "features.json must contain exactly 120 features."
        )

    if len(set(features)) != 120 or FLAG not in features:
        raise ValueError(
            "Invalid features.json: duplicate names or "
            "missing handshake feature."
        )

    # Load the saved multiclass label mapping.
    mapping = json.loads(
        (MODEL_DIR / "multiclass_labels.json").read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(mapping, dict):
        raise ValueError(
            "multiclass_labels.json must contain a mapping."
        )

    expected_keys = [
        str(i) for i in range(len(mapping))
    ]

    if set(mapping) != set(expected_keys):
        raise ValueError(
            "Multiclass class IDs must start at 0 "
            "and be consecutive."
        )

    classes = [
        str(mapping[str(i)])
        for i in range(len(mapping))
    ]

    if len(set(classes)) != len(classes):
        raise ValueError(
            "Duplicate attack class names in label mapping."
        )

    if "Benign" in classes:
        raise ValueError(
            "Stage 2 must contain attack classes only."
        )

    # Earlier training script saved native XGBoost Boosters.
    binary = xgb.Booster()
    binary.load_model(
        str(MODEL_DIR / "binary_xgboost.json")
    )

    multiclass = xgb.Booster()
    multiclass.load_model(
        str(MODEL_DIR / "multiclass_xgboost.json")
    )

    # Verify expected feature counts and ordering.
    for name, model in [
        ("Binary", binary),
        ("Multiclass", multiclass)
    ]:

        if model.num_features() != len(features):
            raise ValueError(
                f"{name} model expects "
                f"{model.num_features()} features, "
                f"but features.json has {len(features)}."
            )

        if (
            model.feature_names is not None
            and model.feature_names != features
        ):
            raise ValueError(
                f"{name} model feature names/order "
                f"do not match features.json."
            )

    # Verify number of multiclass categories.
    config = json.loads(
        multiclass.save_config()
    )

    model_class_count = int(
        config["learner"]
              ["learner_model_param"]
              ["num_class"]
    )

    if model_class_count != len(classes):
        raise ValueError(
            f"Multiclass model has {model_class_count} "
            f"classes but label mapping has {len(classes)}."
        )

    print("\n=== MODELS LOADED SUCCESSFULLY ===")
    print("Feature count:", len(features))
    print("Attack classes:", len(classes))
    print("Class names:", classes)

    return binary, multiclass, features, classes


# ============================================================
# READ FINAL TEST CSV WITH EXACTLY 120 FEATURES
# ============================================================

def load_final_csv(path, features, expected_label):

    header = read_header(path)

    if "label" not in header:
        raise ValueError(
            f"{path.name}: missing label column."
        )

    # Use training features only.
    # If handshake flag is absent, it will be generated.
    needed = [
        col for col in features
        if col != FLAG or FLAG in header
    ]

    missing = [
        col for col in needed
        if col not in header
    ]

    if FLAG not in header and "delta_start" not in header:
        missing.append(
            "delta_start (needed to generate handshake flag)"
        )

    if missing:
        raise ValueError(
            f"{path.name}: missing required training "
            f"features: {missing}"
        )

    # Ignore all remaining NTLFlowLyzer features.
    selected = [
        header[col] for col in needed
    ] + [header["label"]]

    frame = pd.read_csv(
        path,
        usecols=selected,
        low_memory=False
    )

    frame.columns = (
        frame.columns.astype(str)
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------------
    # Validate ground-truth labels
    # --------------------------------------------------------

    actual = (
        frame["label"]
        .astype("string")
        .str.strip()
    )

    if actual.isna().any() or actual.eq("").any():
        raise ValueError(
            f"{path.name}: empty labels found."
        )

    invalid = ~actual.str.casefold().eq(
        expected_label.casefold()
    )

    if invalid.any():
        raise ValueError(
            f"{path.name}: expected label "
            f"'{expected_label}' but found "
            f"{actual.value_counts().to_dict()}"
        )

    # --------------------------------------------------------
    # Generate handshake feature in RAM if missing
    # --------------------------------------------------------

    incomplete = (
        frame["delta_start"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .eq(HANDSHAKE_TEXT)
        .fillna(False)
    )

    created_flag = FLAG not in frame.columns

    if created_flag:

        frame[FLAG] = incomplete.astype("int8")

    else:

        flag_values = pd.to_numeric(
            frame[FLAG],
            errors="coerce"
        )

        if (
            flag_values.isna().any()
            or not flag_values.isin([0, 1]).all()
        ):
            raise ValueError(
                f"{path.name}: invalid handshake values."
            )

        if (incomplete & flag_values.ne(1)).any():
            raise ValueError(
                f"{path.name}: handshake marker "
                f"contradicts existing flag."
            )

    # --------------------------------------------------------
    # Apply SAME numeric preprocessing as training
    # --------------------------------------------------------

    numeric_columns = {}

    for col in features:

        if col == "delta_start":

            numeric_columns[col] = pd.to_numeric(
                frame[col].mask(incomplete),
                errors="coerce"
            )

        else:

            numeric_columns[col] = pd.to_numeric(
                frame[col],
                errors="coerce"
            )

    # The features list controls the column order.
    X = pd.DataFrame(
        numeric_columns,
        columns=features
    )

    X = (
        X.replace([np.inf, -np.inf], 0)
        .astype("float32")
    )

    if list(X.columns) != features:
        raise AssertionError(
            "Feature column order changed unexpectedly."
        )

    if X.shape[1] != 120:
        raise AssertionError(
            f"Expected 120 features; found {X.shape[1]}"
        )

    duplicates = int(
        X.duplicated().sum()
    )

    stats = {
        "filename": path.name,
        "label": expected_label,
        "rows": len(X),
        "feature_columns_used": len(features),
        "extra_columns_ignored": (
            len(header) - len(set(needed + ["label"]))
        ),
        "handshake_feature_created_in_memory": bool(
            created_flag
        ),
        "incomplete_handshake_flows": int(
            (X[FLAG] == 1).sum()
        ),
        "duplicate_model_feature_rows": duplicates,
        "rows_with_missing_model_features": int(
            X.isna().any(axis=1).sum()
        )
    }

    print(f"\nFILE: {path.name}")
    print("Rows:", len(X))
    print("Model features:", X.shape[1])
    print(
        "Extra columns ignored:",
        stats["extra_columns_ignored"]
    )
    print(
        "Handshake generated in memory:",
        created_flag
    )
    print(
        "Duplicate feature rows:",
        duplicates
    )
    print(
        "Rows with missing model features:",
        stats["rows_with_missing_model_features"]
    )

    labels = np.full(
        len(X),
        expected_label,
        dtype=object
    )

    return X, labels, stats


# ============================================================
# STAGE 1: BINARY PREDICTION
# ============================================================

def predict_binary(model, X):

    dmatrix = xgb.DMatrix(
        X,
        feature_names=list(X.columns),
        missing=np.nan
    )

    probabilities = np.asarray(
        model.predict(dmatrix),
        dtype=float
    ).reshape(-1)

    if len(probabilities) != len(X):
        raise ValueError(
            "Unexpected binary prediction dimensions."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid binary probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Binary model did not return probabilities."
        )

    predictions = (
        probabilities >= THRESHOLD
    )

    return probabilities, predictions


# ============================================================
# STAGE 2: MULTICLASS PREDICTION
# ============================================================

def predict_multiclass(model, X, classes):

    if len(X) == 0:
        return (
            np.array([], dtype=object),
            np.array([], dtype=float)
        )

    dmatrix = xgb.DMatrix(
        X,
        feature_names=list(X.columns),
        missing=np.nan
    )

    probabilities = np.asarray(
        model.predict(dmatrix),
        dtype=float
    )

    expected_shape = (
        len(X),
        len(classes)
    )

    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Multiclass output shape "
            f"{probabilities.shape}; "
            f"expected {expected_shape}."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid multiclass probabilities."
        )

    indices = probabilities.argmax(axis=1)

    labels = np.asarray(
        classes,
        dtype=object
    )[indices]

    confidence = probabilities.max(axis=1)

    return labels, confidence


# ============================================================
# SAVE METRICS AND CONFUSION MATRICES
# ============================================================

def save_evaluation(
    prefix,
    actual,
    predicted,
    classes,
    attack_probability=None
):

    actual = np.asarray(
        actual, dtype=str
    )

    predicted = np.asarray(
        predicted, dtype=str
    )

    observed = set(actual) | set(predicted)

    # Use classes represented in this test.
    # Historical attack classes absent from the test
    # are not counted as observed performance.
    present_classes = [
        c for c in classes
        if c in observed
    ]

    cm = confusion_matrix(
        actual,
        predicted,
        labels=present_classes
    )

    metrics = {
        "rows": int(len(actual)),
        "evaluated_labels": present_classes,
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "macro_f1_evaluated_labels": float(
            f1_score(
                actual,
                predicted,
                labels=present_classes,
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                actual,
                predicted,
                labels=present_classes,
                average="weighted",
                zero_division=0
            )
        ),
        "correct": int(
            (actual == predicted).sum()
        ),
        "incorrect": int(
            (actual != predicted).sum()
        )
    }

    # Additional binary-specific metrics.
    if (
        set(actual).issubset({"Benign", "Attack"})
        and set(classes) == {"Benign", "Attack"}
    ):

        binary_cm = confusion_matrix(
            actual,
            predicted,
            labels=["Benign", "Attack"]
        )

        tn, fp, fn, tp = binary_cm.ravel()

        metrics.update({
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),

            "attack_precision": float(
                precision_score(
                    actual,
                    predicted,
                    pos_label="Attack",
                    zero_division=0
                )
            ),

            "attack_recall": float(
                recall_score(
                    actual,
                    predicted,
                    pos_label="Attack",
                    zero_division=0
                )
            ),

            "attack_f1": float(
                f1_score(
                    actual,
                    predicted,
                    pos_label="Attack",
                    zero_division=0
                )
            ),

            "benign_false_positive_rate": (
                float(fp / (fp + tn))
                if (fp + tn) else None
            ),

            "balanced_accuracy": (
                float(
                    balanced_accuracy_score(
                        actual, predicted
                    )
                )
                if len(np.unique(actual)) == 2
                else None
            ),

            "roc_auc": (
                float(
                    roc_auc_score(
                        (actual == "Attack").astype(int),
                        attack_probability
                    )
                )
                if (
                    attack_probability is not None
                    and len(np.unique(actual)) == 2
                )
                else None
            )
        })

    # Save metrics.
    save_json(
        REPORT_DIR / f"{prefix}_metrics.json",
        metrics
    )

    # Save classification report.
    report = classification_report(
        actual,
        predicted,
        labels=present_classes,
        digits=6,
        zero_division=0
    )

    (
        REPORT_DIR / f"{prefix}_classification_report.txt"
    ).write_text(
        report,
        encoding="utf-8"
    )

    # Save confusion matrix CSV.
    pd.DataFrame(
        cm,
        index=present_classes,
        columns=present_classes
    ).to_csv(
        REPORT_DIR / f"{prefix}_confusion_matrix.csv"
    )

    # Save confusion matrix image.
    fig, ax = plt.subplots(
        figsize=(7, 5)
        if len(present_classes) == 2
        else (11, 8)
    )

    im = ax.imshow(
        cm,
        cmap="Blues"
    )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.045
    )

    ax.set_xticks(
        range(len(present_classes)),
        present_classes,
        rotation=65 if len(present_classes) > 2 else 0,
        ha="right" if len(present_classes) > 2 else "center"
    )

    ax.set_yticks(
        range(len(present_classes)),
        present_classes
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(
        prefix.replace("_", " ")
    )

    for i in range(len(present_classes)):
        for j in range(len(present_classes)):
            if cm[i, j] > 0:
                ax.text(
                    j, i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / f"{prefix}_confusion_matrix.png",
        dpi=220
    )

    plt.close(fig)

    print(
        f"\n{prefix}:"
        f"\n  Accuracy: {metrics['accuracy']:.4%}"
        f"\n  Macro F1: "
        f"{metrics['macro_f1_evaluated_labels']:.4%}"
        f"\n  Errors: {metrics['incorrect']:,}"
    )

    print(report)

    return metrics


# ============================================================
# MAIN: FINAL LABORATORY TESTING
# ============================================================

def main():

    print("=" * 65)
    print("FINAL LABORATORY XGBOOST EVALUATION")
    print("TEST ONLY - NO RETRAINING")
    print("=" * 65)

    # Verify all five final CSV files exist.
    for filename in FINAL_FILES:

        if not (TEST_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing final test file: "
                f"{TEST_DIR / filename}"
            )

    # --------------------------------------------------------
    # STEP 1: Load saved models
    # --------------------------------------------------------

    binary, multiclass, features, classes = (
        load_models()
    )

    unknown_labels = (
        set(FINAL_FILES.values())
        - {"Benign"}
        - set(classes)
    )

    if unknown_labels:
        raise ValueError(
            f"Saved multiclass model does not know "
            f"these attack classes: {sorted(unknown_labels)}"
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save copies of the exact feature and label mapping.
    shutil.copy2(
        MODEL_DIR / "features.json",
        REPORT_DIR / "features_used.json"
    )

    shutil.copy2(
        MODEL_DIR / "multiclass_labels.json",
        REPORT_DIR / "multiclass_labels_used.json"
    )

    all_predictions = []
    composition = []

    # --------------------------------------------------------
    # STEP 2: Evaluate all five final test CSVs
    # --------------------------------------------------------

    for filename, true_label in FINAL_FILES.items():

        path = TEST_DIR / filename

        X, actual, stats = load_final_csv(
            path,
            features,
            true_label
        )

        if X.empty:
            raise ValueError(
                f"{filename}: no rows found."
            )

        composition.append(stats)

        # Binary model prediction.
        attack_prob, predicted_attack = (
            predict_binary(binary, X)
        )

        predicted_binary = np.where(
            predicted_attack,
            "Attack",
            "Benign"
        )

        actual_is_attack = (
            true_label != "Benign"
        )

        # ----------------------------------------------------
        # Complete two-stage pipeline:
        # Only Stage 1 predicted attacks reach Stage 2.
        # ----------------------------------------------------

        final_prediction = np.full(
            len(X),
            "Benign",
            dtype=object
        )

        stage2_prediction = np.full(
            len(X),
            "",
            dtype=object
        )

        stage2_confidence = np.full(
            len(X),
            np.nan
        )

        if predicted_attack.any():

            attack_indices = np.flatnonzero(
                predicted_attack
            )

            stage2_labels, confidence = (
                predict_multiclass(
                    multiclass,
                    X.iloc[attack_indices],
                    classes
                )
            )

            final_prediction[attack_indices] = (
                stage2_labels
            )

            stage2_prediction[attack_indices] = (
                stage2_labels
            )

            stage2_confidence[attack_indices] = (
                confidence
            )

        # ----------------------------------------------------
        # Standalone Stage 2:
        # Evaluate on all actual attacks, independently of
        # whether Stage 1 detected them.
        # ----------------------------------------------------

        standalone_prediction = np.full(
            len(X),
            "",
            dtype=object
        )

        standalone_confidence = np.full(
            len(X),
            np.nan
        )

        if actual_is_attack:

            standalone_prediction, standalone_confidence = (
                predict_multiclass(
                    multiclass,
                    X,
                    classes
                )
            )

        # ----------------------------------------------------
        # Save flow-level predictions in memory
        # ----------------------------------------------------

        result = pd.DataFrame({
            "source_file": filename,

            "source_row_index_zero_based": (
                np.arange(len(X))
            ),

            "actual_label": actual,

            "actual_binary": (
                "Attack"
                if actual_is_attack
                else "Benign"
            ),

            "predicted_binary": predicted_binary,

            "attack_probability": attack_prob,

            "stage2_if_routed": stage2_prediction,

            "stage2_confidence_if_routed": (
                stage2_confidence
            ),

            "standalone_stage2_predicted_for_true_attacks": (
                standalone_prediction
            ),

            "standalone_stage2_confidence": (
                standalone_confidence
            ),

            "final_two_stage_prediction": (
                final_prediction
            )
        })

        all_predictions.append(result)

        correct_binary = int(
            (
                result["actual_binary"]
                == result["predicted_binary"]
            ).sum()
        )

        correct_final = int(
            (
                result["actual_label"]
                == result["final_two_stage_prediction"]
            ).sum()
        )

        print(
            f"\n{filename}"
            f"\n  Binary correct: "
            f"{correct_binary:,}/{len(X):,}"
            f"\n  End-to-end correct: "
            f"{correct_final:,}/{len(X):,}"
        )

    # --------------------------------------------------------
    # STEP 3: Combine final-test predictions
    # --------------------------------------------------------

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions.to_csv(
        REPORT_DIR / "all_final_test_predictions.csv",
        index=False
    )

    pd.DataFrame(
        composition
    ).to_csv(
        REPORT_DIR / "final_test_dataset_composition.csv",
        index=False
    )

    save_json(
        REPORT_DIR / "final_test_dataset_composition.json",
        composition
    )

    # --------------------------------------------------------
    # STEP 4: Generate per-file summary
    # --------------------------------------------------------

    summaries = []

    for filename, group in predictions.groupby(
        "source_file",
        sort=False
    ):

        true_labels = group[
            "actual_label"
        ].to_numpy(dtype=str)

        attack_mask = (
            group["actual_binary"]
            .eq("Attack")
            .to_numpy()
        )

        binary_correct = (
            group["actual_binary"]
            == group["predicted_binary"]
        )

        end_to_end_correct = (
            group["actual_label"]
            == group["final_two_stage_prediction"]
        )

        attack_rows = group.loc[
            attack_mask
        ]

        summaries.append({
            "file": filename,

            "actual_label": true_labels[0],

            "flows": len(group),

            "binary_correct": int(
                binary_correct.sum()
            ),

            "binary_correct_rate": float(
                binary_correct.mean()
            ),

            "attack_flows": int(
                attack_mask.sum()
            ),

            "attacks_detected": int(
                attack_rows["predicted_binary"]
                .eq("Attack")
                .sum()
            ),

            "standalone_multiclass_correct": int(
                (
                    attack_rows[
                        "standalone_stage2_predicted_for_true_attacks"
                    ]
                    == attack_rows["actual_label"]
                ).sum()
            ),

            "end_to_end_correct": int(
                end_to_end_correct.sum()
            ),

            "end_to_end_accuracy": float(
                end_to_end_correct.mean()
            ),

            "mean_attack_probability": float(
                group["attack_probability"].mean()
            )
        })

    summary_df = pd.DataFrame(
        summaries
    )

    summary_df.to_csv(
        REPORT_DIR / "per_file_final_test_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # STEP 5: Binary model final-test metrics
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STAGE 1 - BINARY XGBOOST")
    print("=" * 65)

    save_evaluation(
        prefix="stage1_binary_final_test",

        actual=predictions["actual_binary"],

        predicted=predictions["predicted_binary"],

        classes=["Benign", "Attack"],

        attack_probability=predictions[
            "attack_probability"
        ]
    )

    # --------------------------------------------------------
    # STEP 6: Standalone multiclass final-test metrics
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STAGE 2 - STANDALONE MULTICLASS XGBOOST")
    print("=" * 65)

    actual_attack_mask = (
        predictions["actual_binary"]
        .eq("Attack")
    )

    save_evaluation(
        prefix="stage2_multiclass_forced_attacks_final_test",

        actual=predictions.loc[
            actual_attack_mask,
            "actual_label"
        ],

        predicted=predictions.loc[
            actual_attack_mask,
            "standalone_stage2_predicted_for_true_attacks"
        ],

        classes=classes
    )

    # --------------------------------------------------------
    # STEP 7: Complete two-stage final-test metrics
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("COMPLETE TWO-STAGE XGBOOST SYSTEM")
    print("=" * 65)

    save_evaluation(
        prefix="two_stage_end_to_end_final_test",

        actual=predictions["actual_label"],

        predicted=predictions[
            "final_two_stage_prediction"
        ],

        classes=["Benign"] + classes
    )

    # --------------------------------------------------------
    # STEP 8: Save evaluation notes
    # --------------------------------------------------------

    notes = (
        "Final XGBoost laboratory evaluation.\n\n"

        "The trained binary and multiclass models were "
        "loaded from the previous training run.\n"

        "No retraining was performed.\n"

        "Only the exact 120 training features from "
        "features.json were used, in the saved order.\n"

        "The handshake feature was generated in memory "
        "when missing.\n"

        "The original final-test CSV files were "
        "not modified.\n\n"

        "This evaluates newly captured traffic from "
        "the same VMware laboratory environment.\n"

        "Capture-level labels require verification "
        "against packet-level traffic.\n"

        "Flow fragments may represent related packets "
        "from the same connection.\n"

        "Duplicate model-feature records are reported "
        "but not automatically removed.\n"

        "No training-set overlap audit was performed "
        "by this testing-only script.\n"

        "The small benign and SSH samples limit "
        "the precision of per-class estimates.\n"

        "Do not tune the models using these results "
        "while continuing to call this an untouched "
        "independent test.\n"
    )

    (
        REPORT_DIR / "evaluation_notes.txt"
    ).write_text(
        notes,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL TESTING COMPLETED")
    print("=" * 65)

    print("\nPer-file results:")
    print(
        summary_df.to_string(index=False)
    )

    print("\nReports saved to:")
    print(REPORT_DIR)

    print(
        "\nOriginal models unchanged. "
        "No retraining performed."
    )


if __name__ == "__main__":
    main()
