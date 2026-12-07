
"""Train two-stage XGBoost from Beningtest + 80% of each Created_Data CSV.

20% of each Created_Data file is held out by TCP 5-tuple groups for
WITHIN-CAPTURE DEVELOPMENT VALIDATION, not independent final evaluation.

Run from any directory: python train_xgboost_combined_created.py
"""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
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

ROOT = Path(__file__).resolve().parent
MASTER_DIR = ROOT / "Beningtest"
CREATED_DIR = ROOT / "Created_Data"
OUT = ROOT / "outputs" / "Model_XGBoost" / "retrained_created_80_20"

BENIGN_MASTER = (
    MASTER_DIR / "Combined_Benign_Master_with_handshake.csv"
)
ATTACK_MASTER = (
    MASTER_DIR / "Combined_AttackName_Master_with_handshake.csv"
)

FLAG = "delta_start_incomplete_handshake"
SEED = 42
VALIDATION_FRACTION = 0.20

# Filename -> (Stage 2 label, acceptable original labels)
FILES = {
    "attack_hydra_ssh": (
        "Brute_Force_SSH",
        {"attack", "brute_force_ssh"}
    ),
    "benign_2hour_baseline": (
        "Benign",
        {"benign", "normal"}
    ),
    "DoS_Slowloris_2026": (
        "DoS_Slowloris",
        {"dos_slowloris"}
    ),
    "DoS_SYN_Flood": (
        "DoS_SYN_Flood",
        {"dos_ddos", "dos_syn_flood"}
    ),
    "PortScan": (
        "PortScan",
        {"portscan"}
    ),
}

GROUP_COLS = [
    "src_ip", "dst_ip", "src_port",
    "dst_port", "protocol"
]


# ============================================================
# FILE AND COLUMN HANDLING
# ============================================================

def normalized_headers(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    cols = pd.read_csv(path, nrows=0).columns.tolist()
    norm = [str(x).strip().lower() for x in cols]

    if len(norm) != len(set(norm)):
        raise ValueError(
            f"Duplicate normalized column names: {path}"
        )

    return dict(zip(norm, cols))


def preferred_created(stem):
    with_flag = CREATED_DIR / f"{stem}_with_handshake.csv"
    raw = CREATED_DIR / f"{stem}.csv"

    if with_flag.exists():
        return with_flag

    if raw.exists():
        return raw

    raise FileNotFoundError(
        f"Missing {raw.name} or {with_flag.name}"
    )


def fix_hydra_csv_labels():
    """Correct Hydra SSH labels and preserve original backups."""

    for suffix in ("", "_with_handshake"):
        path = CREATED_DIR / f"attack_hydra_ssh{suffix}.csv"

        if not path.exists():
            continue

        cols = normalized_headers(path)

        if "label" not in cols:
            raise ValueError(f"Missing label in {path}")

        frame = pd.read_csv(path, low_memory=False)
        label_column = cols["label"]

        labels = (
            frame[label_column]
            .astype("string")
            .str.strip()
            .str.casefold()
        )

        if not labels.isin({
            "attack", "brute_force_ssh"
        }).all():
            raise ValueError(
                f"Unexpected Hydra labels: "
                f"{frame[label_column].value_counts().to_dict()}"
            )

        n = int((labels == "attack").sum())

        if n:
            backup = path.with_suffix(
                path.suffix + ".bak"
            )

            if not backup.exists():
                shutil.copy2(path, backup)

            frame[label_column] = "Brute_Force_SSH"

            temp = path.with_suffix(
                path.suffix + ".tmp"
            )

            try:
                frame.to_csv(temp, index=False)
                temp.replace(path)
            finally:
                if temp.exists():
                    temp.unlink()

        print(
            f"Hydra CSV {path.name}: "
            f"relabeled {n:,} rows"
        )


# ============================================================
# READ EXACT MODEL FEATURES
# ============================================================

def load_selected(path, features, include_group=False):
    header = normalized_headers(path)

    need = set(features) | {"label"}

    if include_group:
        need |= set(GROUP_COLS)

    if FLAG in need and FLAG not in header:
        need.remove(FLAG)
        need.add("delta_start")

    absent = need - set(header)

    if absent:
        raise ValueError(
            f"{path.name}: missing fields: {sorted(absent)}"
        )

    frame = pd.read_csv(
        path,
        usecols=[header[c] for c in need],
        low_memory=False
    )

    frame.columns = (
        frame.columns.astype(str)
        .str.strip()
        .str.lower()
    )

    if FLAG not in frame:
        frame[FLAG] = (
            frame["delta_start"]
            .astype("string")
            .str.strip()
            .str.casefold()
            .eq("not a complete handshake")
            .fillna(False)
            .astype("int8")
        )

    flag = pd.to_numeric(
        frame[FLAG],
        errors="coerce"
    )

    if flag.isna().any() or not flag.isin([0, 1]).all():
        raise ValueError(
            f"{path.name}: invalid handshake flag"
        )

    frame[FLAG] = flag.astype("float32")

    for col in features:
        if col == FLAG:
            continue

        if col == "delta_start":
            raw = (
                frame[col]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            frame[col] = frame[col].mask(
                raw.eq("not a complete handshake")
                .fillna(False)
            )

        frame[col] = pd.to_numeric(
            frame[col],
            errors="coerce"
        )

    frame[features] = (
        frame[features]
        .replace([np.inf, -np.inf], 0)
        .astype("float32")
    )

    labels = frame["label"].astype(str).str.strip()

    if frame["label"].isna().any() or labels.eq("").any():
        raise ValueError(
            f"{path.name}: missing labels"
        )

    return frame


# ============================================================
# GROUP RELATED TCP FLOW RECORDS
# ============================================================

def groups_for(frame):
    """Keep both directions of a TCP 5-tuple in one partition."""

    a = (
        frame["src_ip"].astype(str).str.strip()
        + ":"
        + frame["src_port"].astype(str).str.strip()
    )

    b = (
        frame["dst_ip"].astype(str).str.strip()
        + ":"
        + frame["dst_port"].astype(str).str.strip()
    )

    a_values = a.to_numpy()
    b_values = b.to_numpy()

    left = np.where(
        a_values <= b_values,
        a_values,
        b_values
    )

    right = np.where(
        a_values <= b_values,
        b_values,
        a_values
    )

    protocol = frame["protocol"].astype(str).to_numpy()

    return pd.Series(
        left + "|" + right + "|" + protocol
    )


# ============================================================
# DUPLICATE AND LABEL CHECKS
# ============================================================

def feature_hash(frame, features):
    return pd.util.hash_pandas_object(
        frame[features],
        index=False
    ).to_numpy(dtype="uint64")


def check_label_conflicts(frame, features, description):
    hashes = feature_hash(frame, features)

    check = pd.DataFrame({
        "hash": hashes,
        "class": frame["label"].to_numpy()
    })

    conflicts = (
        check.groupby("hash")["class"]
        .nunique()
        .gt(1)
        .any()
    )

    if conflicts:
        raise ValueError(
            f"{description}: identical feature vectors "
            f"have conflicting labels. Check source data."
        )


def dedupe(frame, features, description):
    check_label_conflicts(
        frame, features, description
    )

    before = len(frame)

    result = (
        frame.drop_duplicates(
            subset=features + ["label"]
        )
        .reset_index(drop=True)
    )

    print(
        f"  {description}: {before:,} -> "
        f"{len(result):,} "
        f"({before-len(result):,} duplicates removed)"
    )

    return result


# ============================================================
# CREATED_DATA: GROUPED 80/20 SPLIT PER FILE
# ============================================================

def load_created(features):
    train_parts = []
    val_parts = []
    all_hashes = []

    print(
        "\n=== CREATED_DATA: PER-FILE 80/20 GROUP HOLDOUT ==="
    )

    for stem, (true_label, accepted_labels) in FILES.items():
        path = preferred_created(stem)

        raw = load_selected(
            path,
            features,
            include_group=True
        )

        actual = (
            raw["label"]
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        if not actual.isin(accepted_labels).all():
            raise ValueError(
                f"{path.name}: unexpected labels: "
                f"{raw['label'].value_counts().to_dict()}"
            )

        # Preserve specific labels for Stage 2.
        # Stage 1 converts these to Attack in RAM later.
        raw["label"] = true_label
        raw["source_file"] = stem

        raw = dedupe(raw, features, stem)

        all_hashes.append(
            feature_hash(raw, features)
        )

        conversation_groups = groups_for(raw)

        if conversation_groups.nunique() < 2:
            raise ValueError(
                f"{stem}: not enough distinct TCP conversations"
            )

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=VALIDATION_FRACTION,
            random_state=SEED
        )

        train_idx, val_idx = next(
            splitter.split(
                raw,
                groups=conversation_groups
            )
        )

        columns = features + [
            "label", "source_file"
        ]

        tr = raw.iloc[train_idx][columns].copy()
        va = raw.iloc[val_idx][columns].copy()

        train_parts.append(tr)
        val_parts.append(va)

        print(
            f"  {stem}: {len(raw):,} unique rows; "
            f"train={len(tr):,}, "
            f"holdout={len(va):,} "
            f"({len(va)/len(raw)*100:.2f}%)"
        )

    train_created = pd.concat(
        train_parts,
        ignore_index=True
    )

    val_created = pd.concat(
        val_parts,
        ignore_index=True
    )

    all_created_hashes = np.unique(
        np.concatenate(all_hashes)
    )

    validation_hashes = np.unique(
        feature_hash(val_created, features)
    )

    overlap = np.isin(
        feature_hash(train_created, features),
        validation_hashes
    )

    if overlap.any():
        print(
            f"Removing {int(overlap.sum()):,} "
            f"training rows identical to holdout"
        )

        train_created = (
            train_created.loc[~overlap]
            .reset_index(drop=True)
        )

    check_label_conflicts(
        pd.concat(
            [train_created, val_created],
            ignore_index=True
        ),
        features,
        "Created train/holdout"
    )

    return (
        train_created,
        val_created,
        all_created_hashes
    )


# ============================================================
# LOAD HISTORICAL + EXISTING LAB MASTER DATA
# ============================================================

def load_master(features, path, expected_benign):
    frame = load_selected(path, features)

    raw = (
        frame["label"]
        .astype(str)
        .str.strip()
    )

    if expected_benign:
        if not raw.str.casefold().isin({
            "benign", "normal", "0"
        }).all():
            raise ValueError(
                f"{path.name}: contains non-benign rows"
            )

        frame["label"] = "Benign"

    else:
        if raw.str.casefold().isin({
            "benign", "normal", "0"
        }).any():
            raise ValueError(
                f"{path.name}: contains benign rows"
            )

        generic = raw.str.casefold().eq("attack")

        print(
            f"Generic 'Attack' rows in attack master: "
            f"{int(generic.sum()):,}"
        )

        frame["label"] = raw

        # Based on your confirmation that the generic
        # Attack records came from Hydra SSH.
        frame.loc[
            generic, "label"
        ] = "Brute_Force_SSH"

        if generic.any():
            print(
                "Mapping generic Attack to "
                "Brute_Force_SSH in RAM"
            )

    return frame[features + ["label"]]


def get_master_features():
    benign_cols = normalized_headers(BENIGN_MASTER)
    attack_cols = normalized_headers(ATTACK_MASTER)

    features = [
        col for col in benign_cols
        if col != "label"
    ]

    if len(features) != 120 or FLAG not in features:
        raise ValueError(
            f"Expected 120 features including {FLAG}; "
            f"found {len(features)}"
        )

    if set(features) != set(attack_cols) - {"label"}:
        raise ValueError(
            "Combined benign/attack feature schemas differ"
        )

    print(
        f"Using EXACTLY {len(features)} model features "
        f"from combined masters"
    )

    return features


# ============================================================
# CLASS WEIGHTING
# ============================================================

def balanced_weights(labels, binary=False):
    labels = pd.Series(
        np.asarray(labels, dtype=str)
    )

    if binary:
        family_counts = (
            labels[labels.ne("Benign")]
            .value_counts()
        )

        raw = np.ones(
            len(labels),
            dtype="float32"
        )

        is_attack = labels.ne("Benign").to_numpy()

        benign_n = int((~is_attack).sum())
        attack_n = int(is_attack.sum())

        if not benign_n or not attack_n:
            raise ValueError(
                "Binary training needs both classes"
            )

        raw[~is_attack] = (
            len(labels) / (2.0 * benign_n)
        )

        family_weight = (
            np.sqrt(
                family_counts.max() / family_counts
            )
            .clip(upper=10.0)
        )

        attack_weights = (
            labels[is_attack]
            .map(family_weight)
            .to_numpy(dtype="float32")
        )

        attack_weights *= (
            (len(labels) / 2.0)
            / attack_weights.sum()
        )

        raw[is_attack] = attack_weights

        return raw

    counts = labels.value_counts()

    values = (
        np.sqrt(counts.max() / counts)
        .clip(upper=10.0)
    )

    weights = (
        labels.map(values)
        .to_numpy(dtype="float32")
    )

    return weights / weights.mean()


# ============================================================
# XGBOOST MODEL TRAINING
# ============================================================

def new_model(task, gpu):
    params = dict(
        n_estimators=150 if task == "binary" else 200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
        device="cuda" if gpu else "cpu",
        objective=(
            "binary:logistic"
            if task == "binary"
            else "multi:softprob"
        ),
        eval_metric=(
            "logloss"
            if task == "binary"
            else "mlogloss"
        )
    )

    return xgb.XGBClassifier(**params)


def fit_model(task, X, y, weights, gpu):
    model = new_model(task, gpu)

    try:
        model.fit(
            X,
            y,
            sample_weight=weights
        )

    except Exception as exc:
        if not gpu:
            raise

        print(
            "GPU training failed; retrying CPU:", exc
        )

        model = new_model(task, False)

        model.fit(
            X,
            y,
            sample_weight=weights
        )

    return model


# ============================================================
# METRICS AND CONFUSION MATRIX
# ============================================================

def save_report(prefix, actual, predicted, labels, proba=None):
    actual = np.asarray(actual, dtype=str)
    predicted = np.asarray(predicted, dtype=str)

    cm = confusion_matrix(
        actual,
        predicted,
        labels=labels
    )

    # Do not penalize macro F1 for historical classes
    # completely absent from the Created_Data holdout.
    observed = set(actual) | set(predicted)

    present = [
        c for c in labels
        if c in observed
    ]

    report = classification_report(
        actual,
        predicted,
        labels=present,
        digits=5,
        zero_division=0
    )

    metrics = {
        "rows": len(actual),
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "macro_f1": float(
            f1_score(
                actual, predicted,
                labels=present,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1_all_model_classes": float(
            f1_score(
                actual, predicted,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                actual, predicted,
                labels=present,
                average="weighted",
                zero_division=0
            )
        ),
    }

    if (
        len(np.unique(actual)) == 2
        and set(np.unique(actual)) == {"Attack", "Benign"}
    ):
        metrics.update({
            "attack_precision": float(
                precision_score(
                    actual, predicted,
                    pos_label="Attack",
                    zero_division=0
                )
            ),
            "attack_recall": float(
                recall_score(
                    actual, predicted,
                    pos_label="Attack",
                    zero_division=0
                )
            ),
            "attack_f1": float(
                f1_score(
                    actual, predicted,
                    pos_label="Attack",
                    zero_division=0
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    actual, predicted
                )
            )
        })

        if proba is not None:
            metrics["roc_auc"] = float(
                roc_auc_score(
                    (actual == "Attack").astype(int),
                    proba
                )
            )

    (OUT / f"{prefix}_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    (OUT / f"{prefix}_classification_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    ).to_csv(
        OUT / f"{prefix}_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5) if len(labels) == 2 else (15, 12)
    )

    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.045)

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=80,
        ha="right",
        fontsize=8
    )

    ax.set_yticks(
        range(len(labels)),
        labels,
        fontsize=8
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(prefix.replace("_", " "))

    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(
                    j, i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=6
                )

    fig.tight_layout()

    fig.savefig(
        OUT / f"{prefix}_confusion_matrix.png",
        dpi=220
    )

    plt.close(fig)

    print(
        f"\n{prefix}: "
        f"accuracy={metrics['accuracy']:.4%}, "
        f"macro-F1={metrics['macro_f1']:.4%}"
    )

    if "attack_recall" in metrics:
        print(
            f"  Attack recall="
            f"{metrics['attack_recall']:.4%}; "
            f"False positives={int(cm[0,1]):,}, "
            f"False negatives={int(cm[1,0]):,}"
        )

    print(report)

    return metrics


# ============================================================
# MAIN TRAINING AND VALIDATION WORKFLOW
# ============================================================

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print(
        "Beningtest + Created_Data: "
        "two-stage XGBoost retraining"
    )

    print(
        "VALIDATION IS WITHIN-CAPTURE, "
        "NOT A FRESH INDEPENDENT TEST."
    )

    gpu = (
        input("Try GPU (y/n)? ")
        .strip()
        .lower()
        in {"y", "yes"}
    )

    # --------------------------------------------------------
    # STEP 1: Load feature schema and correct Hydra labels
    # --------------------------------------------------------

    features = get_master_features()

    fix_hydra_csv_labels()

    # --------------------------------------------------------
    # STEP 2: Split Created_Data into train / holdout
    # --------------------------------------------------------

    created_train, created_val, created_all_hashes = (
        load_created(features)
    )

    # --------------------------------------------------------
    # STEP 3: Read existing combined master datasets
    # --------------------------------------------------------

    print(
        "\n=== HISTORICAL + PRIOR LAB MASTER FILES ==="
    )

    benign = load_master(
        features,
        BENIGN_MASTER,
        expected_benign=True
    )

    attack = load_master(
        features,
        ATTACK_MASTER,
        expected_benign=False
    )

    master = pd.concat(
        [benign, attack],
        ignore_index=True
    )

    # Remove ALL master rows that exactly match
    # Created_Data feature vectors, because earlier
    # Hydra and benign lab flows already occur there.

    overlap = np.isin(
        feature_hash(master, features),
        created_all_hashes
    )

    print(
        "Master records matching ANY Created_Data record: "
        f"{int(overlap.sum()):,} (removed)"
    )

    master = (
        master.loc[~overlap]
        .reset_index(drop=True)
    )

    master = dedupe(
        master,
        features,
        "master after overlap removal"
    )

    # --------------------------------------------------------
    # STEP 4: Combine training portions
    # --------------------------------------------------------

    train = pd.concat(
        [
            master,
            created_train[features + ["label"]]
        ],
        ignore_index=True
    )

    train = dedupe(
        train,
        features,
        "final training set"
    )

    check_label_conflicts(
        pd.concat(
            [
                train,
                created_val[features + ["label"]]
            ],
            ignore_index=True
        ),
        features,
        "train versus holdout"
    )

    train_hashes = np.unique(
        feature_hash(train, features)
    )

    val_hashes = np.unique(
        feature_hash(created_val, features)
    )

    if np.isin(val_hashes, train_hashes).any():
        raise ValueError(
            "Exact feature overlap remains "
            "between training and holdout!"
        )

    print(
        "\nFinal training rows:",
        f"{len(train):,}"
    )

    print(
        "Created_Data holdout rows:",
        f"{len(created_val):,}"
    )

    print(
        "Training labels:\n",
        train["label"].value_counts().to_string()
    )

    print(
        "Holdout labels:\n",
        created_val["label"].value_counts().to_string()
    )

    (OUT / "features.json").write_text(
        json.dumps(features, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # STEP 5: Train and validate binary XGBoost
    # --------------------------------------------------------

    print(
        "\n========= STAGE 1: BINARY XGBOOST ========="
    )

    Xtr = train[features]
    Xval = created_val[features]

    ytr_binary = (
        (train["label"] != "Benign")
        .astype("int8")
        .to_numpy()
    )

    yval_binary = (
        (created_val["label"] != "Benign")
        .astype("int8")
        .to_numpy()
    )

    model1 = fit_model(
        "binary",
        Xtr,
        ytr_binary,
        balanced_weights(
            train["label"],
            binary=True
        ),
        gpu
    )

    model1.get_booster().save_model(
        str(OUT / "binary_xgboost.json")
    )

    p_attack = model1.predict_proba(Xval)[:, 1]

    pred_bin = (
        (p_attack >= 0.50)
        .astype(int)
    )

    actual_bin_names = np.where(
        yval_binary == 1,
        "Attack",
        "Benign"
    )

    pred_bin_names = np.where(
        pred_bin == 1,
        "Attack",
        "Benign"
    )

    save_report(
        "stage1_binary_holdout",
        actual_bin_names,
        pred_bin_names,
        ["Benign", "Attack"],
        proba=p_attack
    )

    # --------------------------------------------------------
    # STEP 6: Train and validate multiclass XGBoost
    # --------------------------------------------------------

    print(
        "\n========= STAGE 2: MULTICLASS XGBOOST ========="
    )

    attacks_tr = train[
        train["label"] != "Benign"
    ]

    attacks_val = created_val[
        created_val["label"] != "Benign"
    ]

    encoder = LabelEncoder().fit(
        attacks_tr["label"]
    )

    classes = encoder.classes_.tolist()

    unknown = (
        set(attacks_val["label"])
        - set(classes)
    )

    if unknown:
        raise ValueError(
            f"Holdout has unseen attack labels: {unknown}"
        )

    ytr_multi = encoder.transform(
        attacks_tr["label"]
    )

    model2 = fit_model(
        "multiclass",
        attacks_tr[features],
        ytr_multi,
        balanced_weights(
            attacks_tr["label"]
        ),
        gpu
    )

    model2.get_booster().save_model(
        str(OUT / "multiclass_xgboost.json")
    )

    (OUT / "multiclass_labels.json").write_text(
        json.dumps(
            {
                str(i): label
                for i, label in enumerate(classes)
            },
            indent=2
        ),
        encoding="utf-8"
    )

    predicted_multi = encoder.inverse_transform(
        model2.predict(
            attacks_val[features]
        ).astype(int)
    )

    save_report(
        "stage2_multiclass_holdout_forced_attacks",
        attacks_val["label"],
        predicted_multi,
        classes
    )

    # --------------------------------------------------------
    # STEP 7: Full two-stage evaluation
    # --------------------------------------------------------

    print(
        "\n========= FULL TWO-STAGE HOLDOUT ========="
    )

    final = np.full(
        len(created_val),
        "Benign",
        dtype=object
    )

    routed = np.flatnonzero(
        pred_bin == 1
    )

    stage2_conf = np.full(
        len(created_val),
        np.nan
    )

    if len(routed):
        attack_x = Xval.iloc[routed]

        indices = model2.predict(
            attack_x
        ).astype(int)

        final[routed] = encoder.inverse_transform(
            indices
        )

        stage2_conf[routed] = (
            model2.predict_proba(
                attack_x
            ).max(axis=1)
        )

    actual_final = (
        created_val["label"]
        .to_numpy(dtype=str)
    )

    save_report(
        "two_stage_end_to_end_holdout",
        actual_final,
        final,
        ["Benign"] + classes
    )

    # --------------------------------------------------------
    # STEP 8: Save all validation predictions
    # --------------------------------------------------------

    forced_stage2 = np.full(
        len(created_val),
        "",
        dtype=object
    )

    forced_stage2[
        yval_binary == 1
    ] = predicted_multi

    preds = pd.DataFrame({
        "source_file":
            created_val["source_file"].to_numpy(),

        "actual_label":
            actual_final,

        "actual_binary":
            actual_bin_names,

        "predicted_binary":
            pred_bin_names,

        "attack_probability":
            p_attack,

        "standalone_multiclass_prediction_for_attacks":
            forced_stage2,

        "final_two_stage_prediction":
            final,

        "stage2_confidence_if_routed":
            stage2_conf
    })

    preds.to_csv(
        OUT / "created_data_holdout_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # STEP 9: Individual CSV performance summaries
    # --------------------------------------------------------

    summary = []

    for source, group in preds.groupby(
        "source_file",
        sort=False
    ):
        is_attack = (
            group["actual_binary"]
            .eq("Attack")
        )

        summary.append({
            "file":
                source,

            "holdout_flows":
                int(len(group)),

            "actual_label":
                group["actual_label"].iloc[0],

            "binary_correct":
                int(
                    group["predicted_binary"]
                    .eq(group["actual_binary"])
                    .sum()
                ),

            "binary_correct_rate":
                float(
                    group["predicted_binary"]
                    .eq(group["actual_binary"])
                    .mean()
                ),

            "detected_attack_flows":
                int(
                    group.loc[
                        is_attack,
                        "predicted_binary"
                    ]
                    .eq("Attack")
                    .sum()
                ),

            "attack_flows":
                int(is_attack.sum()),

            "standalone_stage2_correct":
                int(
                    group.loc[
                        is_attack,
                        "standalone_multiclass_prediction_for_attacks"
                    ]
                    .eq(
                        group.loc[
                            is_attack,
                            "actual_label"
                        ]
                    )
                    .sum()
                ),

            "end_to_end_correct":
                int(
                    group["final_two_stage_prediction"]
                    .eq(group["actual_label"])
                    .sum()
                ),

            "end_to_end_correct_rate":
                float(
                    group["final_two_stage_prediction"]
                    .eq(group["actual_label"])
                    .mean()
                )
        })

    pd.DataFrame(summary).to_csv(
        OUT / "per_file_holdout_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # STEP 10: Save evaluation limitations
    # --------------------------------------------------------

    (OUT / "evaluation_notes.txt").write_text(
        "This is a grouped ~20% within-capture holdout "
        "of the five Created_Data files.\n"
        "Grouped by bidirectional TCP 5-tuple; "
        "repeated capture behavior can still leak.\n"
        "Exact feature duplicates were removed "
        "and historical overlaps purged.\n"
        "Not an independent laboratory test. "
        "Collect new benign and attack sessions for\n"
        "final thesis Tables 4.7/4.8 and Figure 4.4.\n"
        "Capture-level labels (especially RST-only "
        "Slowloris fragments and SYN replies)\n"
        "require validation. Retaining ALL input flows "
        "does not verify their labels.\n",
        encoding="utf-8"
    )

    print(
        "\nSaved models, reports, predictions, "
        "and per-file summary to:"
    )

    print(OUT)

    print(
        "IMPORTANT: this 20% holdout is NOT "
        "a new independent lab dataset."
    )


if __name__ == "__main__":
    main()
