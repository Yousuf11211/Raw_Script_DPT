
"""Read-only overlap audit for the XGBoost NIDS thesis.

Reconstructs the training dataset used by the previous
80_20xgboost.py script, then checks the five final-test
CSVs for identical 120-feature input vectors.

No model training or source-file modification.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MASTER = ROOT / "Beningtest"
CREATED = ROOT / "Created_Data"
FINAL = ROOT / "Final_Test_Data"

MODELS = (
    ROOT / "outputs" / "Model_XGBoost"
    / "retrained_created_80_20"
)

REPORT = FINAL / "Validation_Reports"

FLAG = "delta_start_incomplete_handshake"
SEED = 42
HOLDOUT_FRACTION = 0.20

CREATED_LABELS = {
    "attack_hydra_ssh": "Brute_Force_SSH",
    "benign_2hour_baseline": "Benign",
    "DoS_Slowloris_2026": "DoS_Slowloris",
    "DoS_SYN_Flood": "DoS_SYN_Flood",
    "PortScan": "PortScan",
}

FINAL_LABELS = {
    "Final_benign.csv": "Benign",
    "Final_ssh_bruteforce.csv": "Brute_Force_SSH",
    "Final_slowloris.csv": "DoS_Slowloris",
    "Final_syn_flood.csv": "DoS_SYN_Flood",
    "Final_portscan.csv": "PortScan",
}

GROUP_COLS = (
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "protocol",
)


# ============================================================
# FIND SOURCE FILES
# ============================================================

def source_file(folder, stem):

    candidates = [
        folder / f"{stem}_with_handshake.csv",
        folder / f"{stem}.csv",
    ]

    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Cannot find {stem} CSV in {folder}"
    )


# ============================================================
# LOAD EXACT 120 TRAINING FEATURES
# ============================================================

def read_features():

    path = MODELS / "features.json"

    features = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(features, list):
        raise ValueError("features.json must be a list")

    if len(features) != 120:
        raise ValueError(
            f"Expected 120 features, found {len(features)}"
        )

    if len(set(features)) != 120:
        raise ValueError("Duplicate training features")

    if FLAG not in features:
        raise ValueError("Handshake feature missing")

    if "delta_start" not in features:
        raise ValueError("delta_start feature missing")

    return features


# ============================================================
# LOAD AND NORMALIZE FEATURE VALUES
# ============================================================

def load_feature_frame(
    path,
    features,
    with_groups=False
):

    original_columns = pd.read_csv(
        path, nrows=0
    ).columns.tolist()

    normalized = [
        str(col).strip().lower()
        for col in original_columns
    ]

    if len(normalized) != len(set(normalized)):
        raise ValueError(
            f"Duplicate column names: {path.name}"
        )

    lookup = dict(
        zip(normalized, original_columns)
    )

    needed = set(features) | {"label"}

    if with_groups:
        needed.update(GROUP_COLS)

    # Generate handshake flag if necessary.
    if FLAG not in lookup:
        needed.remove(FLAG)

    missing = needed - set(lookup)

    if missing:
        raise ValueError(
            f"{path.name}: missing features "
            f"{sorted(missing)}"
        )

    selected = [
        lookup[col]
        for col in needed
    ]

    raw = pd.read_csv(
        path,
        usecols=selected,
        low_memory=False
    )

    raw.columns = [
        str(c).strip().lower()
        for c in raw.columns
    ]

    # Detect incomplete TCP handshakes.
    incomplete = (
        raw["delta_start"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .eq("not a complete handshake")
        .fillna(False)
    )

    if FLAG not in raw:

        raw[FLAG] = incomplete.astype("int8")

    else:

        flag_values = pd.to_numeric(
            raw[FLAG],
            errors="coerce"
        )

        if (
            flag_values.isna().any()
            or not flag_values.isin([0, 1]).all()
        ):
            raise ValueError(
                f"{path.name}: invalid handshake flag"
            )

        if (incomplete & flag_values.ne(1)).any():
            raise ValueError(
                f"{path.name}: contradictory handshake flag"
            )

    # Match training preprocessing exactly.
    numeric_columns = {}

    for col in features:

        values = raw[col]

        if col == "delta_start":
            values = values.mask(incomplete)

        numeric_columns[col] = pd.to_numeric(
            values,
            errors="coerce"
        )

    frame = pd.DataFrame(
        numeric_columns,
        columns=features
    )

    # Original training used float32.
    frame = (
        frame.replace([np.inf, -np.inf], 0)
        .astype("float32")
    )

    frame["label"] = (
        raw["label"]
        .astype("string")
        .str.strip()
        .astype(str)
        .to_numpy()
    )

    if with_groups:

        for col in GROUP_COLS:
            if col not in frame:
                frame[col] = raw[col].to_numpy()

    return frame


# ============================================================
# HASH AND DUPLICATE UTILITIES
# ============================================================

def feature_hash(frame, features):

    return pd.util.hash_pandas_object(
        frame[features],
        index=False
    ).to_numpy(dtype="uint64")


def remove_duplicates(frame, features, name):

    before = len(frame)

    result = (
        frame.drop_duplicates(
            subset=features + ["label"]
        )
        .reset_index(drop=True)
    )

    print(
        f"{name}: {before:,} -> {len(result):,} "
        f"(removed {before - len(result):,})"
    )

    return result


# ============================================================
# RECREATE CONNECTION GROUPS
# ============================================================

def conversation_ids(frame):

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

    av = a.to_numpy()
    bv = b.to_numpy()

    left = np.where(av <= bv, av, bv)
    right = np.where(av <= bv, bv, av)

    protocol = (
        frame["protocol"]
        .astype(str)
        .to_numpy()
    )

    return pd.Series(
        left + "|" + right + "|" + protocol
    )


# ============================================================
# RECONSTRUCT ACTUAL TRAINING RECORDS
# ============================================================

def reconstruct_training(features):

    created_train_parts = []
    created_validation_parts = []
    all_created_hashes = []

    print("\n=== RECONSTRUCTING CREATED_DATA SPLIT ===")

    for stem, canonical_label in CREATED_LABELS.items():

        path = source_file(CREATED, stem)

        df = load_feature_frame(
            path,
            features,
            with_groups=True
        )

        # Same label mapping as the original training.
        df["label"] = canonical_label

        df = remove_duplicates(
            df,
            features,
            stem
        )

        all_created_hashes.append(
            feature_hash(df, features)
        )

        groups = conversation_ids(df)

        if groups.nunique() < 2:
            raise ValueError(
                f"{stem}: insufficient connection groups"
            )

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=HOLDOUT_FRACTION,
            random_state=SEED
        )

        train_idx, validation_idx = next(
            splitter.split(
                df,
                groups=groups
            )
        )

        columns = features + ["label"]

        train_part = (
            df.iloc[train_idx][columns].copy()
        )

        validation_part = (
            df.iloc[validation_idx][columns].copy()
        )

        created_train_parts.append(train_part)
        created_validation_parts.append(validation_part)

        print(
            f"  {stem}: "
            f"train={len(train_part):,}, "
            f"development_holdout={len(validation_part):,}"
        )

    created_train = pd.concat(
        created_train_parts,
        ignore_index=True
    )

    created_validation = pd.concat(
        created_validation_parts,
        ignore_index=True
    )

    # Original training removed Created_Data training
    # vectors matching the development holdout.
    validation_hashes = np.unique(
        feature_hash(
            created_validation,
            features
        )
    )

    overlap = np.isin(
        feature_hash(
            created_train,
            features
        ),
        validation_hashes
    )

    created_train = (
        created_train.loc[~overlap]
        .reset_index(drop=True)
    )

    print(
        "Created training rows removed due to "
        f"development-holdout overlap: {int(overlap.sum()):,}"
    )

    # --------------------------------------------------------
    # Load historical combined master files
    # --------------------------------------------------------

    print("\n=== RECONSTRUCTING MASTER TRAINING DATA ===")

    benign_path = (
        MASTER / "Combined_Benign_Master_with_handshake.csv"
    )

    attack_path = (
        MASTER / "Combined_AttackName_Master_with_handshake.csv"
    )

    benign = load_feature_frame(
        benign_path,
        features
    )

    attack = load_feature_frame(
        attack_path,
        features
    )

    benign["label"] = "Benign"

    # Original script mapped generic Hydra SSH Attack
    # records to Brute_Force_SSH in memory.
    generic = (
        attack["label"]
        .str.casefold()
        .eq("attack")
    )

    attack.loc[
        generic,
        "label"
    ] = "Brute_Force_SSH"

    print(
        "Generic Hydra labels mapped:",
        int(generic.sum())
    )

    master = pd.concat(
        [benign, attack],
        ignore_index=True
    )

    # Original script removed master rows that
    # matched ANY Created_Data feature vector.
    all_created = np.unique(
        np.concatenate(all_created_hashes)
    )

    overlap = np.isin(
        feature_hash(master, features),
        all_created
    )

    master = (
        master.loc[~overlap]
        .reset_index(drop=True)
    )

    print(
        "Master rows excluded due to Created_Data:",
        int(overlap.sum())
    )

    master = remove_duplicates(
        master,
        features,
        "Beningtest master"
    )

    # --------------------------------------------------------
    # Rebuild full training dataset
    # --------------------------------------------------------

    training = pd.concat(
        [master, created_train],
        ignore_index=True
    )

    training = remove_duplicates(
        training,
        features,
        "Full reconstructed training"
    )

    print(
        "\nReconstructed training rows:",
        f"{len(training):,}"
    )

    # This was the reported training size
    # from the previous actual model run.
    if len(training) != 550_583:
        raise ValueError(
            f"Reconstructed {len(training):,} training rows, "
            "but the earlier model used 550,583. "
            "The input files or training logic may "
            "have changed. Resolve this before using "
            "the overlap results."
        )

    return (
        training,
        master,
        created_train,
        created_validation
    )


# ============================================================
# CONFIRM EXACT FEATURE MATCHES
# ============================================================

def exact_overlap(
    test,
    reference,
    features,
    reference_hashes=None
):

    test_hashes = feature_hash(
        test,
        features
    )

    if reference_hashes is None:

        reference_hashes = feature_hash(
            reference,
            features
        )

    # Fast hash-based candidate search.
    candidates = np.isin(
        test_hashes,
        np.unique(reference_hashes)
    )

    result = np.zeros(
        len(test),
        dtype=bool
    )

    if not candidates.any():
        return result

    indices = np.flatnonzero(candidates)

    reference_candidates = np.isin(
        reference_hashes,
        np.unique(test_hashes[indices])
    )

    left = (
        test.iloc[indices][features]
        .copy()
    )

    left["__row_id"] = indices

    right = (
        reference.loc[
            reference_candidates,
            features
        ]
        .drop_duplicates()
        .copy()
    )

    right["__found"] = True

    # Confirm equality on all 120 actual columns,
    # not merely matching 64-bit hash values.
    checked = left.merge(
        right,
        on=features,
        how="left",
        sort=False,
        validate="many_to_one"
    )

    matched_indices = (
        checked["__row_id"]
        .to_numpy(dtype=int)
    )

    result[matched_indices] = (
        checked["__found"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    return result


# ============================================================
# FINAL DATASET OVERLAP AUDIT
# ============================================================

def main():

    print("=" * 65)
    print("FINAL TEST VS TRAINING OVERLAP CHECK")
    print("READ ONLY - NO RETRAINING")
    print("=" * 65)

    features = read_features()

    for filename in FINAL_LABELS:

        if not (FINAL / filename).is_file():
            raise FileNotFoundError(
                FINAL / filename
            )

    print(
        "Comparing the exact 120 training features "
        "using float32 preprocessing."
    )

    (
        training,
        master,
        created_train,
        created_validation
    ) = reconstruct_training(features)

    training_hash = feature_hash(
        training, features
    )

    master_hash = feature_hash(
        master, features
    )

    created_hash = feature_hash(
        created_train, features
    )

    validation_hash = feature_hash(
        created_validation, features
    )

    summary_rows = []
    row_reports = []

    print("\n=== CHECKING FINAL TEST CSV FILES ===")

    for filename, label in FINAL_LABELS.items():

        path = FINAL / filename

        test = load_feature_frame(
            path,
            features
        )

        # Compare to rows ACTUALLY used for training.
        in_training = exact_overlap(
            test,
            training,
            features,
            training_hash
        )

        in_master = exact_overlap(
            test,
            master,
            features,
            master_hash
        )

        in_created = exact_overlap(
            test,
            created_train,
            features,
            created_hash
        )

        # Earlier Created_Data 20% development holdout.
        # These rows were not directly used to fit
        # the earlier model.
        in_created_validation = exact_overlap(
            test,
            created_validation,
            features,
            validation_hash
        )

        duplicated_patterns = (
            test.duplicated(
                subset=features,
                keep=False
            )
            .to_numpy()
        )

        total = len(test)
        matched = int(in_training.sum())

        print(
            f"\n{filename}"
            f"\n  Total rows: {total:,}"
            f"\n  Training matches: {matched:,}"
            f"\n  Overlap percentage: "
            f"{100 * matched / total:.4f}%"
            f"\n  Earlier development-holdout matches: "
            f"{int(in_created_validation.sum()):,}"
        )

        summary_rows.append({

            "file": filename,

            "label": label,

            "final_rows": total,

            "exact_matches_to_actual_training":
                matched,

            "exact_matches_to_master_training":
                int(in_master.sum()),

            "exact_matches_to_created_training":
                int(in_created.sum()),

            "matches_to_created_development_holdout":
                int(in_created_validation.sum()),

            "repeated_feature_pattern_rows_within_final":
                int(duplicated_patterns.sum()),

            "rows_without_exact_training_match":
                total - matched,

            "training_match_percent":
                round(
                    100 * matched / total,
                    6
                )
        })

        row_reports.append(
            pd.DataFrame({

                "source_file": filename,

                "source_csv_data_row_1_based":
                    np.arange(1, total + 1),

                "actual_capture_label": label,

                "exact_training_overlap":
                    in_training,

                "matches_master_training":
                    in_master,

                "matches_created_training":
                    in_created,

                "matches_created_20pct_development_holdout":
                    in_created_validation,

                "same_feature_pattern_repeated_within_final_file":
                    duplicated_patterns
            })
        )

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    REPORT.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = pd.DataFrame(
        summary_rows
    )

    details = pd.concat(
        row_reports,
        ignore_index=True
    )

    summary.to_csv(
        REPORT / "training_overlap_summary.csv",
        index=False
    )

    details.to_csv(
        REPORT / "training_overlap_rows.csv",
        index=False
    )

    total_matches = int(
        summary[
            "exact_matches_to_actual_training"
        ].sum()
    )

    total_rows = int(
        summary["final_rows"].sum()
    )

    print("\n" + "=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    print(
        f"Exact training matches: "
        f"{total_matches:,}/{total_rows:,}"
    )

    print(
        f"Overall overlap percentage: "
        f"{100 * total_matches / total_rows:.4f}%"
    )

    notes = (
        "Training/test feature-overlap audit.\n\n"

        "The earlier model training was reconstructed "
        "using GroupShuffleSplit with random_state=42, "
        "test_size=0.20, duplicate removal, and the "
        "original master-data overlap filtering.\n"

        "All 120 feature values were normalized with "
        "float32 preprocessing before comparison.\n"

        "Hash candidates were confirmed using equality "
        "across the 120 feature columns.\n"

        "Matching feature vectors do not necessarily "
        "represent the same physical TCP connection.\n"

        "Matches to the previous 20% development "
        "holdout are reported separately.\n"

        "Reconstruction assumes the training-source "
        "files and split logic have not changed.\n"

        "No CSV files or models were modified.\n"
    )

    (
        REPORT / "training_overlap_notes.txt"
    ).write_text(
        notes,
        encoding="utf-8"
    )

    print("\nReports saved in:")
    print(REPORT)

    print("\nFiles generated:")
    print("  training_overlap_summary.csv")
    print("  training_overlap_rows.csv")
    print("  training_overlap_notes.txt")

    print("\nOriginal models and CSVs were NOT modified.")


if __name__ == "__main__":
    main()
