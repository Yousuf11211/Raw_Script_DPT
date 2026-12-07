

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import sklearn

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Import previously implemented training, evaluation,
# feature importance and confusion matrix functions.

import run_four_experiments as base


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

ROOT = Path(__file__).resolve().parent

PREVIOUS_EXPERIMENTS = ROOT / "Experiments"

OUTPUT = ROOT / "Experiments_Matched"

HANDSHAKE = "delta_start_incomplete_handshake"

DELTA = "delta_start"

BENIGN = "Benign"

META = [
    "__label",
    "__source",
    "__file",
    "__row",
    "__hash"
]

SHARED_CLASSES = {
    "Benign",
    "Brute_Force_SSH",
    "DoS_Slowloris"
}

EXPECTED_HISTORICAL_ROWS = 400000

EXPECTED_TEST_ROWS = 68765

EXPECTED_REPLACEMENTS = {
    "Benign": 4391,
    "Brute_Force_SSH": 199,
    "DoS_Slowloris": 31
}

EXPECTED_TEST_CLASSES = {
    "Benign": 120,
    "Brute_Force_SSH": 10,
    "DoS_SYN_Flood": 3000,
    "DoS_Slowloris": 98,
    "PortScan": 65537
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


def save_json(path, data):

    base.dump(path, data)


def class_counts(df):

    return base.counts(df["__label"])


def read_manifest(path):

    require(
        path.is_file(),
        f"Manifest not found: {path}"
    )

    df = pd.read_csv(
        path,
        usecols=META,
        dtype={
            "__label": str,
            "__source": str,
            "__file": str,
            "__row": np.int64,
            "__hash": str
        }
    )

    # Preserve the exact unsigned 64-bit fingerprint.
    # Do not convert fingerprints to floating point.

    df["__hash"] = df["__hash"].astype(
        np.uint64
    )

    require(
        not df[META].isna().any().any(),
        f"Missing manifest metadata: {path}"
    )

    require(
        not df.duplicated(
            ["__file", "__row"]
        ).any(),
        f"Repeated source-row identifiers: {path}"
    )

    return df[META].reset_index(drop=True)


def compare_manifests(a, b, message):

    try:

        pd.testing.assert_frame_equal(
            a[META].reset_index(drop=True),
            b[META].reset_index(drop=True),
            check_dtype=False
        )

    except AssertionError as exc:

        raise RuntimeError(message) from exc


# ============================================================
# LOAD ORIGINAL EXPERIMENT CONFIGURATION
# ============================================================

def load_configuration():

    path = (
        PREVIOUS_EXPERIMENTS
        / "run_configuration.json"
    )

    require(
        path.is_file(),
        f"Missing configuration: {path}"
    )

    configuration = read_json(path)

    settings = configuration["configuration"]

    require(
        not settings.get(
            "allow_test_overlap",
            False
        ),
        "Original experiments permitted test overlap."
    )

    args = argparse.Namespace(
        **settings
    )

    args.protocol = "matched_replacement"

    args.root = ROOT

    args.output = str(OUTPUT)

    args.allow_test_overlap = False

    # Preserve the previous experiment's settings.

    require(
        args.seed == SEED,
        "Unexpected original random seed."
    )

    require(
        args.single_rounds == 200,
        "Unexpected single-stage boosting rounds."
    )

    require(
        args.binary_rounds == 150,
        "Unexpected binary boosting rounds."
    )

    require(
        args.multi_rounds == 200,
        "Unexpected multiclass boosting rounds."
    )

    return args, configuration


# ============================================================
# CHECK SOFTWARE VERSIONS
# ============================================================

def check_versions(previous_configuration):

    current = {
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "xgboost": xgb.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": matplotlib.__version__
    }

    previous = previous_configuration.get(
        "versions",
        {}
    )

    differences = {}

    for key, version in current.items():

        if key in previous:

            if previous[key] != version:

                differences[key] = {
                    "previous": previous[key],
                    "current": version
                }

    if differences:

        print(
            "\nWARNING: Software version differences detected."
        )

        print(
            json.dumps(
                differences,
                indent=2
            )
        )

        print(
            "Use the same Python environment as A-D "
            "for the strongest reproducibility."
        )

    return {
        "previous": previous,
        "current": current,
        "differences": differences
    }


# ============================================================
# LOAD EXACT FEATURE LIST FROM ORIGINAL EXPERIMENT
# ============================================================

def load_features():

    features = read_json(
        PREVIOUS_EXPERIMENTS
        / "features_used.json"
    )

    require(
        isinstance(features, list),
        "Expected a JSON feature list."
    )

    require(
        len(features) == 120,
        "Expected exactly 120 features."
    )

    require(
        len(set(features)) == 120,
        "Duplicate names in feature list."
    )

    require(
        HANDSHAKE in features,
        "Handshake indicator is missing."
    )

    require(
        DELTA in features,
        "delta_start is missing."
    )

    require(
        "label" not in features,
        "Label leakage detected in feature list."
    )

    # Confirm that all four previous experiments
    # used the same feature definitions and ordering.

    for name in "ABCD":

        other = read_json(
            PREVIOUS_EXPERIMENTS
            / f"Experiment {name}"
            / "features_used.json"
        )

        require(
            features == other,
            f"Feature ordering mismatch in Experiment {name}."
        )

    print(
        f"\nVerified {len(features)} ordered features."
    )

    return features


# ============================================================
# LOAD PREVIOUS MANIFESTS
# ============================================================

def load_previous_manifests():

    manifests = {}

    for name in "ABCD":

        path = (
            PREVIOUS_EXPERIMENTS
            / f"Experiment {name}"
            / "training_row_manifest.csv.gz"
        )

        manifests[name] = read_manifest(path)

        print(
            f"Experiment {name}: "
            f"{len(manifests[name]):,} training records"
        )

    a = manifests["A"]

    b = manifests["B"]

    c = manifests["C"]

    d = manifests["D"]

    # A and B must contain exactly the same records.

    compare_manifests(
        a,
        b,
        "Experiments A and B do not have identical "
        "training manifests."
    )

    # C and D must contain exactly the same records.

    compare_manifests(
        c,
        d,
        "Experiments C and D do not have identical "
        "training manifests."
    )

    require(
        len(a) == EXPECTED_HISTORICAL_ROWS,
        "Experiment A does not contain 400,000 rows."
    )

    require(
        set(a["__source"]) == {"historical"},
        "Experiment A is not historical-only."
    )

    historical_from_c = c.loc[
        c["__source"] == "historical"
    ].reset_index(drop=True)

    compare_manifests(
        a,
        historical_from_c,
        "The historical portion of C differs from A."
    )

    require(
        not a["__hash"].duplicated().any(),
        "Duplicate fingerprints in Experiment A."
    )

    require(
        not c["__hash"].duplicated().any(),
        "Duplicate fingerprints in Experiment C."
    )

    lab = c.loc[
        c["__source"] == "lab"
    ].copy()

    lab = lab.reset_index(drop=True)

    print(
        "\nPrevious training manifests verified."
    )

    return a, lab


# ============================================================
# CREATE MATCHED DATASET MANIFEST
# ============================================================

def create_matched_manifest(
    historical,
    laboratory
):

    historical_classes = set(
        historical["__label"]
    )

    # Only introduce laboratory records whose classes
    # were already represented in historical training.

    replacement = laboratory.loc[
        laboratory["__label"].isin(
            historical_classes
        )
    ].copy()

    replacement = replacement.reset_index(
        drop=True
    )

    actual_replacements = class_counts(
        replacement
    )

    require(
        actual_replacements
        == EXPECTED_REPLACEMENTS,
        "Unexpected laboratory replacement counts: "
        f"{actual_replacements}"
    )

    require(
        set(replacement["__label"])
        == SHARED_CLASSES,
        "Unexpected replacement classes."
    )

    require(
        not replacement["__hash"].isin(
            historical["__hash"]
        ).any(),
        "Historical/laboratory replacement overlap."
    )

    rng = np.random.default_rng(SEED)

    removed_indices = []

    composition = []

    # Replace historical observations within each class.
    # No oversampling or synthetic records are used.

    for label in sorted(historical_classes):

        hist_indices = historical.index[
            historical["__label"] == label
        ].to_numpy()

        hist_count = len(hist_indices)

        lab_count = int(
            (
                replacement["__label"] == label
            ).sum()
        )

        require(
            lab_count <= hist_count,
            f"Insufficient historical observations "
            f"for replacement class {label}."
        )

        if lab_count > 0:

            selected = rng.choice(
                hist_indices,
                size=lab_count,
                replace=False
            )

            removed_indices.extend(
                selected.tolist()
            )

        composition.append({
            "class": label,

            "original_historical":
                hist_count,

            "historical_removed":
                lab_count,

            "historical_retained":
                hist_count - lab_count,

            "laboratory_added":
                lab_count,

            "matched_total":
                hist_count
        })

    removed = historical.loc[
        sorted(removed_indices)
    ].copy()

    retained = historical.drop(
        index=removed_indices
    ).copy()

    matched = pd.concat(
        [
            retained,
            replacement
        ],
        ignore_index=True
    )

    # ========================================================
    # VERIFY MATCHED DATASET
    # ========================================================

    require(
        len(matched)
        == len(historical),
        "Matched training size differs from baseline."
    )

    require(
        class_counts(matched)
        == class_counts(historical),
        "Matched class frequencies differ from baseline."
    )

    require(
        set(matched["__label"])
        == historical_classes,
        "Matched class vocabulary differs from baseline."
    )

    require(
        not matched["__hash"].duplicated().any(),
        "Duplicate fingerprints in matched training data."
    )

    require(
        "DoS_SYN_Flood" not in set(
            matched["__label"]
        ),
        "Unexpected SYN Flood training records."
    )

    require(
        "PortScan" not in set(
            matched["__label"]
        ),
        "Unexpected PortScan training records."
    )

    composition = pd.DataFrame(
        composition
    )

    print(
        "\nMatched training dataset composition:"
    )

    print(
        composition.to_string(
            index=False
        )
    )

    print(
        f"\nHistorical retained: {len(retained):,}"
    )

    print(
        f"Laboratory added: {len(replacement):,}"
    )

    print(
        f"Total matched training: {len(matched):,}"
    )

    return (
        matched,
        retained,
        removed,
        replacement,
        composition
    )


# ============================================================
# LOAD ORIGINAL FINAL TEST MANIFEST
# ============================================================

def load_test_manifest():

    manifests = {}

    for name in "ABCD":

        path = (
            PREVIOUS_EXPERIMENTS
            / f"Experiment {name}"
            / "all_final_test_predictions.csv"
        )

        manifests[name] = read_manifest(
            path
        )

    test = manifests["A"]

    for name in "BCD":

        compare_manifests(
            test,
            manifests[name],
            f"Final test manifest mismatch "
            f"in Experiment {name}."
        )

    require(
        len(test) == EXPECTED_TEST_ROWS,
        "Unexpected number of final test rows."
    )

    require(
        class_counts(test)
        == EXPECTED_TEST_CLASSES,
        "Final test class distribution differs "
        "from the previous experiments."
    )

    require(
        set(test["__source"]) == {"test"},
        "Incorrect final test source."
    )

    shared_rows = int(
        test["__label"].isin(
            SHARED_CLASSES
        ).sum()
    )

    print(
        f"\nFinal test records: {len(test):,}"
    )

    print(
        f"Shared-class test records: {shared_rows:,}"
    )

    require(
        shared_rows == 228,
        "Expected 228 shared-class test records."
    )

    return test


# ============================================================
# PREPROCESS SELECTED CSV ROWS
# ============================================================

def preprocess_features(chunk, features, path):

    chunk = chunk.copy()

    chunk.columns = [
        base.column(c)
        for c in chunk.columns
    ]

    # Generate handshake marker before converting
    # delta_start into a numerical feature.

    delta = (
        chunk[DELTA]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    marker = delta.eq(
        "not a complete handshake"
    )

    if HANDSHAKE not in chunk.columns:

        chunk[HANDSHAKE] = marker.astype(
            np.float32
        )

    else:

        flag = pd.to_numeric(
            chunk[HANDSHAKE],
            errors="coerce"
        )

        require(
            flag.isin([0, 1]).all(),
            f"Invalid handshake values in {path}."
        )

        require(
            not (
                marker & flag.ne(1)
            ).any(),
            f"Handshake marker conflict in {path}."
        )

        chunk[HANDSHAKE] = flag

    result = {}

    for feature in features:

        numeric = pd.to_numeric(
            chunk[feature],
            errors="coerce"
        )

        with np.errstate(
            over="ignore",
            invalid="ignore"
        ):

            values = numeric.to_numpy(
                dtype=np.float32,
                copy=True
            )

        # Same preprocessing as Experiments A-D.

        values[np.isinf(values)] = 0.0

        values[values == 0] = 0.0

        values[np.isnan(values)] = np.nan

        result[feature] = values

    frame = pd.DataFrame(
        result,
        columns=features
    )

    frame["__hash"] = (
        pd.util.hash_pandas_object(
            frame[features],
            index=False
        )
        .to_numpy(
            dtype=np.uint64
        )
    )

    return frame


# ============================================================
# RECONSTRUCT ONLY THE EXACT ROWS IN THE MANIFEST
#
# This avoids holding the entire historical dataset
# of approximately 48 million flows in memory.
# ============================================================

def reconstruct_rows(
    manifest,
    features,
    source_audit,
    args,
    description
):

    print(
        f"\n===== Reconstructing {description} ====="
    )

    frames = []

    total_loaded = 0

    verified_files = []

    for filename, selected in manifest.groupby(
        "__file",
        sort=False
    ):

        path = (
            ROOT / filename
        ).resolve()

        require(
            path.is_file(),
            f"Source CSV not found: {path}"
        )

        require(
            path.is_relative_to(ROOT),
            f"Unexpected source path: {path}"
        )

        require(
            filename in source_audit,
            f"No previous audit found for {filename}."
        )

        audit = source_audit[filename]

        require(
            set(selected["__source"])
            == {audit["source"]},
            f"Source mismatch for {filename}."
        )

        # ----------------------------------------------------
        # Confirm that the original CSV has not changed.
        # ----------------------------------------------------

        current_sha = base.sha256(
            path
        )

        require(
            current_sha == audit["sha256"],
            f"Source CSV has changed since A-D: {filename}"
        )

        selected = selected.sort_values(
            "__row"
        ).reset_index(
            drop=True
        )

        rows = selected[
            "__row"
        ].to_numpy(
            dtype=np.int64
        )

        require(
            len(rows) > 0
            and rows.min() >= 1,
            f"Invalid row identifiers: {filename}"
        )

        require(
            rows.max() <= audit["raw_rows"],
            f"Manifest row exceeds original CSV size: "
            f"{filename}"
        )

        header = pd.read_csv(
            path,
            nrows=0,
            encoding="utf-8-sig"
        ).columns.tolist()

        column_map = {
            base.column(c): c
            for c in header
        }

        require(
            len(column_map) == len(header),
            f"Duplicate normalized column names: {filename}"
        )

        missing = [
            f for f in features
            if f not in column_map
            and f != HANDSHAKE
        ]

        require(
            not missing,
            f"Missing required features in "
            f"{filename}: {missing}"
        )

        label_column = audit[
            "label_column"
        ]

        override = audit.get(
            "override"
        )

        use_columns = [
            column_map[f]
            for f in features
            if f in column_map
        ]

        if label_column:

            require(
                label_column in column_map,
                f"Missing label column: {filename}"
            )

            use_columns.append(
                column_map[label_column]
            )

        else:

            require(
                isinstance(override, str),
                f"Cannot identify labels in {filename}."
            )

        file_loaded = 0

        offset = 0

        reader = pd.read_csv(
            path,
            usecols=use_columns,
            chunksize=args.chunk_size,
            dtype=str,
            encoding="utf-8-sig",
            low_memory=False
        )

        with reader:

            for chunk in reader:

                n = len(chunk)

                # Manifest row numbers are 1-based.
                # Internally, pandas iloc is 0-based.

                first = np.searchsorted(
                    rows,
                    offset + 1,
                    side="left"
                )

                last = np.searchsorted(
                    rows,
                    offset + n,
                    side="right"
                )

                if last > first:

                    expected = selected.iloc[
                        first:last
                    ].reset_index(
                        drop=True
                    )

                    row_positions = (
                        rows[first:last]
                        - offset
                        - 1
                    )

                    subset = chunk.iloc[
                        row_positions
                    ].copy()

                    subset.columns = [
                        base.column(c)
                        for c in subset.columns
                    ]

                    # Validate the actual CSV labels against
                    # the labels used in the original run.

                    if label_column:

                        raw_labels = (
                            subset[label_column]
                            .fillna("")
                            .astype(str)
                            .str.strip()
                        )

                    else:

                        raw_labels = pd.Series(
                            [override] * len(subset),
                            index=subset.index
                        )

                    labels, _ = base.normalize_labels(
                        raw_labels,

                        audit.get("filename_class"),

                        override,

                        path,

                        strict_filename=(
                            audit["source"]
                            != "historical"
                        )
                    )

                    require(
                        np.array_equal(
                            labels.to_numpy(),
                            expected["__label"].to_numpy()
                        ),
                        f"Ground-truth label mismatch: "
                        f"{filename}"
                    )

                    # Preprocess only selected rows.

                    frame = preprocess_features(
                        subset,
                        features,
                        path
                    )

                    expected_hash = expected[
                        "__hash"
                    ].to_numpy(
                        dtype=np.uint64
                    )

                    actual_hash = frame[
                        "__hash"
                    ].to_numpy(
                        dtype=np.uint64
                    )

                    # If numeric conversion behaves differently
                    # on a subset, reproduce conversion using
                    # the complete original CSV chunk.

                    if not np.array_equal(
                        actual_hash,
                        expected_hash
                    ):

                        full_frame = preprocess_features(
                            chunk,
                            features,
                            path
                        )

                        frame = full_frame.iloc[
                            row_positions
                        ].reset_index(
                            drop=True
                        )

                        actual_hash = frame[
                            "__hash"
                        ].to_numpy(
                            dtype=np.uint64
                        )

                    # Strictly verify every selected row.

                    require(
                        np.array_equal(
                            actual_hash,
                            expected_hash
                        ),
                        f"Feature fingerprint mismatch in "
                        f"{filename}. Check the original "
                        "CSV, preprocessing and pandas version."
                    )

                    for field in META:

                        if field != "__hash":

                            frame[field] = expected[
                                field
                            ].to_numpy()

                    frames.append(
                        frame[features + META]
                    )

                    file_loaded += len(frame)

                    total_loaded += len(frame)

                offset += n

                # No need to parse further after recovering
                # every requested record from this file.

                if offset >= rows[-1]:
                    break

        require(
            file_loaded == len(selected),
            f"Could not reconstruct all requested "
            f"rows from {filename}."
        )

        verified_files.append({
            "file": filename,
            "sha256": current_sha,
            "reconstructed_rows": file_loaded,
            "fingerprints_verified": True
        })

        print(
            f"  {filename}: "
            f"{file_loaded:,} verified rows",
            flush=True
        )

    require(
        total_loaded == len(manifest),
        f"Incorrect reconstructed row count: {description}"
    )

    recovered = pd.concat(
        frames,
        ignore_index=True
    )

    # Restore the exact manifest row ordering.

    recovered = manifest[META].merge(
        recovered,
        on=META,
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True
    )

    require(
        recovered["_merge"].eq("both").all(),
        "Manifest reconstruction was incomplete."
    )

    recovered = recovered.drop(
        columns="_merge"
    )

    recovered = recovered[
        features + META
    ].reset_index(
        drop=True
    )

    compare_manifests(
        manifest,
        recovered,
        f"Reconstructed manifest mismatch: {description}"
    )

    print(
        f"\nCompleted {description}: "
        f"{len(recovered):,} verified records."
    )

    return recovered, verified_files


# ============================================================
# DATA INTEGRITY CHECK
# ============================================================

def verify_integrity(
    historical_manifest,
    matched,
    test,
    features,
    retained,
    removed,
    replacement
):

    overlap = matched[
        "__hash"
    ].isin(
        test["__hash"]
    )

    conflict_pairs = test[
        ["__hash", "__label"]
    ].drop_duplicates()

    test_conflicts = conflict_pairs.loc[
        conflict_pairs["__hash"].duplicated(
            keep=False
        ),
        "__hash"
    ].nunique()

    report = {
        "original_historical_rows":
            len(historical_manifest),

        "matched_training_rows":
            len(matched),

        "historical_rows_retained":
            len(retained),

        "historical_rows_removed":
            len(removed),

        "laboratory_rows_added":
            len(replacement),

        "laboratory_replacement_classes":
            class_counts(replacement),

        "original_class_distribution":
            class_counts(historical_manifest),

        "matched_class_distribution":
            class_counts(matched),

        "same_total_training_size":
            len(matched)
            == len(historical_manifest),

        "same_class_distribution":
            class_counts(matched)
            == class_counts(historical_manifest),

        "same_class_vocabulary":
            set(matched["__label"])
            == set(
                historical_manifest["__label"]
            ),

        "feature_count":
            len(features),

        "training_duplicate_fingerprints":
            int(
                matched["__hash"].duplicated().sum()
            ),

        "training_rows_matching_test":
            int(overlap.sum()),

        "final_test_rows":
            len(test),

        "final_test_classes":
            class_counts(test),

        "final_test_duplicate_excess_rows":
            int(
                test["__hash"].duplicated().sum()
            ),

        "conflicting_test_fingerprints":
            int(test_conflicts),

        "shared_test_classes":
            sorted(SHARED_CLASSES),

        "shared_test_rows":
            int(
                test["__label"].isin(
                    SHARED_CLASSES
                ).sum()
            ),

        "lab_only_classes_excluded": [
            "DoS_SYN_Flood",
            "PortScan"
        ],

        "follow_up_experiment":
            True,

        "test_previously_examined":
            True,

        "final_test_used_for_training":
            False,

        "evaluation_note":
            "The previously examined final test dataset "
            "is reused for a follow-up comparison. "
            "This is not a newly collected confirmation "
            "test.",

        "provenance_note":
            "Source file checksums and numerical feature "
            "fingerprints were verified against the "
            "original experiment manifests."
    }

    save_json(
        OUTPUT / "data_integrity_report.json",
        report
    )

    require(
        report["same_total_training_size"],
        "Training size mismatch."
    )

    require(
        report["same_class_distribution"],
        "Training class distribution mismatch."
    )

    require(
        report["same_class_vocabulary"],
        "Class vocabulary mismatch."
    )

    require(
        report["training_duplicate_fingerprints"] == 0,
        "Duplicate training fingerprints detected."
    )

    require(
        report["training_rows_matching_test"] == 0,
        "Training and test fingerprint overlap detected."
    )

    require(
        report["conflicting_test_fingerprints"] == 0,
        "Conflicting labels in final test dataset."
    )

    require(
        len(features) == 120,
        "Unexpected feature count."
    )

    print(
        "\n===== DATA INTEGRITY VERIFIED ====="
    )

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    return report


# ============================================================
# VERIFY THAT MODEL CONFIGURATIONS MATCH A AND B
# ============================================================

def verify_model_configuration(args):

    configurations = [

        (
            "A/single-stage",
            "A",
            "single_stage_model",
            args.single_rounds,
            "multi:softprob"
        ),

        (
            "B/binary",
            "B",
            "binary_gatekeeper",
            args.binary_rounds,
            "binary:logistic"
        ),

        (
            "B/multiclass",
            "B",
            "multiclass_attack_model",
            args.multi_rounds,
            "multi:softprob"
        )
    ]

    for title, name, folder, rounds, objective in configurations:

        path = (
            PREVIOUS_EXPERIMENTS
            / f"Experiment {name}"
            / folder
            / "training_info.json"
        )

        info = read_json(path)

        params = info[
            "parameters"
        ]

        expected = {
            "objective": objective,
            "max_depth": 6,
            "eta": 0.08,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "seed": args.seed,
            "nthread": args.threads
        }

        for key, value in expected.items():

            require(
                params.get(key) == value,
                f"Model parameter mismatch: "
                f"{title}, {key}"
            )

        require(
            info["rounds"] == rounds,
            f"Boosting-round mismatch: {title}"
        )

        require(
            "sqrt" in info.get(
                "weight_rule",
                ""
            ),
            f"Unexpected sample weighting: {title}"
        )

    print(
        "\nOriginal model configurations verified."
    )


# ============================================================
# SAVE COMPARISON TABLES
# ============================================================

def save_comparisons(new_results):

    old_summary = pd.read_csv(
        PREVIOUS_EXPERIMENTS
        / "all_experiments_summary.csv"
    )

    new_summary = pd.DataFrame(
        new_results
    )

    old_summary[
        "follow_up_experiment"
    ] = False

    new_summary[
        "follow_up_experiment"
    ] = True

    new_summary[
        "exploratory_test_overlap"
    ] = False

    combined = pd.concat(
        [
            old_summary,
            new_summary
        ],
        ignore_index=True
    )

    combined.to_csv(
        OUTPUT / "all_experiments_summary.csv",
        index=False
    )

    end = combined.loc[
        combined["task"] == "end_to_end"
    ].copy()

    end.to_csv(
        OUTPUT
        / "all_six_experiments_comparison.csv",
        index=False
    )

    end.loc[
        end["subset"] == "shared_class_test"
    ].to_csv(
        OUTPUT
        / "shared_class_comparison.csv",
        index=False
    )

    end.loc[
        end["subset"] == "full_test"
    ].to_csv(
        OUTPUT
        / "full_test_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # Calculate differences in percentage points.
    # --------------------------------------------------------

    contrasts = [

        (
            "A",
            "C",
            "Unmatched laboratory addition: single-stage"
        ),

        (
            "B",
            "D",
            "Unmatched laboratory addition: two-stage"
        ),

        (
            "A",
            "E",
            "Matched laboratory replacement: single-stage"
        ),

        (
            "B",
            "F",
            "Matched laboratory replacement: two-stage"
        ),

        (
            "A",
            "B",
            "Architecture: historical training"
        ),

        (
            "C",
            "D",
            "Architecture: combined training"
        ),

        (
            "E",
            "F",
            "Architecture: matched combined training"
        )
    ]

    differences = []

    for subset, group in end.groupby(
        "subset"
    ):

        values = group.set_index(
            "experiment"
        )

        for first, second, description in contrasts:

            if first not in values.index:
                continue

            if second not in values.index:
                continue

            a = values.loc[first]

            b = values.loc[second]

            differences.append({

                "subset":
                    subset,

                "comparison":
                    f"{second} minus {first}",

                "description":
                    description,

                "accuracy_difference_pp":
                    100 * (
                        b["accuracy"]
                        - a["accuracy"]
                    ),

                "macro_f1_difference_pp":
                    100 * (
                        b["macro_f1"]
                        - a["macro_f1"]
                    ),

                "macro_f1_union_difference_pp":
                    100 * (
                        b["macro_f1_union"]
                        - a["macro_f1_union"]
                    ),

                "balanced_accuracy_difference_pp":
                    100 * (
                        b["balanced_accuracy"]
                        - a["balanced_accuracy"]
                    ),

                "error_count_difference":
                    int(
                        b["errors"]
                        - a["errors"]
                    )
            })

    pd.DataFrame(
        differences
    ).to_csv(
        OUTPUT
        / "comparison_differences_percentage_points.csv",
        index=False
    )

    return end


# ============================================================
# SAVE PER-CLASS COMPARISONS
# ============================================================

def save_per_class_comparison():

    results = []

    binary_results = []

    for name in "ABCDEF":

        experiment_root = (

            PREVIOUS_EXPERIMENTS

            if name in "ABCD"

            else OUTPUT
        )

        experiment = (
            experiment_root
            / f"Experiment {name}"
        )

        for subset in [
            "full_test",
            "shared_class_test",
            "unique_feature_test"
        ]:

            path = (
                experiment
                / subset
                / "end_to_end"
                / "per_class_metrics.csv"
            )

            df = pd.read_csv(
                path
            )

            # Report classes actually represented in
            # the evaluation subset.

            df = df.loc[
                df["support"] > 0
            ].copy()

            df.insert(
                0,
                "experiment",
                name
            )

            df.insert(
                1,
                "subset",
                subset
            )

            results.append(df)

            binary = read_json(
                experiment
                / subset
                / "binary_detection"
                / "metrics.json"
            )

            binary_results.append({
                "experiment": name,

                "subset": subset,

                "test_rows":
                    binary["n"],

                "TN":
                    binary["TN"],

                "FP":
                    binary["FP"],

                "FN":
                    binary["FN"],

                "TP":
                    binary["TP"],

                "accuracy":
                    binary["accuracy"],

                "false_positive_rate":
                    binary["false_positive_rate"],

                "attack_recall":
                    binary["attack_recall"],

                "macro_f1":
                    binary[
                        "macro_f1_observed_classes"
                    ]
            })

    pd.concat(
        results,
        ignore_index=True
    ).to_csv(
        OUTPUT / "per_class_comparison.csv",
        index=False
    )

    pd.DataFrame(
        binary_results
    ).to_csv(
        OUTPUT / "binary_detection_comparison.csv",
        index=False
    )


# ============================================================
# CREATE PUBLICATION-QUALITY COMPARISON CHARTS
# ============================================================

def save_comparison_charts(end):

    folder = (
        OUTPUT / "comparison_charts"
    )

    folder.mkdir(
        exist_ok=True
    )

    display_names = {
        "A": "A\nHistorical\nSingle-stage",
        "B": "B\nHistorical\nTwo-stage",
        "C": "C\nCombined\nSingle-stage",
        "D": "D\nCombined\nTwo-stage",
        "E": "E\nMatched\nSingle-stage",
        "F": "F\nMatched\nTwo-stage"
    }

    def plot_comparison(
        data,
        names,
        title,
        filename
    ):

        data = data.set_index(
            "experiment"
        ).loc[names]

        x = np.arange(
            len(names)
        )

        width = 0.35

        fig, ax = plt.subplots(
            figsize=(12, 6.5)
        )

        bars1 = ax.bar(
            x - width / 2,

            data["accuracy"] * 100,

            width,

            label="Accuracy",

            color="#28629A",

            edgecolor="black",

            linewidth=0.65
        )

        bars2 = ax.bar(
            x + width / 2,

            data["macro_f1"] * 100,

            width,

            label="Macro F1-score",

            color="#D18E32",

            edgecolor="black",

            linewidth=0.65
        )

        ax.bar_label(
            bars1,
            fmt="%.2f",
            padding=4,
            fontsize=10
        )

        ax.bar_label(
            bars2,
            fmt="%.2f",
            padding=4,
            fontsize=10
        )

        ax.set_xticks(
            x
        )

        ax.set_xticklabels(
            [
                display_names[n]
                for n in names
            ],
            fontsize=10
        )

        ax.set_ylabel(
            "Performance (%)",
            fontsize=12
        )

        ax.set_ylim(
            0,
            112
        )

        ax.set_title(
            title,
            fontsize=14,
            pad=15
        )

        ax.legend(
            loc="upper center",
            ncol=2,
            fontsize=11
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        ax.set_axisbelow(
            True
        )

        fig.tight_layout()

        fig.savefig(
            folder / f"{filename}.png",
            dpi=300,
            bbox_inches="tight"
        )

        fig.savefig(
            folder / f"{filename}.svg",
            bbox_inches="tight"
        )

        plt.close(fig)

    # --------------------------------------------------------
    # All six experiments
    # --------------------------------------------------------

    for subset, group in end.groupby(
        "subset"
    ):

        plot_comparison(
            group,

            list("ABCDEF"),

            "Comparison of All Six XGBoost Experiments — "
            + subset.replace("_", " "),

            f"all_six_{subset}"
        )

    # --------------------------------------------------------
    # Controlled comparison A, B, E and F
    # --------------------------------------------------------

    shared = end.loc[
        end["subset"] == "shared_class_test"
    ].copy()

    plot_comparison(
        shared,

        ["A", "B", "E", "F"],

        "Matched Training-Data Comparison "
        "on Shared Traffic Classes",

        "matched_controlled_comparison"
    )

    # --------------------------------------------------------
    # Shared-class recall comparison
    # --------------------------------------------------------

    per_class = pd.read_csv(
        OUTPUT / "per_class_comparison.csv"
    )

    per_class = per_class.loc[
        (
            per_class["subset"]
            == "shared_class_test"
        )
        &
        (
            per_class["experiment"].isin(
                ["A", "B", "E", "F"]
            )
        )
    ]

    labels = [
        "Benign",
        "Brute_Force_SSH",
        "DoS_Slowloris"
    ]

    display_labels = [
        "Benign",
        "SSH Brute Force",
        "Slowloris"
    ]

    experiments = [
        "A",
        "B",
        "E",
        "F"
    ]

    colors = [
        "#28629A",
        "#78A6D0",
        "#23876E",
        "#88BFAF"
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6.5)
    )

    x = np.arange(
        len(labels)
    )

    width = 0.19

    for i, name in enumerate(
        experiments
    ):

        values = per_class.loc[
            per_class["experiment"] == name
        ].set_index(
            "class"
        )

        recalls = values.loc[
            labels,
            "recall"
        ].to_numpy() * 100

        bars = ax.bar(
            x + (i - 1.5) * width,

            recalls,

            width,

            label=f"Experiment {name}",

            color=colors[i],

            edgecolor="black",

            linewidth=0.6
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        display_labels,
        fontsize=11
    )

    ax.set_ylabel(
        "Recall (%)",
        fontsize=12
    )

    ax.set_ylim(
        0,
        115
    )

    ax.set_title(
        "Class-Specific Recall Under Matched "
        "Training Conditions",
        fontsize=14
    )

    ax.legend(
        loc="upper center",
        ncol=4
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(
        True
    )

    fig.tight_layout()

    fig.savefig(
        folder / "matched_class_recall.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        folder / "matched_class_recall.svg",
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

def print_results(end):

    for subset in [
        "full_test",
        "shared_class_test",
        "unique_feature_test"
    ]:

        result = end.loc[
            end["subset"] == subset
        ].copy()

        result["accuracy_percent"] = (
            result["accuracy"] * 100
        )

        result["macro_f1_percent"] = (
            result["macro_f1"] * 100
        )

        result["balanced_accuracy_percent"] = (
            result["balanced_accuracy"] * 100
        )

        print(
            f"\n===== {subset.upper()} ====="
        )

        print(
            result[
                [
                    "experiment",
                    "training_rows",
                    "training_attack_classes",
                    "test_rows",
                    "accuracy_percent",
                    "macro_f1_percent",
                    "balanced_accuracy_percent",
                    "errors"
                ]
            ].to_string(
                index=False,
                float_format=lambda v:
                    f"{v:.6f}"
            )
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "MATCHED TRAINING-DATA XGBOOST EXPERIMENTS"
    )

    print(
        "=" * 70
    )

    print(
        f"Project root: {ROOT}"
    )

    require(
        PREVIOUS_EXPERIMENTS.is_dir(),
        "Original Experiments directory not found."
    )

    require(
        not OUTPUT.exists(),
        f"Output already exists: {OUTPUT}. "
        "Rename the existing output directory "
        "before rerunning."
    )

    # --------------------------------------------------------
    # Load original experimental configuration.
    # --------------------------------------------------------

    args, previous_configuration = (
        load_configuration()
    )

    version_report = check_versions(
        previous_configuration
    )

    features = load_features()

    verify_model_configuration(
        args
    )

    # --------------------------------------------------------
    # Load exact original training records.
    # --------------------------------------------------------

    historical, laboratory = (
        load_previous_manifests()
    )

    # --------------------------------------------------------
    # Construct the matched replacement manifest.
    # --------------------------------------------------------

    (
        matched_manifest,
        retained,
        removed,
        replacement,
        composition
    ) = create_matched_manifest(
        historical,
        laboratory
    )

    # --------------------------------------------------------
    # Load exact original final test manifest.
    # --------------------------------------------------------

    test_manifest = load_test_manifest()

    # Reject overlap before reading model features.

    require(
        not matched_manifest[
            "__hash"
        ].isin(
            test_manifest["__hash"]
        ).any(),
        "Matched training manifest overlaps with test."
    )

    # --------------------------------------------------------
    # Read original source-file audit.
    # --------------------------------------------------------

    original_audit = read_json(
        PREVIOUS_EXPERIMENTS
        / "input_file_audit.json"
    )

    source_audit = {

        item["file"]: item

        for item in original_audit[
            "files"
        ]
    }

    # --------------------------------------------------------
    # Create new output directory.
    # Never overwrite A-D or an earlier E-F run.
    # --------------------------------------------------------

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    try:

        save_json(
            OUTPUT / "features_used.json",
            features
        )

        save_json(
            OUTPUT / "run_configuration.json",
            {
                "configuration": vars(args),

                "previous_experiment_configuration":
                    previous_configuration,

                "software_versions":
                    version_report,

                "experiment_protocol":
                    "Matched per-class replacement",

                "training_size":
                    400000,

                "replacement_seed":
                    SEED,

                "replacement_counts":
                    EXPECTED_REPLACEMENTS,

                "primary_evaluation":
                    "shared_class_test",

                "primary_metrics": [
                    "accuracy",
                    "macro_f1_observed_classes",
                    "class_specific_recall",
                    "false_positive_rate"
                ],

                "follow_up_test":
                    True,

                "previous_test_reused":
                    True,

                "no_test_based_early_stopping":
                    True
            }
        )

        composition.to_csv(
            OUTPUT / "training_composition.csv",
            index=False
        )

        matched_manifest.to_csv(
            OUTPUT
            / "matched_training_manifest.csv.gz",
            index=False,
            compression="gzip"
        )

        retained.to_csv(
            OUTPUT
            / "retained_historical_manifest.csv.gz",
            index=False,
            compression="gzip"
        )

        removed.to_csv(
            OUTPUT
            / "removed_historical_manifest.csv.gz",
            index=False,
            compression="gzip"
        )

        replacement.to_csv(
            OUTPUT
            / "laboratory_replacement_manifest.csv.gz",
            index=False,
            compression="gzip"
        )

        test_manifest.to_csv(
            OUTPUT
            / "final_test_manifest.csv.gz",
            index=False,
            compression="gzip"
        )

        # ----------------------------------------------------
        # Reconstruct matched model inputs from original CSVs.
        # ----------------------------------------------------

        matched, training_audit = reconstruct_rows(

            matched_manifest,

            features,

            source_audit,

            args,

            "matched training dataset"
        )

        test, test_audit = reconstruct_rows(

            test_manifest,

            features,

            source_audit,

            args,

            "final test dataset"
        )

        save_json(
            OUTPUT
            / "input_reconstruction_audit.json",

            {
                "training_files":
                    training_audit,

                "test_files":
                    test_audit
            }
        )

        # ----------------------------------------------------
        # Verify final training and test integrity.
        # ----------------------------------------------------

        verify_integrity(

            historical,

            matched,

            test,

            features,

            retained,

            removed,

            replacement
        )

        # ====================================================
        # EXPERIMENT E
        #
        # Matched combined training
        # Single-stage multiclass XGBoost
        # 14 output classes:
        # Benign + 13 historical attack classes
        # ====================================================

        print(
            "\n" + "=" * 70
        )

        print(
            "STARTING EXPERIMENT E"
        )

        print(
            "=" * 70
        )

        results_e = base.experiment(

            name="E",

            architecture="single-stage",

            data_kind="matched historical + laboratory",

            train=matched,

            test=test,

            features=features,

            common=SHARED_CLASSES,

            root=OUTPUT,

            args=args
        )

        pd.DataFrame(
            results_e
        ).to_csv(
            OUTPUT / "experiment_e_summary.csv",
            index=False
        )

        # ====================================================
        # EXPERIMENT F
        #
        # Matched combined training
        # Two-stage XGBoost
        #
        # Stage 1: Benign / Attack
        # Stage 2: 13 historical attack categories
        # ====================================================

        print(
            "\n" + "=" * 70
        )

        print(
            "STARTING EXPERIMENT F"
        )

        print(
            "=" * 70
        )

        results_f = base.experiment(

            name="F",

            architecture="two-stage",

            data_kind="matched historical + laboratory",

            train=matched,

            test=test,

            features=features,

            common=SHARED_CLASSES,

            root=OUTPUT,

            args=args
        )

        pd.DataFrame(
            results_f
        ).to_csv(
            OUTPUT / "experiment_f_summary.csv",
            index=False
        )

        # ----------------------------------------------------
        # Compare all six experiments.
        # ----------------------------------------------------

        new_results = (
            results_e + results_f
        )

        end = save_comparisons(
            new_results
        )

        save_per_class_comparison()

        save_comparison_charts(
            end
        )

        print_results(
            end
        )

        save_json(
            OUTPUT / "COMPLETED.json",
            {
                "status": "completed",

                "experiments_completed": [
                    "E",
                    "F"
                ],

                "models_trained": 3,

                "original_experiments_modified":
                    False,

                "original_source_csvs_modified":
                    False
            }
        )

        print(
            "\n" + "=" * 70
        )

        print(
            "ALL MATCHED EXPERIMENTS COMPLETED"
        )

        print(
            f"Results saved in: {OUTPUT}"
        )

        print(
            "=" * 70
        )

    except Exception as exc:

        save_json(
            OUTPUT / "FAILED.json",
            {
                "error": str(exc),
                "type": type(exc).__name__
            }
        )

        raise


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
