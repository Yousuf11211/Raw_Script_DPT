
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import xgboost as xgb
import sklearn

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    f1_score,
    recall_score
)

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import NullLocator


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

SEED = 42

HANDSHAKE = 'delta_start_incomplete_handshake'
DELTA = 'delta_start'
BENIGN = 'Benign'

CLASSES = [
    'Bot',
    'Brute_Force_FTP',
    'Brute_Force_SSH',
    'Brute_Force_Web',
    'Brute_Force_XSS',
    'DDoS_HOIC',
    'DDoS_LOIC_HTTP',
    'DoS_Golden_Eye',
    'DoS_HULK',
    'DoS_SYN_Flood',
    'DoS_SlowHTTP',
    'DoS_Slowloris',
    'Infiltration',
    'PortScan',
    'SQL_Injection'
]

LABEL_COLS = (
    'attack_name',
    'attackname',
    'attack_label',
    'attacklabel',
    'label',
    'traffic_label',
    'class',
    'category',
    'target'
)

META = [
    '__label',
    '__source',
    '__file',
    '__row',
    '__hash'
]


# ============================================================
# GENERAL HELPER FUNCTIONS
# ============================================================

def norm(s):
    return re.sub(
        r'[^a-z0-9]+',
        '',
        str(s).strip().lower()
    )


def column(s):
    return str(s).strip().lstrip('\ufeff').lower()


ALIASES = {
    norm(x): x
    for x in [BENIGN] + CLASSES
}

ALIASES.update({
    'normal': BENIGN,
    'benignssh': BENIGN,
    'benigntraffic': BENIGN,

    'sshbruteforce': 'Brute_Force_SSH',
    'sshbrute': 'Brute_Force_SSH',
    'hydra': 'Brute_Force_SSH',

    'ftpbruteforce': 'Brute_Force_FTP',
    'ftpbrute': 'Brute_Force_FTP',

    'webbruteforce': 'Brute_Force_Web',
    'bruteforceweb': 'Brute_Force_Web',

    'xssbruteforce': 'Brute_Force_XSS',
    'bruteforcexss': 'Brute_Force_XSS',

    'dosattacksgoldeneye': 'DoS_Golden_Eye',
    'dosattackshulk': 'DoS_HULK',
    'dosattacksslowloris': 'DoS_Slowloris',
    'dosattacksslowhttptest': 'DoS_SlowHTTP',
    'dosslowhttptest': 'DoS_SlowHTTP',

    'ddosattackhoic': 'DDoS_HOIC',
    'ddosattackloichttp': 'DDoS_LOIC_HTTP',
    'ddosattackloicudp': 'DDoS_LOIC_UDP',
    'ddosloicudp': 'DDoS_LOIC_UDP',

    'botnet': 'Bot',
    'slowloris': 'DoS_Slowloris',
    'synflood': 'DoS_SYN_Flood',
    'portscanning': 'PortScan',

    'infilteration': 'Infiltration',
    'sqlinjection': 'SQL_Injection',

    'goldeneye': 'DoS_Golden_Eye',
    'hulk': 'DoS_HULK',
    'slowhttp': 'DoS_SlowHTTP',
    'hoic': 'DDoS_HOIC',
    'loichttp': 'DDoS_LOIC_HTTP'
})

GENERIC_ATTACK = {
    'attack',
    'malicious',
    'malicioustraffic',
    'dosddos',
    'dos',
    'bruteforce',
    'webattack',
    'otherattack',
    'ddos'
}


def dump(path, obj):

    Path(path).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x:
                x.item()
                if hasattr(x, 'item')
                else str(x)
        ),
        encoding='utf-8'
    )


def sha256(path):

    h = hashlib.sha256()

    with open(path, 'rb') as f:

        for b in iter(
            lambda: f.read(1024 * 1024),
            b''
        ):
            h.update(b)

    return h.hexdigest()


def counts(s):

    return {
        str(k): int(v)
        for k, v in s.value_counts().sort_index().items()
    }


def ordered(labels):

    return (
        ([BENIGN] if BENIGN in labels else [])
        + sorted(set(labels) - {BENIGN})
    )


# ============================================================
# ATTACK LABEL IDENTIFICATION
# ============================================================

def filename_class(path):

    s = norm(
        Path(path).stem.replace(
            '_with_handshake',
            ''
        )
    )

    if 'benign' in s or 'normaltraffic' in s:
        return BENIGN

    patterns = [

        (
            'Brute_Force_SSH',
            (
                'hydrassh',
                'hydra',
                'sshbruteforce',
                'bruteforcessh'
            )
        ),

        (
            'Brute_Force_FTP',
            ('ftpbruteforce', 'bruteforceftp')
        ),

        (
            'DoS_SYN_Flood',
            ('synflood', 'hping3')
        ),

        (
            'DoS_Slowloris',
            ('slowloris',)
        ),

        (
            'PortScan',
            ('portscan',)
        ),

        (
            'DoS_SlowHTTP',
            ('slowhttp',)
        ),

        (
            'DoS_Golden_Eye',
            ('goldeneye',)
        ),

        (
            'DoS_HULK',
            ('doshulk',)
        ),

        (
            'DDoS_HOIC',
            ('hoic',)
        ),

        (
            'DDoS_LOIC_HTTP',
            ('loichttp',)
        ),

        (
            'DDoS_LOIC_UDP',
            ('loicudp',)
        ),

        (
            'Brute_Force_Web',
            ('bruteforceweb', 'webbruteforce')
        ),

        (
            'Brute_Force_XSS',
            ('bruteforcexss', 'xssbruteforce')
        ),

        (
            'SQL_Injection',
            ('sqlinjection',)
        ),

        (
            'Infiltration',
            ('infiltration', 'infilteration')
        )
    ]

    for label, keys in patterns:

        if any(k in s for k in keys):
            return label

    return ALIASES.get(s)


# ============================================================
# LOAD EXACT 120 FEATURES FROM JSON
# ============================================================

def feature_list(root, specified):

    if specified:

        path = (root / specified).resolve()

    else:

        candidates = [

            root / n

            for n in (
                'features_used.json',
                'feature_used.json',
                'features.json',
                'gatekeeper_feature_columns.json'
            )

            if (root / n).is_file()
        ]

        if not candidates:

            raise ValueError(
                'No feature JSON in project root. '
                'Specify --features PATH.'
            )

        path = candidates[0]

        if len(candidates) > 1:

            print(
                'Feature JSON selected by priority:',
                path.name,
                '; use --features to override.'
            )

    obj = json.loads(
        path.read_text(encoding='utf-8-sig')
    )

    if isinstance(obj, dict):

        possible = [

            obj[k]

            for k in (
                'features',
                'features_used',
                'feature_columns',
                'feature_names'
            )

            if isinstance(obj.get(k), list)
        ]

        if len(possible) != 1:

            raise ValueError(
                'Feature JSON must be an ordered list '
                'or contain one recognized feature-list key.'
            )

        obj = possible[0]

    if not isinstance(obj, list) or not all(
        isinstance(x, str) for x in obj
    ):

        raise ValueError(
            'Feature JSON must be an ordered list of strings.'
        )

    features = [column(x) for x in obj]

    if (
        len(features) != 120
        or len(set(features)) != 120
        or HANDSHAKE not in features
        or DELTA not in features
    ):

        raise ValueError(
            'Expected exactly 120 unique features, '
            'including delta_start and the handshake indicator.'
        )

    prohibited = {
        'label',
        'attackname',
        'attack_name',
        'attack_label',
        'class',
        'target',
        'traffic_label',
        'src_ip',
        'dst_ip',
        'source_ip',
        'destination_ip',
        'timestamp',
        'src_port',
        'source_port',
        'flow_id',
        'flowid'
    }

    if prohibited.intersection(features):

        raise ValueError(
            'Unexpected identifying/label columns '
            f'in feature list: {prohibited.intersection(features)}'
        )

    return path, features


# ============================================================
# CSV FILE SELECTION
# PREFER _with_handshake.csv OVER ORIGINAL CSV
# ============================================================

def choose_files(folder, recursive=False):

    if not folder.is_dir():

        raise FileNotFoundError(
            f'Input directory not found: {folder}'
        )

    files = sorted(

        (
            p for p in (
                folder.rglob('*')
                if recursive
                else folder.iterdir()
            )

            if p.is_file()
            and p.suffix.lower() == '.csv'
        ),

        key=lambda p: str(p).lower()
    )

    if not files:

        raise ValueError(
            f'No CSV files in {folder}.'
        )

    variants = {}

    for p in files:

        key = (
            str(p.parent).lower(),
            re.sub(
                r'_with_handshake$',
                '',
                p.stem,
                flags=re.I
            ).lower()
        )

        flag = p.stem.lower().endswith(
            '_with_handshake'
        )

        old = variants.get(key)

        if old is None or (
            flag
            and not old.stem.lower().endswith(
                '_with_handshake'
            )
        ):

            variants[key] = p

        elif flag == old.stem.lower().endswith(
            '_with_handshake'
        ):

            raise ValueError(
                f'Ambiguous same-name CSV variants: {old}, {p}'
            )

    chosen = sorted(
        variants.values(),
        key=lambda p: str(p).lower()
    )

    skipped = [
        str(p)
        for p in files
        if p not in chosen
    ]

    return chosen, skipped


# ============================================================
# LABEL STANDARDIZATION
# ============================================================

def normalize_labels(
    raw,
    inferred,
    override,
    path,
    strict_filename
):

    mapped = {}

    for v in raw.unique():

        key = norm(v)

        # Explicit overrides are intended for verified
        # ground-truth corrections only.

        if isinstance(override, str):

            result = ALIASES.get(norm(override))

        elif isinstance(override, dict) and (
            str(v) in override or key in override
        ):

            result = ALIASES.get(
                norm(
                    override.get(
                        str(v),
                        override.get(key)
                    )
                )
            )

        else:

            result = ALIASES.get(key)

            if (
                result is None
                and key in GENERIC_ATTACK
                and inferred
                and inferred != BENIGN
            ):

                result = inferred

        if result is None:

            raise ValueError(
                f'{path}: unrecognized/ambiguous label {v!r}. '
                'Resolve using verified labels or '
                '--label-overrides; never guess.'
            )

        if (
            strict_filename
            and inferred
            and result != inferred
            and override is None
        ):

            raise ValueError(
                f'{path}: row label {v!r} maps to {result}, '
                f'but filename suggests {inferred}. '
                'Verify provenance; no automatic relabeling.'
            )

        mapped[v] = result

    return raw.map(mapped), {
        str(k): str(v)
        for k, v in mapped.items()
    }


# ============================================================
# LOAD AND PREPROCESS DATASETS
# ============================================================

def load_source(
    root,
    folder,
    source,
    features,
    args,
    overrides,
    file_audit
):

    files, skipped = choose_files(
        folder,
        recursive=(
            args.recursive_training
            if source != 'test'
            else False
        )
    )

    print(
        f'\n[{source}] {len(files)} selected CSVs; '
        f'{len(skipped)} raw counterparts skipped.',
        flush=True
    )

    frames = []

    for path in files:

        rel = (
            path.relative_to(root).as_posix()
            if path.is_relative_to(root)
            else str(path)
        )

        override = overrides.get(
            rel,
            overrides.get(path.name)
        )

        header = pd.read_csv(
            path,
            nrows=0,
            encoding='utf-8-sig'
        ).columns.tolist()

        colmap = {
            column(x): x
            for x in header
        }

        if len(colmap) != len(header):

            raise ValueError(
                f'{path}: duplicate normalized column names.'
            )

        missing = [
            f for f in features
            if f not in colmap and f != HANDSHAKE
        ]

        if missing:

            raise ValueError(
                f'{path}: missing required features: {missing}. '
                'No missing feature columns are silently filled.'
            )

        if args.label_column:

            label_col = column(args.label_column)

            if label_col not in colmap:

                raise ValueError(
                    f'{path}: requested label column '
                    f'{label_col} not found.'
                )

        else:

            label_col = next(
                (
                    x for x in LABEL_COLS
                    if x in colmap
                ),
                None
            )

        if label_col is None and not isinstance(
            override,
            str
        ):

            raise ValueError(
                f'{path}: no label column found. '
                'Supply --label-column or verified file override.'
            )

        use = [
            colmap[f]
            for f in features
            if f in colmap
        ]

        if label_col:
            use.append(colmap[label_col])

        infer = filename_class(path)

        audit = {
            'source': source,
            'file': rel,
            'sha256': sha256(path),
            'label_column': label_col,
            'filename_class': infer,
            'override': override,
            'handshake_column_present': HANDSHAKE in colmap,
            'raw_rows': 0,
            'handshake_generated_rows': 0,
            'marker_rows': 0,
            'missing_delta_without_existing_flag': 0,
            'inf_replaced': 0,
            'non_numeric_to_nan': {},
            'labels': {},
            'label_mapping': {}
        }

        row = 0
        per_file = []

        for chunk in pd.read_csv(
            path,
            usecols=use,
            chunksize=args.chunk_size,
            dtype=str,
            encoding='utf-8-sig',
            low_memory=False
        ):

            # Standardize all column names.

            chunk.columns = [
                column(x)
                for x in chunk.columns
            ]

            n = len(chunk)

            # ---------------------------------------------
            # Generate incomplete handshake feature.
            # ---------------------------------------------

            delta = (
                chunk[DELTA]
                .fillna('')
                .astype(str)
                .str.strip()
                .str.lower()
            )

            marker = delta.eq(
                'not a complete handshake'
            )

            audit['marker_rows'] += int(
                marker.sum()
            )

            if HANDSHAKE not in chunk:

                chunk[HANDSHAKE] = marker.astype(
                    np.float32
                )

                audit['handshake_generated_rows'] += n

                audit[
                    'missing_delta_without_existing_flag'
                ] += int(delta.eq('').sum())

            else:

                flag = pd.to_numeric(
                    chunk[HANDSHAKE],
                    errors='coerce'
                )

                if (~flag.isin([0, 1])).any():

                    raise ValueError(
                        f'{path}: existing handshake flag '
                        'contains missing/non-0/1 values.'
                    )

                if (marker & flag.ne(1)).any():

                    raise ValueError(
                        f'{path}: handshake marker conflicts '
                        'with existing indicator.'
                    )

                chunk[HANDSHAKE] = flag

            # ---------------------------------------------
            # Process labels separately from features.
            # ---------------------------------------------

            if label_col:

                raw = (
                    chunk[label_col]
                    .fillna('')
                    .astype(str)
                    .str.strip()
                )

            else:

                raw = pd.Series(
                    [override] * n,
                    index=chunk.index
                )

            labels, mapping = normalize_labels(
                raw,
                infer,
                override,
                path,
                strict_filename=(
                    source != 'historical'
                )
            )

            audit['label_mapping'].update(mapping)

            for k, v in counts(labels).items():

                audit['labels'][k] = (
                    audit['labels'].get(k, 0) + v
                )

            # ---------------------------------------------
            # Convert all features to float32.
            # Replace positive/negative infinity with zero.
            # Leave missing numerical values as NaN.
            # ---------------------------------------------

            result = {}

            for f in features:

                numeric = pd.to_numeric(
                    chunk[f],
                    errors='coerce'
                )

                invalid = (
                    numeric.isna()
                    & chunk[f].notna()
                    & chunk[f].astype(str).str.strip().ne('')
                )

                if f == DELTA:
                    invalid &= ~marker

                if invalid.any():

                    audit['non_numeric_to_nan'][f] = (
                        audit['non_numeric_to_nan'].get(f, 0)
                        + int(invalid.sum())
                    )

                with np.errstate(
                    over='ignore',
                    invalid='ignore'
                ):

                    a = numeric.to_numpy(
                        dtype=np.float32,
                        copy=True
                    )

                bad = np.isinf(a)

                audit['inf_replaced'] += int(
                    bad.sum()
                )

                a[bad] = 0.0

                # Canonicalize negative zeros.

                a[a == 0] = 0.0

                a[np.isnan(a)] = np.nan

                result[f] = a

            # Retain the exact feature order.

            frame = pd.DataFrame(
                result,
                columns=features
            )

            # ---------------------------------------------
            # Generate feature-vector fingerprints.
            # No labels, identifiers or source metadata
            # are included in the fingerprint.
            # ---------------------------------------------

            frame['__hash'] = (
                pd.util.hash_pandas_object(
                    frame[features],
                    index=False
                )
                .to_numpy(dtype=np.uint64)
            )

            frame['__label'] = labels.to_numpy()
            frame['__source'] = source
            frame['__file'] = rel

            frame['__row'] = np.arange(
                row + 1,
                row + n + 1,
                dtype=np.int64
            )

            per_file.append(frame)

            row += n

        audit['raw_rows'] = row

        file_audit.append(audit)

        if not per_file:

            raise ValueError(
                f'{path}: empty file.'
            )

        frames.extend(per_file)

        print(
            f'  {rel}: {row:,} rows, {audit["labels"]}',
            flush=True
        )

    return pd.concat(
        frames,
        ignore_index=True
    ), skipped


# ============================================================
# REMOVE TRAINING DUPLICATES AND LABEL CONFLICTS
# ============================================================

def remove_development_duplicates(h, l, output):

    index = pd.concat(
        [
            h[['__hash', '__label']],
            l[['__hash', '__label']]
        ],
        ignore_index=True
    )

    distinct = index.drop_duplicates()

    conflict_hash = distinct.loc[
        distinct['__hash'].duplicated(keep=False),
        '__hash'
    ].unique()

    conflict_rows = pd.concat(
        [
            h.loc[
                h['__hash'].isin(conflict_hash),
                META
            ],

            l.loc[
                l['__hash'].isin(conflict_hash),
                META
            ]
        ]
    )

    conflict_rows.to_csv(
        output / 'conflicting_label_rows.csv',
        index=False
    )

    h0, l0 = len(h), len(l)

    h = h.loc[
        ~h['__hash'].isin(conflict_hash)
    ].copy()

    l = l.loc[
        ~l['__hash'].isin(conflict_hash)
    ].copy()

    hc, lc = len(h), len(l)

    h = h.drop_duplicates(
        '__hash',
        keep='first'
    ).reset_index(drop=True)

    l = l.drop_duplicates(
        '__hash',
        keep='first'
    ).reset_index(drop=True)

    hd, ld = len(h), len(l)

    # Retain historical record first if the same feature
    # vector exists in both historical and laboratory data.

    l = l.loc[
        ~l['__hash'].isin(h['__hash'])
    ].reset_index(drop=True)

    return h, l, {

        'historical_raw': h0,
        'lab_raw': l0,

        'conflicting_feature_fingerprints':
            int(len(conflict_hash)),

        'historical_conflict_rows_removed':
            h0 - hc,

        'lab_conflict_rows_removed':
            l0 - lc,

        'historical_duplicate_rows_removed':
            hc - hd,

        'lab_duplicate_rows_removed':
            lc - ld,

        'lab_rows_matching_historical_removed':
            ld - len(l),

        'historical_unique': len(h),
        'lab_unique': len(l),

        'method':
            'uint64 pandas hash of canonicalized float32 '
            'feature vector; hash collision risk is not '
            'mathematically zero'
    }


# ============================================================
# PROPORTIONAL STRATIFIED SAMPLING
# ============================================================

def stratified_sample(df, cap, seed):

    # A cap of zero means retain every available row.

    if cap == 0 or cap >= len(df):

        return df.copy().reset_index(drop=True)

    sizes = (
        df['__label']
        .value_counts()
        .sort_index()
    )

    if cap < len(sizes):

        raise ValueError(
            'Sampling cap smaller than number '
            'of represented classes.'
        )

    quota = sizes * (
        cap / len(df)
    )

    allocation = np.minimum(
        sizes,
        np.maximum(
            1,
            np.floor(quota).astype(int)
        )
    )

    while int(allocation.sum()) < cap:

        eligible = allocation < sizes

        k = (
            (quota - allocation)
            .where(eligible, -np.inf)
            .idxmax()
        )

        allocation[k] += 1

    while int(allocation.sum()) > cap:

        eligible = allocation > 1

        k = (
            (allocation - quota)
            .where(eligible, -np.inf)
            .idxmax()
        )

        allocation[k] -= 1

    rng = np.random.default_rng(seed)

    ids = []

    for k, g in df.groupby(
        '__label',
        sort=True
    ):

        ids.extend(
            rng.choice(
                g.index.to_numpy(),
                int(allocation[k]),
                replace=False
            )
        )

    return df.loc[
        sorted(ids)
    ].reset_index(drop=True)


# ============================================================
# SAMPLE WEIGHTING
# ============================================================

def weights(y):

    count = np.bincount(y)

    if (count == 0).any():

        raise ValueError(
            'Empty encoded training class.'
        )

    # Inverse square-root class frequency.
    # Limit extreme weights and normalize mean to 1.

    w = np.minimum(
        np.sqrt(
            count.max() / count[y]
        ),
        10.0
    )

    return (
        w / w.mean()
    ).astype(np.float32)


# ============================================================
# HIGH-QUALITY CONFUSION MATRIX
# ============================================================

def plot_matrix(
    mat,
    labels,
    title,
    path
):

    n = len(labels)

    size = max(
        7.5,
        0.85 * n + 4
    )

    fig, ax = plt.subplots(
        figsize=(size, size * .86)
    )

    maximum = max(
        1,
        int(mat.max())
    )

    im = ax.imshow(
        mat,
        cmap='Blues',
        norm=PowerNorm(
            gamma=.45,
            vmin=0,
            vmax=maximum
        ),
        aspect='equal'
    )

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))

    ax.set_xticklabels(
        labels,
        rotation=48,
        ha='right',
        fontsize=8.5 if n > 10 else 10
    )

    ax.set_yticklabels(
        labels,
        fontsize=8.5 if n > 10 else 10
    )

    # Draw a border around every matrix cell.

    ax.set_xticks(
        np.arange(-.5, n, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-.5, n, 1),
        minor=True
    )

    ax.grid(
        which='minor',
        color='#374151',
        linewidth=.65
    )

    ax.tick_params(
        which='minor',
        bottom=False,
        left=False
    )

    ax.set_xlim(-.5, n - .5)
    ax.set_ylim(n - .5, -.5)

    # Display actual numerical counts in every cell,
    # including cells containing zero.

    for i in range(n):

        for j in range(n):

            v = int(mat[i, j])

            color = (
                'white'
                if im.norm(v) > .54
                else '#111827'
            )

            ax.text(
                j,
                i,
                f'{v:,}',
                ha='center',
                va='center',
                color=color,
                fontsize=8 if n > 10 else 11,
                fontweight=(
                    'semibold' if v else 'normal'
                )
            )

    ax.set_xlabel('Predicted class')
    ax.set_ylabel('Actual class')

    ax.set_title(
        title,
        pad=14,
        fontsize=13
    )

    cb = fig.colorbar(
        im,
        ax=ax,
        shrink=.76,
        pad=.025
    )

    cb.set_label(
        'Number of flows (nonlinear color scale)'
    )

    fig.tight_layout()

    fig.savefig(
        path.with_suffix('.png'),
        dpi=300,
        bbox_inches='tight'
    )

    fig.savefig(
        path.with_suffix('.svg'),
        bbox_inches='tight'
    )

    plt.close(fig)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def importance(
    model,
    features,
    output,
    title
):

    scores = pd.DataFrame({
        'feature': features
    })

    for kind in (
        'gain',
        'weight',
        'cover',
        'total_gain',
        'total_cover'
    ):

        d = model.get_score(
            importance_type=kind
        )

        scores[kind] = (
            scores.feature
            .map(d)
            .fillna(0.0)
        )

    scores['normalized_gain'] = (

        scores['gain'] / scores['gain'].sum()

        if scores['gain'].sum()

        else 0.0
    )

    scores = scores.sort_values(
        'gain',
        ascending=False,
        kind='stable'
    )

    scores.to_csv(
        output / 'feature_importance_all_120.csv',
        index=False
    )

    top = scores.head(25).iloc[::-1]

    fig, ax = plt.subplots(
        figsize=(
            11,
            max(6, len(top) * .33 + 2)
        )
    )

    bars = ax.barh(
        top.feature,
        top.normalized_gain * 100,
        color='#28629A'
    )

    ax.bar_label(
        bars,
        fmt='%.2f%%',
        padding=3,
        fontsize=8
    )

    ax.set_xlim(
        0,
        max(
            1,
            float(
                top.normalized_gain.max() * 100
            ) * 1.22
        )
    )

    ax.set_xlabel(
        'Normalized mean split gain (%)'
    )

    ax.set_title(
        title + ' — top 25 features'
    )

    ax.grid(
        axis='x',
        alpha=.22
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        output / 'feature_importance.png',
        dpi=300,
        bbox_inches='tight'
    )

    fig.savefig(
        output / 'feature_importance.svg',
        bbox_inches='tight'
    )

    plt.close(fig)


# ============================================================
# XGBOOST MODEL TRAINING
# ============================================================

def train_model(
    df,
    features,
    class_names,
    output,
    args,
    rounds,
    objective,
    title,
    label_values=None
):

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    values = (

        df['__label'].to_numpy()

        if label_values is None

        else np.asarray(label_values)
    )

    mapping = {
        name: i
        for i, name in enumerate(class_names)
    }

    y = np.array(
        [mapping[v] for v in values],
        dtype=np.int32
    )

    w = weights(y)

    params = {

        'objective': objective,

        'eval_metric': (
            'logloss'
            if objective == 'binary:logistic'
            else 'mlogloss'
        ),

        'max_depth': 6,

        'eta': .08,

        'subsample': .8,

        'colsample_bytree': .8,

        'tree_method': 'hist',

        'seed': args.seed,

        'nthread': args.threads,

        'verbosity': 1
    }

    if objective != 'binary:logistic':

        params['num_class'] = len(class_names)

    dm = xgb.DMatrix(

        df[features].to_numpy(
            dtype=np.float32
        ),

        label=y,

        weight=w,

        feature_names=features,

        missing=np.nan,

        nthread=args.threads
    )

    print(
        f'  Training {title}: '
        f'{len(df):,} rows, '
        f'{len(class_names)} classes, '
        f'{rounds} rounds',
        flush=True
    )

    evals = {}

    start = time.perf_counter()

    model = xgb.train(

        params,

        dm,

        num_boost_round=rounds,

        evals=[
            (dm, 'training')
        ],

        evals_result=evals,

        verbose_eval=25
    )

    elapsed = time.perf_counter() - start

    # ---------------------------------------------
    # Save trained model and associated artifacts.
    # ---------------------------------------------

    model.save_model(
        str(output / 'model.ubj')
    )

    dump(
        output / 'features_used.json',
        features
    )

    dump(
        output / 'label_mapping.json',
        {
            str(i): c
            for i, c in enumerate(class_names)
        }
    )

    (
        output / 'label_mapping.txt'
    ).write_text(

        '\n'.join(
            f'{i} = {c}'
            for i, c in enumerate(class_names)
        ) + '\n',

        encoding='utf-8'
    )

    dump(

        output / 'training_info.json',

        {

            'parameters': params,

            'rounds': rounds,

            'classes': class_names,

            'class_counts': counts(
                pd.Series(values)
            ),

            'weight_rule':
                'min(sqrt(max class count / class count),10), '
                'mean normalized; applied separately per objective',

            'fit_seconds': elapsed,

            'model_sha256': sha256(
                output / 'model.ubj'
            ),

            'no_early_stopping': True,

            'no_final_test_during_fit': True
        }
    )

    dump(
        output / 'training_loss.json',
        evals
    )

    importance(
        model,
        features,
        output,
        title
    )

    # ---------------------------------------------
    # Verify model serialization.
    # Reload the UBJ model and compare predictions.
    # ---------------------------------------------

    reloaded = xgb.Booster()

    reloaded.load_model(
        str(output / 'model.ubj')
    )

    probe = xgb.DMatrix(

        df[features]
        .iloc[:min(32, len(df))]
        .to_numpy(dtype=np.float32),

        feature_names=features,

        missing=np.nan
    )

    if not np.allclose(

        model.predict(probe),

        reloaded.predict(probe),

        rtol=0,

        atol=1e-7

    ):

        raise RuntimeError(
            'UBJ reload prediction mismatch.'
        )

    return reloaded, elapsed


# ============================================================
# MODEL EVALUATION AND PERFORMANCE METRICS
# ============================================================

def score_eval(
    y,
    p,
    output,
    title,
    universe,
    plot=True
):

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    y = np.asarray(
        y,
        dtype=str
    )

    p = np.asarray(
        p,
        dtype=str
    )

    labels = ordered(
        set(universe) | set(y) | set(p)
    )

    observed = ordered(
        set(y)
    )

    if not len(y):

        raise ValueError(
            f'Empty evaluation: {title}'
        )

    cm = confusion_matrix(
        y,
        p,
        labels=labels
    )

    pd.DataFrame(

        cm,

        index=pd.Index(
            labels,
            name='Actual'
        ),

        columns=pd.Index(
            labels,
            name='Predicted'
        )

    ).to_csv(
        output / 'confusion_matrix.csv'
    )

    if plot:

        plot_matrix(
            cm,
            labels,
            title,
            output / 'confusion_matrix'
        )

    prec, rec, f1, support = (
        precision_recall_fscore_support(

            y,

            p,

            labels=labels,

            zero_division=0
        )
    )

    report = pd.DataFrame({

        'class': labels,

        'precision': prec,

        'recall': rec,

        'f1': f1,

        'support': support,

        'correct': np.diag(cm),

        'predicted_count': cm.sum(axis=0)
    })

    report.to_csv(
        output / 'per_class_metrics.csv',
        index=False
    )

    (
        output / 'classification_report.txt'
    ).write_text(

        classification_report(

            y,

            p,

            labels=labels,

            zero_division=0,

            digits=6
        ),

        encoding='utf-8'
    )

    metrics = {

        'n': len(y),

        'correct': int(
            (y == p).sum()
        ),

        'errors': int(
            (y != p).sum()
        ),

        'accuracy': float(
            accuracy_score(y, p)
        ),

        'macro_f1_observed_classes': float(

            f1_score(

                y,

                p,

                labels=observed,

                average='macro',

                zero_division=0
            )
        ),

        'macro_f1_observed_or_predicted_classes': float(

            f1_score(

                y,

                p,

                labels=ordered(
                    set(y) | set(p)
                ),

                average='macro',

                zero_division=0
            )
        ),

        'weighted_f1': float(

            f1_score(

                y,

                p,

                labels=observed,

                average='weighted',

                zero_division=0
            )
        ),

        'balanced_accuracy_observed_classes': float(

            recall_score(

                y,

                p,

                labels=observed,

                average='macro',

                zero_division=0
            )
        ),

        'actual_class_counts': counts(
            pd.Series(y)
        ),

        'predicted_class_counts': counts(
            pd.Series(p)
        ),

        'matrix_labels': labels,

        'trained_or_declared_labels': ordered(
            universe
        ),

        'unsupported_actual_classes': sorted(
            set(y) - set(universe)
        )
    }

    # Additional binary metrics.

    if set(universe) == {BENIGN, 'Attack'}:

        tn = int(

            (
                (y == BENIGN)
                & (p == BENIGN)
            ).sum()
        )

        fp = int(

            (
                (y == BENIGN)
                & (p == 'Attack')
            ).sum()
        )

        fn = int(

            (
                (y == 'Attack')
                & (p == BENIGN)
            ).sum()
        )

        tp = int(

            (
                (y == 'Attack')
                & (p == 'Attack')
            ).sum()
        )

        metrics.update(

            TN=tn,

            FP=fp,

            FN=fn,

            TP=tp,

            false_positive_rate=(
                fp / (fp + tn)
                if fp + tn
                else None
            ),

            attack_recall=(
                tp / (tp + fn)
                if tp + fn
                else None
            )
        )

    dump(
        output / 'metrics.json',
        metrics
    )

    return metrics


# ============================================================
# RUN AN INDIVIDUAL EXPERIMENT
# ============================================================

def experiment(
    name,
    architecture,
    data_kind,
    train,
    test,
    features,
    common,
    root,
    args
):

    out = root / f'Experiment {name}'

    out.mkdir()

    labels = ordered(
        set(train.__label)
    )

    attacks = sorted(
        set(labels) - {BENIGN}
    )

    if BENIGN not in labels or len(attacks) < 2:

        raise ValueError(
            f'{name}: need benign and at least '
            'two attack training classes.'
        )

    print(
        f'\n===== Experiment {name}: '
        f'{data_kind} / {architecture} =====',
        flush=True
    )

    dump(
        out / 'features_used.json',
        features
    )

    dump(

        out / 'training_composition.json',

        {

            'rows': len(train),

            'class_counts': counts(
                train.__label
            ),

            'per_source_class_counts': (

                train.groupby(
                    ['__source', '__label']
                )

                .size()

                .unstack(fill_value=0)

                .to_dict(orient='index')
            ),

            'trained_attack_classes': attacks
        }
    )

    train[META].to_csv(

        out / 'training_row_manifest.csv.gz',

        index=False,

        compression='gzip'
    )

    x = xgb.DMatrix(

        test[features].to_numpy(
            dtype=np.float32
        ),

        feature_names=features,

        missing=np.nan,

        nthread=args.threads
    )

    # ====================================================
    # SINGLE-STAGE MODEL
    # Experiments A and C
    # ====================================================

    if architecture == 'single-stage':

        model, secs = train_model(

            train,

            features,

            labels,

            out / 'single_stage_model',

            args,

            args.single_rounds,

            'multi:softprob',

            f'{name}: single-stage'
        )

        prob = model.predict(x)

        idx = np.argmax(
            prob,
            axis=1
        )

        final = np.array(labels)[idx]

        confidence = prob[
            np.arange(len(test)),
            idx
        ]

        benign_idx = labels.index(BENIGN)

        p_attack = 1 - prob[:, benign_idx]

        # Binary classification derived from actual
        # single-stage argmax predictions.

        binary = np.where(
            final == BENIGN,
            BENIGN,
            'Attack'
        )

        attack_indices = [
            labels.index(a)
            for a in attacks
        ]

        ap = prob[:, attack_indices]

        attack_pred = np.array(attacks)[
            ap.argmax(axis=1)
        ]

        # This is forced attack-only evaluation of the
        # same flat model, not a separately trained model.

        attack_eval_name = (
            'forced_attack_only_flat_model'
        )

    # ====================================================
    # TWO-STAGE MODEL
    # Experiments B and D
    # ====================================================

    else:

        binary_values = np.where(

            train.__label.to_numpy() == BENIGN,

            BENIGN,

            'Attack'
        )

        # Binary gatekeeper.

        gate, t1 = train_model(

            train,

            features,

            [BENIGN, 'Attack'],

            out / 'binary_gatekeeper',

            args,

            args.binary_rounds,

            'binary:logistic',

            f'{name}: binary gatekeeper',

            binary_values
        )

        # Multiclass training uses attack records only.

        attack_train = train.loc[
            train.__label != BENIGN
        ]

        multi, t2 = train_model(

            attack_train,

            features,

            attacks,

            out / 'multiclass_attack_model',

            args,

            args.multi_rounds,

            'multi:softprob',

            f'{name}: attack classifier'
        )

        secs = t1 + t2

        p_attack = gate.predict(x)

        passed = p_attack >= .5

        binary = np.where(
            passed,
            'Attack',
            BENIGN
        )

        # Score all observations for standalone analysis.
        # End-to-end predictions only use the second-stage
        # output when the binary model predicts Attack.

        ap = multi.predict(x)

        attack_idx = ap.argmax(axis=1)

        attack_pred = np.array(attacks)[
            attack_idx
        ]

        final = np.where(
            passed,
            attack_pred,
            BENIGN
        )

        confidence = np.where(

            passed,

            ap[
                np.arange(len(test)),
                attack_idx
            ],

            1 - p_attack
        )

        attack_eval_name = (
            'standalone_multiclass'
        )

    # ====================================================
    # SAVE ALL INDIVIDUAL PREDICTIONS
    # ====================================================

    actual = test.__label.to_numpy(
        dtype=str
    )

    actual_bin = np.where(
        actual == BENIGN,
        BENIGN,
        'Attack'
    )

    pred = test[META].copy()

    pred['actual_label'] = actual

    pred['binary_prediction'] = binary

    pred['attack_probability'] = p_attack

    pred['forced_attack_prediction'] = attack_pred

    pred['final_prediction'] = final

    pred['final_confidence'] = confidence

    pred['correct'] = final == actual

    pred['actual_class_known_to_model'] = np.isin(
        actual,
        labels
    )

    pred.to_csv(

        out / 'all_final_test_predictions.csv',

        index=False
    )

    # ====================================================
    # THREE EVALUATION SUBSETS
    # ====================================================

    masks = {

        'full_test': np.ones(
            len(test),
            dtype=bool
        ),

        'shared_class_test': np.isin(
            actual,
            list(common)
        ),

        'unique_feature_test': (

            ~test.__hash.duplicated(
                keep='first'
            ).to_numpy()
        )
    }

    summary = []

    for subset, mask in masks.items():

        if not mask.any():
            continue

        folder = out / subset

        # End-to-end evaluation.

        m = score_eval(

            actual[mask],

            final[mask],

            folder / 'end_to_end',

            f'{name} — {subset.replace("_", " ")} '
            '— final classification',

            labels
        )

        # Binary detection evaluation.

        b = score_eval(

            actual_bin[mask],

            binary[mask],

            folder / 'binary_detection',

            f'{name} — {subset.replace("_", " ")} '
            '— binary detection',

            [BENIGN, 'Attack']
        )

        # Standalone attack-classification evaluation.

        am = mask & (actual != BENIGN)

        a = (

            score_eval(

                actual[am],

                attack_pred[am],

                folder / attack_eval_name,

                f'{name} — {subset.replace("_", " ")} '
                '— attack identification',

                attacks
            )

            if am.any()

            else None
        )

        for task, metrics in [

            ('end_to_end', m),

            ('binary_detection', b),

            (attack_eval_name, a)
        ]:

            if metrics is None:
                continue

            summary.append({

                'experiment': name,

                'training_data': data_kind,

                'architecture': architecture,

                'subset': subset,

                'task': task,

                'test_rows': metrics['n'],

                'training_rows': len(train),

                'training_attack_classes': len(attacks),

                'accuracy': metrics['accuracy'],

                'macro_f1':
                    metrics['macro_f1_observed_classes'],

                'macro_f1_union':
                    metrics['macro_f1_observed_or_predicted_classes'],

                'weighted_f1':
                    metrics['weighted_f1'],

                'balanced_accuracy':
                    metrics['balanced_accuracy_observed_classes'],

                'errors': metrics['errors'],

                'fit_seconds': secs,

                'unsupported_actual_classes': '; '.join(
                    metrics['unsupported_actual_classes']
                )
            })

        print(

            f'  {subset}: '
            f'end-to-end accuracy={m["accuracy"]:.6%}, '
            f'macro F1={m["macro_f1_observed_classes"]:.6%}',

            flush=True
        )

    dump(

        out / 'experiment_info.json',

        {

            'experiment': name,

            'architecture': architecture,

            'training_data': data_kind,

            'protocol': args.protocol,

            'shared_test_classes': ordered(common),

            'fit_seconds': secs,

            'single_stage_binary_rule':
                'derived from final argmax (Benign vs non-Benign)',

            'two_stage_threshold': .5,

            'test_records_retained_with_duplicates': True,

            'unique_test_sensitivity':
                'first record per feature fingerprint; '
                'not primary test',

            'test_unseen_classes':
                'counted as wrong when final category '
                'cannot be predicted',

            'macro_f1':
                'equal average over actual supported-in-test '
                'classes; union alternate also saved',

            'confidence_is_not_calibrated': True
        }
    )

    return summary


# ============================================================
# MAIN SCRIPT
# ============================================================

def main():

    p = argparse.ArgumentParser(

        description=__doc__,

        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    p.add_argument(

        '--root',

        type=Path,

        default=Path.cwd(),

        help='Project root (default: current working directory).'
    )

    p.add_argument(
        '--historical',
        default='IDS2018'
    )

    p.add_argument(
        '--lab',
        default='Created_Data'
    )

    p.add_argument(
        '--test',
        default='Final_Test_Data'
    )

    p.add_argument(

        '--features',

        default=None,

        help='Ordered 120-feature JSON '
             '(auto-detects features_used.json).'
    )

    p.add_argument(

        '--output',

        default=None,

        help='New output directory. Defaults to Experiments, '
             'or Experiments_Matched for matched protocol. '
             'Never overwrite.'
    )

    p.add_argument(

        '--protocol',

        choices=['full', 'matched'],

        default='full',

        help='full: all classes available in each training source. '
             'matched: restrict lab additions to historical '
             'training vocabulary.'
    )

    p.add_argument(

        '--historical-cap',

        type=int,

        default=400000,

        help='Maximum unique historical training rows; '
             '0 = all. Proportional class sampling.'
    )

    p.add_argument(

        '--lab-cap',

        type=int,

        default=200000,

        help='Maximum additional unique lab training rows; '
             '0 = all. Proportional class sampling.'
    )

    p.add_argument(
        '--seed',
        type=int,
        default=SEED
    )

    p.add_argument(
        '--threads',
        type=int,
        default=4
    )

    p.add_argument(
        '--chunk-size',
        type=int,
        default=50000
    )

    p.add_argument(
        '--single-rounds',
        type=int,
        default=200
    )

    p.add_argument(
        '--binary-rounds',
        type=int,
        default=150
    )

    p.add_argument(
        '--multi-rounds',
        type=int,
        default=200
    )

    p.add_argument(

        '--label-column',

        default=None,

        help='Force same label column in all inputs '
             '(otherwise per-file detection).'
    )

    p.add_argument(

        '--label-overrides',

        type=Path,

        help='JSON mapping exact relative CSV path or filename '
             'to a verified class, or mapping raw labels to '
             'verified class names. Use only after checking '
             'ground truth.'
    )

    p.add_argument(

        '--recursive-training',

        action='store_true',

        help='Include subdirectories of historical and lab folders; '
             'test always top-level only.'
    )

    p.add_argument(

        '--allow-test-overlap',

        action='store_true',

        help='Unsafe for primary results: continue with detected '
             'training/test fingerprint overlap and mark all '
             'results exploratory.'
    )

    args = p.parse_args()

    if (

        min(
            args.historical_cap,
            args.lab_cap
        ) < 0

        or min(
            args.threads,
            args.chunk_size,
            args.single_rounds,
            args.binary_rounds,
            args.multi_rounds
        ) <= 0
    ):

        p.error(
            'Caps must be nonnegative; '
            'rounds, threads and chunk size must be positive.'
        )

    # ====================================================
    # DEFINE PATHS
    # ====================================================

    root = args.root.resolve()

    hdir = (
        root / args.historical
    ).resolve()

    ldir = (
        root / args.lab
    ).resolve()

    tdir = (
        root / args.test
    ).resolve()

    if any(

        a == b
        or a in b.parents
        or b in a.parents

        for a, b in [
            (hdir, ldir),
            (hdir, tdir),
            (ldir, tdir)
        ]

    ):

        raise ValueError(
            'Historical, lab and test directories '
            'must be distinct, non-nested paths.'
        )

    out = (

        root / (

            args.output

            or (
                'Experiments'
                if args.protocol == 'full'
                else 'Experiments_Matched'
            )
        )

    ).resolve()

    if any(

        out == d

        or d in out.parents

        or out in d.parents

        for d in [hdir, ldir, tdir]

    ):

        raise ValueError(
            'Output must be separate from source directories.'
        )

    feature_path, features = feature_list(
        root,
        args.features
    )

    overrides = (

        json.loads(

            (
                root / args.label_overrides
            ).read_text(
                encoding='utf-8-sig'
            )
        )

        if args.label_overrides

        else {}
    )

    if not isinstance(overrides, dict):

        raise ValueError(
            'Label overrides must be a JSON object.'
        )

    # Never overwrite a previous experimental run.

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    dump(
        out / 'features_used.json',
        features
    )

    dump(

        out / 'run_configuration.json',

        {

            'configuration': vars(args),

            'source_directories': [
                str(hdir),
                str(ldir),
                str(tdir)
            ],

            'feature_json': str(feature_path),

            'feature_json_sha256': sha256(
                feature_path
            ),

            'versions': {

                'python': sys.version,

                'xgboost': xgb.__version__,

                'numpy': np.__version__,

                'pandas': pd.__version__,

                'sklearn': sklearn.__version__,

                'matplotlib': matplotlib.__version__
            },

            'protocol_notes':

                'Historical sample identical for A/B/C/D; '
                'lab sample identical for C/D. Combined training '
                'uses more rows, not a fixed-total budget. '
                'Full protocol may add new classes; matched '
                'protocol holds output vocabulary fixed but still '
                'adds rows. All rounds fixed; no tuning or early '
                'stopping on test. This is a new reproducible '
                'comparison, not an exact replication of previous '
                'deployed model.'
        }
    )

    audits = []

    try:

        # =================================================
        # LOAD HISTORICAL, LABORATORY AND TEST DATA
        # =================================================

        h, hs = load_source(

            root,

            hdir,

            'historical',

            features,

            args,

            overrides,

            audits
        )

        l, ls = load_source(

            root,

            ldir,

            'lab',

            features,

            args,

            overrides,

            audits
        )

        t, ts = load_source(

            root,

            tdir,

            'test',

            features,

            args,

            overrides,

            audits
        )

        dump(

            out / 'input_file_audit.json',

            {

                'files': audits,

                'skipped_raw_variants': (
                    hs + ls + ts
                )
            }
        )

        # =================================================
        # CHECK RAW TRAINING AND TEST OVERLAP
        # =================================================

        t['__matches_any_historical_input'] = (

            t.__hash.isin(h.__hash)
        )

        t['__matches_any_lab_input'] = (

            t.__hash.isin(l.__hash)
        )

        raw_test_overlap = {

            'historical_input_match_rows': int(

                t.__matches_any_historical_input.sum()
            ),

            'lab_input_match_rows': int(

                t.__matches_any_lab_input.sum()
            )
        }

        # =================================================
        # REMOVE DUPLICATES FROM DEVELOPMENT DATA
        # =================================================

        h, l, dedup = remove_development_duplicates(
            h,
            l,
            out
        )

        # =================================================
        # PROPORTIONAL SAMPLING
        # =================================================

        h = stratified_sample(

            h,

            args.historical_cap,

            args.seed
        )

        historical_classes = set(
            h.__label
        )

        if args.protocol == 'matched':

            l = l.loc[

                l.__label.isin(
                    historical_classes
                )

            ].reset_index(drop=True)

        l = stratified_sample(

            l,

            args.lab_cap,

            args.seed + 1
        )

        if h.empty or l.empty:

            raise ValueError(
                'A training source is empty after '
                'cleaning/sampling.'
            )

        # =================================================
        # FINAL TRAINING/TEST INTEGRITY CHECK
        # =================================================

        t['__matches_selected_historical'] = (

            t.__hash.isin(h.__hash)
        )

        t['__matches_selected_lab'] = (

            t.__hash.isin(l.__hash)
        )

        overlap = (

            t.__matches_selected_historical

            | t.__matches_selected_lab
        )

        # Shared class definitions are determined from
        # the prepared training sources.

        common = (

            set(h.__label)

            & set(l.__label)
        )

        test_conflicts = (

            t[['__hash', '__label']]

            .drop_duplicates()
        )

        test_conflict_hash = test_conflicts.loc[

            test_conflicts.__hash.duplicated(
                keep=False
            ),

            '__hash'

        ].unique()

        t.loc[

            overlap

            | t.__hash.isin(test_conflict_hash),

            META + [

                '__matches_any_historical_input',

                '__matches_any_lab_input',

                '__matches_selected_historical',

                '__matches_selected_lab'
            ]

        ].to_csv(

            out / 'test_overlap_or_label_conflicts.csv',

            index=False
        )

        report = {

            **dedup,

            **raw_test_overlap,

            'historical_selected': len(h),

            'lab_selected': len(l),

            'combined_selected': len(h) + len(l),

            'historical_classes': counts(
                h.__label
            ),

            'lab_classes': counts(
                l.__label
            ),

            'shared_training_classes': ordered(
                common
            ),

            'lab_only_classes': sorted(

                set(l.__label)

                - set(h.__label)
            ),

            'test_rows': len(t),

            'test_classes': counts(
                t.__label
            ),

            'test_duplicate_excess_rows': int(

                t.__hash.duplicated().sum()
            ),

            'test_conflicting_label_fingerprints':

                len(test_conflict_hash),

            'test_rows_matching_selected_training': int(

                overlap.sum()
            ),

            'test_rows_matching_historical_selected': int(

                t.__matches_selected_historical.sum()
            ),

            'test_rows_matching_lab_selected': int(

                t.__matches_selected_lab.sum()
            ),

            'test_overlap_warning': bool(

                overlap.any()
            ),

            'test_label_conflict_warning': bool(

                len(test_conflict_hash)
            ),

            'historical_provenance_warning':

                'Folder contents must be verified as '
                'historical-only; fingerprints cannot establish '
                'source provenance.'
        }

        dump(

            out / 'data_integrity_report.json',

            report
        )

        if len(test_conflict_hash):

            raise ValueError(

                'Final test contains identical feature fingerprints '
                'with conflicting labels. Review the saved conflict '
                'CSV; do not modify test labels based on predictions.'
            )

        if overlap.any() and not args.allow_test_overlap:

            raise ValueError(

                f'{int(overlap.sum()):,} final test rows match '
                'sampled training fingerprints. Stopped before '
                'fitting. See data_integrity_report.json and '
                'test_overlap_or_label_conflicts.csv. Do not '
                'selectively delete test rows to inflate results.'
            )

        if overlap.any():

            (

                out / 'EXPLORATORY_OVERLAP_WARNING.txt'

            ).write_text(

                'Training/test feature fingerprint overlap detected; '
                'results must not be presented as clean '
                'independent evaluation.',

                encoding='utf-8'
            )

        if not common.intersection(

            set(t.__label) - {BENIGN}
        ):

            print(

                'WARNING: no shared attack categories '
                'represented in final test.',

                flush=True
            )

        print(

            '\nData integrity:',

            json.dumps(
                report,
                indent=2
            ),

            flush=True
        )

        if len(t) != 68765:

            print(

                f'WARNING: prior final test had 68,765 flows; '
                f'current input contains {len(t):,}. '
                'Verify input files.',

                flush=True
            )

        # =================================================
        # CREATE COMBINED TRAINING DATA
        # =================================================

        combined = pd.concat(

            [h, l],

            ignore_index=True
        )

        # =================================================
        # RUN ALL FOUR EXPERIMENTS SEQUENTIALLY
        #
        # A: Historical only, single-stage
        # B: Historical only, two-stage
        # C: Historical + lab, single-stage
        # D: Historical + lab, two-stage
        # =================================================

        summary = []

        configurations = [

            (
                'A',
                'single-stage',
                'historical only',
                h
            ),

            (
                'B',
                'two-stage',
                'historical only',
                h
            ),

            (
                'C',
                'single-stage',
                'historical + laboratory',
                combined
            ),

            (
                'D',
                'two-stage',
                'historical + laboratory',
                combined
            )
        ]

        for name, architecture, kind, train in configurations:

            summary.extend(

                experiment(

                    name,

                    architecture,

                    kind,

                    train,

                    t,

                    features,

                    common,

                    out,

                    args
                )
            )

            # Save results after each completed experiment.

            pd.DataFrame(summary).to_csv(

                out / 'all_experiments_summary.csv',

                index=False
            )

        # =================================================
        # SAVE MASTER EXPERIMENT RESULTS
        # =================================================

        s = pd.DataFrame(summary)

        s['exploratory_test_overlap'] = bool(

            overlap.any()
        )

        s.to_csv(

            out / 'all_experiments_summary.csv',

            index=False
        )

        end = s.loc[

            s.task == 'end_to_end'

        ].copy()

        end.to_csv(

            out / 'end_to_end_comparison.csv',

            index=False
        )

        # =================================================
        # CALCULATE EXPERIMENTAL DIFFERENCES
        # =================================================

        deltas = []

        for subset, g in end.groupby('subset'):

            vals = g.set_index('experiment')

            comparisons = [

                (
                    'A',
                    'C',
                    'lab addition / single-stage'
                ),

                (
                    'B',
                    'D',
                    'lab addition / two-stage'
                ),

                (
                    'A',
                    'B',
                    'two-stage / historical'
                ),

                (
                    'C',
                    'D',
                    'two-stage / combined'
                )
            ]

            for a, b, contrast in comparisons:

                if a in vals.index and b in vals.index:

                    deltas.append({

                        'subset': subset,

                        'comparison': f'{b} minus {a}',

                        'contrast': contrast,

                        'accuracy_difference_pp':

                            100 * (

                                vals.loc[b, 'accuracy']

                                - vals.loc[a, 'accuracy']
                            ),

                        'macro_f1_difference_pp':

                            100 * (

                                vals.loc[b, 'macro_f1']

                                - vals.loc[a, 'macro_f1']
                            )
                    })

        pd.DataFrame(deltas).to_csv(

            out / 'comparison_differences_percentage_points.csv',

            index=False
        )

        # =================================================
        # GENERATE EXPERIMENT COMPARISON CHARTS
        # =================================================

        for subset, g in end.groupby('subset'):

            g = (

                g.set_index('experiment')

                .reindex(list('ABCD'))
            )

            fig, ax = plt.subplots(

                figsize=(9.5, 5.5)
            )

            xx = np.arange(4)

            w = .34

            bars1 = ax.bar(

                xx - w / 2,

                g.accuracy * 100,

                w,

                label='Accuracy',

                color='#28629A'
            )

            bars2 = ax.bar(

                xx + w / 2,

                g.macro_f1 * 100,

                w,

                label='Macro F1',

                color='#D18E32'
            )

            ax.bar_label(

                bars1,

                fmt='%.2f',

                fontsize=9,

                padding=3
            )

            ax.bar_label(

                bars2,

                fmt='%.2f',

                fontsize=9,

                padding=3
            )

            ax.set_xticks(

                xx,

                [

                    'A: Hist. flat',

                    'B: Hist. two-stage',

                    'C: Combined flat',

                    'D: Combined two-stage'
                ]
            )

            ax.set_ylim(0, 110)

            ax.set_ylabel('Performance (%)')

            ax.set_title(

                'End-to-end results — '

                + subset.replace('_', ' ')
            )

            ax.legend(

                loc='upper center',

                ncol=2
            )

            ax.grid(

                axis='y',

                alpha=.2
            )

            ax.set_axisbelow(True)

            fig.tight_layout()

            fig.savefig(

                out / f'comparison_{subset}.png',

                dpi=300,

                bbox_inches='tight'
            )

            fig.savefig(

                out / f'comparison_{subset}.svg',

                bbox_inches='tight'
            )

            plt.close(fig)

        print(

            '\nFINISHED. Results:',

            out,

            flush=True
        )

    except Exception as exc:

        dump(

            out / 'FAILED.json',

            {

                'error': str(exc),

                'type': type(exc).__name__,

                'completed_input_audits': len(audits)
            }
        )

        dump(

            out / 'input_audit_partial.json',

            audits
        )

        raise


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':

    main()
