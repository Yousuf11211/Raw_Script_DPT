""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import xgboost as xgb

from sklearn.metrics import f1_score

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

import run_four_experiments as base


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

EXP = ROOT / 'Experiments'

MODEL_DIRS = {

    'C': [
        'Experiment C/single_stage_model'
    ],

    'D': [
        'Experiment D/binary_gatekeeper',
        'Experiment D/multiclass_attack_model'
    ]
}

SEED = 42


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding='utf-8-sig'
        )
    )


def require(ok, message):

    if not ok:

        raise RuntimeError(message)


def labels(folder):

    m = read_json(
        folder / 'label_mapping.json'
    )

    return [
        m[str(i)]
        for i in range(len(m))
    ]


# ============================================================
# LOAD TRAINED XGBOOST MODELS
# ============================================================

def load_models(mode, features, threads, vocab):

    models = []

    names = []

    size = 0

    for relative in MODEL_DIRS[mode]:

        folder = EXP / relative

        path = folder / 'model.ubj'

        info = read_json(
            folder / 'training_info.json'
        )

        # Verify that the model has not changed.

        require(

            base.sha256(path)
            == info['model_sha256'],

            f'Model checksum mismatch: {path}'
        )

        # Verify exact feature ordering.

        require(

            read_json(
                folder / 'features_used.json'
            ) == features,

            f'Feature order mismatch: {folder}'
        )

        model = xgb.Booster()

        model.load_model(
            str(path)
        )

        # Both architectures receive the same
        # CPU thread allocation.

        model.set_param({

            'nthread': threads,

            'device': 'cpu'
        })

        require(

            model.num_features()
            == len(features),

            'Wrong feature count'
        )

        require(

            model.feature_names
            == features,

            'Model feature name mismatch'
        )

        models.append(model)

        names.append(
            labels(folder)
        )

        size += path.stat().st_size

    benign = vocab.index(
        'Benign'
    )

    if mode == 'C':

        require(

            names[0] == vocab,

            'Single-stage label order mismatch'
        )

    else:

        require(

            names[0] == [
                'Benign',
                'Attack'
            ],

            'Wrong binary labels'
        )

        require(

            set(names[1])
            == set(vocab) - {'Benign'},

            'Wrong attack labels'
        )

    remap = np.array(

        [
            vocab.index(c)
            for c in names[-1]
        ],

        dtype=np.int32
    )

    # ========================================================
    # ACTUAL MODEL INFERENCE
    # ========================================================

    def predict(x):

        # ----------------------------------------------------
        # EXPERIMENT C
        # SINGLE-STAGE MULTICLASS CLASSIFICATION
        #
        # Every flow is evaluated by the multiclass model.
        # ----------------------------------------------------

        if mode == 'C':

            probabilities = models[0].inplace_predict(

                x,

                missing=np.nan
            )

            predictions = remap[
                probabilities.argmax(axis=1)
            ]

            return predictions, len(x)

        # ----------------------------------------------------
        # EXPERIMENT D
        # TWO-STAGE CLASSIFICATION
        #
        # Stage 1 evaluates all network flows.
        # Stage 2 evaluates only malicious predictions.
        # ----------------------------------------------------

        gate = models[0].inplace_predict(

            x,

            missing=np.nan

        ).reshape(-1)

        positive = gate >= 0.5

        result = np.full(

            len(x),

            benign,

            dtype=np.int32
        )

        count = int(
            positive.sum()
        )

        # IMPORTANT:
        # Multiclass inference is performed ONLY
        # for rows classified as malicious.

        if count:

            probabilities = models[1].inplace_predict(

                x[positive],

                missing=np.nan
            )

            result[positive] = remap[
                probabilities.argmax(axis=1)
            ]

        return result, count

    return predict, size


# ============================================================
# GENERATE SIMULATED NETWORK WORKLOADS
# ============================================================

def workload(
    y,
    benign,
    n,
    rate,
    repeat,
    attack_mix
):

    # Both architectures receive identical sampled
    # observations for the same scenario and repeat.

    rng = np.random.default_rng(

        np.random.SeedSequence([

            SEED,

            n,

            round(rate * 10000),

            repeat
        ])
    )

    attacks = round(
        n * rate / 100
    )

    benign_count = n - attacks

    parts = []

    # --------------------------------------------------------
    # Sample benign observations.
    # --------------------------------------------------------

    if benign_count:

        parts.append(

            rng.choice(

                np.flatnonzero(
                    y == benign
                ),

                benign_count,

                replace=True
            )
        )

    # --------------------------------------------------------
    # Sample malicious observations.
    # --------------------------------------------------------

    if attacks:

        if attack_mix == 'empirical':

            # Preserve the original attack proportions
            # in the laboratory test dataset.

            parts.append(

                rng.choice(

                    np.flatnonzero(
                        y != benign
                    ),

                    attacks,

                    replace=True
                )
            )

        else:

            # Approximately equal representation of
            # all evaluated attack categories.

            kinds = sorted(
                set(y.tolist()) - {benign}
            )

            q, remainder = divmod(

                attacks,

                len(kinds)
            )

            for i, k in enumerate(kinds):

                count = q + int(
                    i < remainder
                )

                if count:

                    parts.append(

                        rng.choice(

                            np.flatnonzero(
                                y == k
                            ),

                            count,

                            replace=True
                        )
                    )

    ids = np.concatenate(parts)

    rng.shuffle(ids)

    return ids


# ============================================================
# BENCHMARK ONE TRIAL
# ============================================================

def benchmark_trial(
    predict,
    X,
    y,
    ids,
    benign,
    batch,
    vocab
):

    # Model loading, workload generation, warm-up,
    # and metric calculation are excluded from timing.

    proc = psutil.Process()

    predicted = np.empty(

        len(ids),

        dtype=np.int32
    )

    actual = y[ids]

    gc.collect()

    # --------------------------------------------------------
    # Monitor process memory.
    # --------------------------------------------------------

    rss0 = proc.memory_info().rss

    peak = [rss0]

    stop = threading.Event()

    def sample_memory():

        while not stop.is_set():

            peak[0] = max(

                peak[0],

                proc.memory_info().rss
            )

            stop.wait(0.01)

    sampler = threading.Thread(

        target=sample_memory,

        daemon=True
    )

    sampler.start()

    durations = []

    forwarded = 0

    # --------------------------------------------------------
    # Begin CPU and wall-clock measurement.
    # --------------------------------------------------------

    cpu_start = time.process_time()

    start = time.perf_counter()

    try:

        for lo in range(
            0,
            len(ids),
            batch
        ):

            hi = min(

                lo + batch,

                len(ids)
            )

            t = time.perf_counter()

            predictions, calls = predict(

                X[ids[lo:hi]]
            )

            predicted[lo:hi] = predictions

            forwarded += calls

            durations.append(

                time.perf_counter() - t
            )

    finally:

        elapsed = (

            time.perf_counter() - start
        )

        cpu = (

            time.process_time() - cpu_start
        )

        stop.set()

        sampler.join()

    peak[0] = max(

        peak[0],

        proc.memory_info().rss
    )

    # ========================================================
    # BINARY DETECTION METRICS
    # ========================================================

    true_attack = actual != benign

    pred_attack = predicted != benign

    tn = int(

        (
            ~true_attack
            & ~pred_attack
        ).sum()
    )

    fp = int(

        (
            ~true_attack
            & pred_attack
        ).sum()
    )

    fn = int(

        (
            true_attack
            & ~pred_attack
        ).sum()
    )

    tp = int(

        (
            true_attack
            & pred_attack
        ).sum()
    )

    n = len(ids)

    # ========================================================
    # PERFORMANCE AND RESOURCE METRICS
    # ========================================================

    result = dict(

        elapsed_seconds=elapsed,

        throughput_flows_s=n / elapsed,

        amortized_us_per_flow=(
            elapsed * 1e6 / n
        ),

        p95_batch_ms=(

            float(
                np.percentile(
                    durations,
                    95
                )
            ) * 1000
        ),

        cpu_seconds=cpu,

        cpu_percent_one_core=(

            100 * cpu / elapsed
        ),

        baseline_rss_mib=(

            rss0 / 2**20
        ),

        peak_rss_mib=(

            peak[0] / 2**20
        ),

        incremental_peak_rss_mib=(

            (peak[0] - rss0) / 2**20
        ),

        multiclass_rows=forwarded,

        multiclass_rate=forwarded / n,

        actual_attack_rate=(

            (tp + fn) / n
        ),

        accuracy=float(

            (actual == predicted).mean()
        ),

        macro_f1=f1_score(

            actual,

            predicted,

            labels=np.unique(actual),

            average='macro',

            zero_division=0
        ),

        macro_f1_union=f1_score(

            actual,

            predicted,

            average='macro',

            zero_division=0
        ),

        TN=tn,

        FP=fp,

        FN=fn,

        TP=tp,

        false_positive_rate=(

            fp / (fp + tn)

            if fp + tn

            else np.nan
        ),

        attack_recall=(

            tp / (tp + fn)

            if tp + fn

            else np.nan
        ),

        attack_category_recall=(

            float(

                (
                    predicted[true_attack]
                    == actual[true_attack]
                ).mean()
            )

            if tp + fn

            else np.nan
        )
    )

    # --------------------------------------------------------
    # Calculate class-specific recall.
    # --------------------------------------------------------

    for k, name in enumerate(vocab):

        mask = actual == k

        result[
            'support_' + name
        ] = int(
            mask.sum()
        )

        result[
            'recall_' + name
        ] = (

            float(

                (
                    predicted[mask] == k
                ).mean()
            )

            if mask.any()

            else np.nan
        )

    return result


# ============================================================
# WORKER PROCESS
#
# Each model architecture runs in a separate process
# to improve resource measurement comparability.
# ============================================================

def worker(task_path):

    task = read_json(
        task_path
    )

    mode = task['mode']

    with np.load(

        task['cache'],

        allow_pickle=False

    ) as data:

        X = data['X']

        y = data['y']

        expected = data[
            'expected_' + mode
        ]

    predict, model_bytes = load_models(

        mode,

        task['features'],

        task['threads'],

        task['vocab']
    )

    batch = task['batch_size']

    benign = task['vocab'].index(
        'Benign'
    )

    # --------------------------------------------------------
    # Verify that the new conditional inference
    # reproduces the original saved predictions.
    # --------------------------------------------------------

    if task['verify']:

        pred = np.concatenate([

            predict(
                X[i:i + batch]
            )[0]

            for i in range(
                0,
                len(X),
                batch
            )
        ])

        require(

            np.array_equal(
                pred,
                expected
            ),

            f'{mode}: predictions differ from '
            'original saved results. '
            'Check XGBoost version, input CSVs '
            'and model files.'
        )

        print(

            f'  {mode}: original test predictions '
            'reproduced.',

            flush=True
        )

    # --------------------------------------------------------
    # Warm up models before timing.
    # --------------------------------------------------------

    warm_ids = workload(

        y,

        benign,

        min(
            batch,
            4096
        ),

        50,

        999,

        task['attack_mix']
    )

    for _ in range(2):

        predict(
            X[warm_ids]
        )

    # --------------------------------------------------------
    # Execute repeated trials.
    # --------------------------------------------------------

    results = []

    for r in range(
        task['repeats']
    ):

        ids = workload(

            y,

            benign,

            task['n'],

            task['rate'],

            r,

            task['attack_mix']
        )

        result = benchmark_trial(

            predict,

            X,

            y,

            ids,

            benign,

            batch,

            task['vocab']
        )

        results.append(

            dict(

                experiment=mode,

                workload_flows=task['n'],

                requested_attack_percent=task['rate'],

                repeat=r + 1,

                model_size_mib=(
                    model_bytes / 2**20
                ),

                **result
            )
        )

        print(

            f"  {mode} trial {r + 1}: "

            f"{result['throughput_flows_s']:,.0f} "
            "flows/s; "

            f"multiclass "
            f"{result['multiclass_rate']:.1%}; "

            f"accuracy "
            f"{result['accuracy']:.2%}",

            flush=True
        )

    pd.DataFrame(
        results
    ).to_csv(

        task['result'],

        index=False
    )


# ============================================================
# LOAD AND VERIFY ORIGINAL FINAL TEST DATA
# ============================================================

def prepare_test(cache):

    features = read_json(

        EXP / 'features_used.json'
    )

    require(

        len(features)
        == len(set(features))
        == 120,

        'Expected 120 unique features'
    )

    cfg = read_json(

        EXP / 'run_configuration.json'

    )['configuration']

    args = argparse.Namespace(
        **cfg
    )

    old_audit = read_json(

        EXP / 'input_file_audit.json'

    )['files']

    old_hashes = {

        a['file']: a['sha256']

        for a in old_audit

        if a['source'] == 'test'
    }

    overrides = {

        a['file']: a['override']

        for a in old_audit

        if a['source'] == 'test'

        and a.get('override') is not None
    }

    audits = []

    # Reuse the exact preprocessing functions from
    # the original four-experiment script.

    test, _ = base.load_source(

        ROOT,

        ROOT / args.test,

        'test',

        features,

        args,

        overrides,

        audits
    )

    # Verify source CSV checksums.

    require(

        {
            a['file']: a['sha256']
            for a in audits
        } == old_hashes,

        'Final test CSV contents changed since A-D'
    )

    require(

        len(test) == 68765,

        'Expected 68,765 original final test flows'
    )

    vocab = labels(

        EXP / MODEL_DIRS['C'][0]
    )

    to_int = {

        c: i

        for i, c in enumerate(vocab)
    }

    y = test['__label'].map(

        to_int

    ).to_numpy(

        dtype=np.int32
    )

    expected = {}

    # --------------------------------------------------------
    # Check original test manifests.
    # --------------------------------------------------------

    for mode in ['C', 'D']:

        old = pd.read_csv(

            EXP
            / f'Experiment {mode}'
            / 'all_final_test_predictions.csv',

            dtype={
                '__hash': str
            }
        )

        require(

            len(old) == len(test),

            'Test row count mismatch'
        )

        for col in [

            '__file',

            '__row',

            '__label',

            '__hash'
        ]:

            require(

                np.array_equal(

                    old[col].astype(
                        str
                    ).to_numpy(),

                    test[col].astype(
                        str
                    ).to_numpy()
                ),

                f'{mode}: saved test manifest '
                f'mismatch on {col}'
            )

        expected[
            'expected_' + mode
        ] = old['final_prediction'].map(

            to_int

        ).to_numpy(

            dtype=np.int32
        )

    # Store processed data temporarily so each worker
    # uses exactly the same numerical input.

    np.savez(

        cache,

        X=test[features].to_numpy(
            dtype=np.float32
        ),

        y=y,

        **expected
    )

    return (

        features,

        vocab,

        test['__label'].value_counts().to_dict()
    )


# ============================================================
# SAVE EXPERIMENTAL RESULTS
# ============================================================

def save_results(trials, out):

    trials.to_csv(

        out / 'benchmark_trials.csv',

        index=False
    )

    keys = [

        'experiment',

        'workload_flows',

        'requested_attack_percent'
    ]

    numeric = [

        c for c in
        trials.select_dtypes('number').columns

        if c not in keys + ['repeat']
    ]

    # Median values are used to reduce the influence
    # of occasional operating-system interruptions.

    summary = trials.groupby(

        keys,

        as_index=False

    )[numeric].median()

    variation = trials.groupby(

        keys

    )['throughput_flows_s'].agg([

        'min',

        'max',

        'std'

    ]).reset_index()

    summary = summary.merge(

        variation.rename(

            columns={

                'min': 'throughput_min',

                'max': 'throughput_max',

                'std': 'throughput_std'
            }
        ),

        on=keys
    )

    summary.to_csv(

        out / 'benchmark_summary.csv',

        index=False
    )

    # ========================================================
    # COMPARE SINGLE-STAGE AND TWO-STAGE ARCHITECTURES
    # ========================================================

    k = keys[1:]

    c = summary[

        summary.experiment == 'C'

    ].set_index(k)

    d = summary[

        summary.experiment == 'D'

    ].set_index(k)

    comparison = pd.DataFrame(

        index=c.index
    )

    comparison[
        'single_flows_s'
    ] = c.throughput_flows_s

    comparison[
        'two_stage_flows_s'
    ] = d.throughput_flows_s

    comparison[
        'speedup_D_over_C'
    ] = (

        d.throughput_flows_s

        / c.throughput_flows_s
    )

    comparison[
        'time_reduction_percent'
    ] = 100 * (

        1 - d.elapsed_seconds
        / c.elapsed_seconds
    )

    comparison[
        'D_multiclass_rate_percent'
    ] = (

        100 * d.multiclass_rate
    )

    comparison[
        'C_attack_recall_percent'
    ] = (

        100 * c.attack_recall
    )

    comparison[
        'D_attack_recall_percent'
    ] = (

        100 * d.attack_recall
    )

    comparison[
        'C_false_positive_percent'
    ] = (

        100 * c.false_positive_rate
    )

    comparison[
        'D_false_positive_percent'
    ] = (

        100 * d.false_positive_rate
    )

    comparison[
        'C_macro_f1_percent'
    ] = (

        100 * c.macro_f1
    )

    comparison[
        'D_macro_f1_percent'
    ] = (

        100 * d.macro_f1
    )

    comparison[
        'C_peak_rss_mib'
    ] = c.peak_rss_mib

    comparison[
        'D_peak_rss_mib'
    ] = d.peak_rss_mib

    comparison = comparison.reset_index()

    comparison.to_csv(

        out / 'speedup_comparison.csv',

        index=False
    )

    return summary, comparison


# ============================================================
# GENERATE PUBLICATION-QUALITY FIGURES
# ============================================================

def plots(summary, comparison, out):

    folder = out / 'charts'

    folder.mkdir(
        exist_ok=True
    )

    metrics = [

        (
            'throughput_flows_s',
            'Throughput (flows/s)',
            1
        ),

        (
            'amortized_us_per_flow',
            'Amortized time (µs/flow)',
            1
        ),

        (
            'p95_batch_ms',
            '95th percentile batch time (ms)',
            1
        ),

        (
            'peak_rss_mib',
            'Sampled peak process RSS (MiB)',
            1
        ),

        (
            'cpu_percent_one_core',
            'Process CPU (%) — 100% = one core',
            1
        ),

        (
            'multiclass_rate',
            'Flows evaluated by multiclass (%)',
            100
        ),

        (
            'attack_recall',
            'Binary attack recall (%)',
            100
        ),

        (
            'false_positive_rate',
            'False-positive rate (%)',
            100
        ),

        (
            'macro_f1',
            'Macro F1 — observed classes (%)',
            100
        )
    ]

    # Save each figure in PNG and SVG formats.

    def save(fig, path):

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

    # --------------------------------------------------------
    # Generate performance charts for every workload size.
    # --------------------------------------------------------

    for n, group in summary.groupby(
        'workload_flows'
    ):

        for metric, ylabel, factor in metrics:

            fig, ax = plt.subplots(

                figsize=(9, 5)
            )

            for mode, label, color in [

                (
                    'C',
                    'Single-stage',
                    '#28629A'
                ),

                (
                    'D',
                    'Two-stage',
                    '#D18E32'
                )
            ]:

                g = group[

                    group.experiment == mode

                ].sort_values(

                    'requested_attack_percent'
                )

                ax.plot(

                    g.requested_attack_percent,

                    factor * g[metric],

                    marker='o',

                    linewidth=2,

                    label=label,

                    color=color
                )

            ax.set_xscale(
                'log'
            )

            rates = sorted(

                group.requested_attack_percent.unique()
            )

            ax.set_xticks(
                rates
            )

            ax.set_xticklabels([

                f'{v:g}%'

                for v in rates
            ])

            ax.set(

                xlabel=(
                    'Simulated malicious traffic proportion'
                ),

                ylabel=ylabel,

                title=f'{ylabel} — {n:,} flows'
            )

            ax.grid(
                alpha=.25
            )

            ax.legend()

            save(

                fig,

                folder / f'{metric}_{n}'
            )

    # ========================================================
    # SPEEDUP COMPARISON
    # ========================================================

    fig, ax = plt.subplots(

        figsize=(9, 5)
    )

    for n, g in comparison.groupby(
        'workload_flows'
    ):

        g = g.sort_values(
            'requested_attack_percent'
        )

        ax.plot(

            g.requested_attack_percent,

            g.speedup_D_over_C,

            marker='o',

            label=f'{n:,} flows'
        )

    # Reference line:
    # Above 1.0 = two-stage is faster.
    # Below 1.0 = single-stage is faster.

    ax.axhline(

        1,

        color='black',

        linestyle='--',

        linewidth=1
    )

    ax.set_xscale(
        'log'
    )

    rates = sorted(

        comparison.requested_attack_percent.unique()
    )

    ax.set_xticks(
        rates
    )

    ax.set_xticklabels([

        f'{v:g}%'

        for v in rates
    ])

    ax.set(

        xlabel=(
            'Simulated malicious traffic proportion'
        ),

        ylabel=(
            'Two-stage / single-stage throughput'
        ),

        title='Conditional inference speedup'
    )

    ax.grid(
        alpha=.25
    )

    ax.legend()

    save(

        fig,

        folder / 'speedup_comparison'
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    p = argparse.ArgumentParser(

        description=__doc__
    )

    # Workload sizes.

    p.add_argument(

        '--sizes',

        nargs='+',

        type=int,

        default=[

            10000,

            100000,

            1000000
        ]
    )

    # Percentage of malicious observations.

    p.add_argument(

        '--rates',

        nargs='+',

        type=float,

        default=[

            .1,

            1,

            5,

            10,

            50,

            100
        ]
    )

    # Repetitions for every scenario and model.

    p.add_argument(

        '--repeats',

        type=int,

        default=3
    )

    # Equal number of CPU threads for both models.

    p.add_argument(

        '--threads',

        type=int,

        default=4
    )

    # Batch processing size.

    p.add_argument(

        '--batch-size',

        type=int,

        default=4096
    )

    # Attack distribution method.

    p.add_argument(

        '--attack-mix',

        choices=[

            'balanced',

            'empirical'
        ],

        default='balanced'
    )

    # Separate output directory.

    p.add_argument(

        '--output',

        default='Scalability_Evaluation'
    )

    args = p.parse_args()

    require(

        min(

            args.sizes + [

                args.repeats,

                args.threads,

                args.batch_size
            ]

        ) > 0,

        'Positive sizes/settings required'
    )

    require(

        all(
            0 < r <= 100
            for r in args.rates
        ),

        'Rates must be in (0,100]'
    )

    require(

        len(set(args.sizes))
        == len(args.sizes)

        and

        len(set(args.rates))
        == len(args.rates),

        'Duplicate scenarios'
    )

    out = (

        ROOT / args.output

    ).resolve()

    # Do not overwrite earlier experiments.

    out.mkdir(

        parents=True,

        exist_ok=False
    )

    print(

        '=' * 70
    )

    print(

        'SINGLE-STAGE VS TWO-STAGE '
        'SCALABILITY EVALUATION'
    )

    print(

        '=' * 70
    )

    print(

        'Preparing original test data...',

        flush=True
    )

    # --------------------------------------------------------
    # Temporary input cache.
    # Automatically removed when the evaluation finishes.
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory(

        prefix='scalability_'

    ) as temp:

        temp = Path(temp)

        cache = temp / 'test.npz'

        features, vocab, test_counts = prepare_test(

            cache
        )

        # ====================================================
        # SAVE HARDWARE AND SOFTWARE INFORMATION
        # ====================================================

        base.dump(

            out / 'environment.json',

            dict(

                settings=vars(args),

                seed=SEED,

                platform=platform.platform(),

                cpu=platform.processor(),

                logical_cpus=psutil.cpu_count(),

                physical_cpus=psutil.cpu_count(

                    logical=False
                ),

                total_ram_mib=(

                    psutil.virtual_memory().total
                    / 2**20
                ),

                python=sys.version,

                xgboost=xgb.__version__,

                numpy=np.__version__,

                pandas=pd.__version__,

                psutil=psutil.__version__,

                test_counts=test_counts,

                features=features,

                models=MODEL_DIRS,

                scope=(

                    'CPU batch model inference, '
                    'including batch selection and routing; '
                    'excludes capture, feature extraction, '
                    'model loading, SHAP, database and web UI'
                ),

                sampling=(

                    'Synthetic resampling with replacement '
                    'from original final test; same indices '
                    'per paired trial; balanced attack mix '
                    'by default'
                ),

                timing=(

                    'Separate sequential processes per '
                    'scenario/architecture; two warmups; '
                    'median across repetitions; RSS sampled '
                    'every 10 ms; CPU 100% per core; batch '
                    'p95 is not individual online latency'
                )
            )
        )

        frames = []

        verified = set()

        scenario = 0

        # ====================================================
        # RUN EVERY WORKLOAD SIZE AND ATTACK PROPORTION
        # ====================================================

        for n in args.sizes:

            for rate in args.rates:

                print(

                    f'\n===== {n:,} flows | '
                    f'{rate:g}% attacks =====',

                    flush=True
                )

                # Alternate execution order to reduce
                # systematic first/second model timing bias.

                order = (

                    ['C', 'D']

                    if scenario % 2 == 0

                    else ['D', 'C']
                )

                for mode in order:

                    result = temp / 'result.csv'

                    task = dict(

                        mode=mode,

                        n=n,

                        rate=rate,

                        cache=str(cache),

                        features=features,

                        vocab=vocab,

                        result=str(result),

                        verify=(
                            mode not in verified
                        ),

                        threads=args.threads,

                        batch_size=args.batch_size,

                        repeats=args.repeats,

                        attack_mix=args.attack_mix
                    )

                    task_path = temp / 'task.json'

                    base.dump(

                        task_path,

                        task
                    )

                    # Execute each architecture in an
                    # independent Python process.

                    subprocess.run(

                        [

                            sys.executable,

                            str(
                                Path(__file__).resolve()
                            ),

                            '--worker',

                            str(task_path)
                        ],

                        check=True
                    )

                    frames.append(

                        pd.read_csv(result)
                    )

                    verified.add(mode)

                    # Preserve completed results in case
                    # a later trial is interrupted.

                    pd.concat(

                        frames,

                        ignore_index=True

                    ).to_csv(

                        out / 'benchmark_trials.csv',

                        index=False
                    )

                scenario += 1

        # ====================================================
        # COMBINE ALL RESULTS
        # ====================================================

        all_trials = pd.concat(

            frames,

            ignore_index=True
        )

        summary, comparison = save_results(

            all_trials,

            out
        )

        # Generate all publication-quality charts.

        plots(

            summary,

            comparison,

            out
        )

        # Save completion information.

        base.dump(

            out / 'COMPLETED.json',

            {

                'verified_original_predictions':
                    sorted(verified),

                'scenarios':
                    scenario,

                'trials':
                    len(all_trials),

                'models_retrained':
                    False
            }
        )

        # ====================================================
        # PRINT FINAL RESULTS
        # ====================================================

        print(

            '\n' + '=' * 70
        )

        print(

            'FINAL SCALABILITY EVALUATION RESULTS'
        )

        print(

            '=' * 70
        )

        print(

            comparison.to_string(

                index=False
            )
        )

        print(

            '\nResults saved in:',

            out
        )

        print(

            '\nALL BENCHMARKS COMPLETED SUCCESSFULLY'
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':

    if (

        len(sys.argv) == 3

        and sys.argv[1] == '--worker'
    ):

        worker(

            sys.argv[2]
        )

    else:

        main()
