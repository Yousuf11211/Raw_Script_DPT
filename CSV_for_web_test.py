
from pathlib import Path
import csv
import random

# =============================================
# USER SETTINGS
# =============================================

NUMBER_OF_FILES = 1   # Change to 2, 5, 10, etc.
ROWS_PER_FILE = 100
BENIGN_PERCENT = 70
RANDOM_SEED = 42

# =============================================
# FOLDER LOCATIONS
# =============================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "Final_Test_Data"
OUTPUT_DIR = INPUT_DIR / "IDS_Test_Batches"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================
# SOURCE CSV FILES
# =============================================

SOURCES = {
    "Benign": "Final_benign.csv",
    "Brute_Force_SSH": "Final_ssh_bruteforce.csv",
    "DoS_Slowloris": "Final_slowloris.csv",
    "DoS_SYN_Flood": "Final_syn_flood.csv",
    "PortScan": "Final_portscan.csv",
}

ATTACK_CLASSES = [
    name for name in SOURCES if name != "Benign"
]

# =============================================
# CALCULATE CLASS DISTRIBUTION
# =============================================

benign_rows = ROWS_PER_FILE * BENIGN_PERCENT // 100
attack_rows = ROWS_PER_FILE - benign_rows

base_count, remainder = divmod(
    attack_rows, len(ATTACK_CLASSES)
)

DISTRIBUTION = {"Benign": benign_rows}

for i, name in enumerate(ATTACK_CLASSES):
    DISTRIBUTION[name] = base_count + (i < remainder)

rng = random.Random(RANDOM_SEED)


# =============================================
# READ CSV USING RESERVOIR SAMPLING
# =============================================

def read_random_pool(path, sample_size):
    """
    Randomly select rows without loading the
    entire CSV into memory.
    """
    selected = []
    total = 0

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError(f"Empty CSV: {path}")

        original = reader.fieldnames
        headers = [h.strip().lower() for h in original]

        if len(headers) != len(set(headers)):
            raise ValueError(
                f"Duplicate normalized headers in {path.name}"
            )

        for record in reader:
            if None in record:
                raise ValueError(
                    f"Malformed row found in {path.name}"
                )

            total += 1

            row = {
                normalized: record[raw]
                for raw, normalized in zip(original, headers)
            }

            if len(selected) < sample_size:
                selected.append(row)
            else:
                index = rng.randrange(total)
                if index < sample_size:
                    selected[index] = row

    return headers, selected, total


# =============================================
# LOAD SOURCE POOLS
# =============================================

pools = {}
expected_headers = None

print("\nLoading Final_Test_Data CSV files...\n")

for label, filename in SOURCES.items():

    path = INPUT_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    needed = DISTRIBUTION[label]

    # Larger pools allow different generated CSVs.
    pool_size = needed * NUMBER_OF_FILES

    headers, rows, total = read_random_pool(
        path, pool_size
    )

    if expected_headers is None:
        expected_headers = headers
    elif set(headers) != set(expected_headers):
        missing = set(expected_headers) - set(headers)
        extra = set(headers) - set(expected_headers)

        raise ValueError(
            f"CSV schema mismatch in {filename}.\n"
            f"Missing: {sorted(missing)}\n"
            f"Extra: {sorted(extra)}"
        )

    if len(rows) < needed:
        raise ValueError(
            f"{filename} has only {len(rows)} rows; "
            f"{needed} required per output CSV."
        )

    pools[label] = rows

    print(
        f"{label}: {total:,} available rows, "
        f"{len(rows):,} sampled into pool"
    )

# Preserve original CSV labels when present.
# If absent, add a label based on the source file.
output_headers = list(expected_headers)

if "label" not in output_headers:
    output_headers.append("label")


# =============================================
# GENERATE TEST CSV FILES
# =============================================

print("\nGenerating test CSV files...\n")

for file_number in range(1, NUMBER_OF_FILES + 1):

    combined = []

    for label, count in DISTRIBUTION.items():

        if count == 0:
            continue

        selected = rng.sample(pools[label], count)

        for source_row in selected:
            row = source_row.copy()

            if "label" not in row:
                row["label"] = label

            combined.append(row)

    rng.shuffle(combined)

    output_path = (
        OUTPUT_DIR /
        f"IDS_Mixed_Test_{file_number:03d}.csv"
    )

    with open(
        output_path, "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=output_headers
        )

        writer.writeheader()
        writer.writerows(combined)

    print(
        f"Created: {output_path.name} "
        f"({len(combined)} rows)"
    )

print("\nDistribution per file:")

for label, count in DISTRIBUTION.items():
    print(f"  {label}: {count}")

print(f"\nOutput folder: {OUTPUT_DIR}")
print("\nCompleted successfully.")
