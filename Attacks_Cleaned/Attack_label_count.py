import os
import glob
import pandas as pd
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def audit_dataset_labels():
    print("=" * 60)
    print(" Auditing Dataset Labels (Memory-Efficient)")
    print("=" * 60)

    # Find all CSVs in this folder and any subfolders
    all_csvs = glob.glob(os.path.join(SCRIPT_DIR, "**", "*.csv"), recursive=True)

    if not all_csvs:
        print("Error: No CSV files found.")
        return

    print(f"[+] Found {len(all_csvs)} CSV files. Scanning contents...\n")

    total_counts = Counter()

    for f in all_csvs:
        filename = os.path.basename(f)
        try:
            # 1. Read just the header to find the exact spelling of 'Label' (ignoring case/spaces)
            header = pd.read_csv(f, nrows=0).columns
            label_col = None
            for col in header:
                if str(col).strip().lower() == 'label':
                    label_col = col
                    break

            # 2. Extract only the label column to keep RAM usage near zero
            if label_col:
                df = pd.read_csv(f, usecols=[label_col], low_memory=False)
                # Clean up labels (strip whitespace, unify capitalization if needed)
                cleaned_labels = df[label_col].astype(str).str.strip()
                counts = cleaned_labels.value_counts().to_dict()

                for label, count in counts.items():
                    total_counts[label] += count

                print(f"  ✓ Scanned {filename:<25} ({len(df):,} rows)")
            else:
                # Fallback if the file is missing a 'label' column
                df_preview = pd.read_csv(f, usecols=[0], low_memory=False)
                inferred_label = f"UNKNOWN_{filename}"
                total_counts[inferred_label] += len(df_preview)
                print(f"  ? No label column in {filename} (Counted {len(df_preview):,} rows)")

        except Exception as e:
            print(f"  [!] Error reading {filename}: {e}")

    # 3. Print the final summary table
    print("\n" + "=" * 60)
    print(f" {'EXACT LABEL COUNTS':^58}")
    print("=" * 60)

    total_rows = 0
    for label, count in total_counts.most_common():
        print(f" {label:<40} | {count:>12,}")
        total_rows += count

    print("-" * 60)
    print(f" {'TOTAL ROWS ACROSS ALL FILES':<40} | {total_rows:>12,}")
    print("=" * 60)


if __name__ == "__main__":
    audit_dataset_labels()