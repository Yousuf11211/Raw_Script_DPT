import os
import glob
import argparse
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert column names to lowercase and remove surrounding whitespace."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def get_attack_family(filename: str) -> str:
    """
    Group attack files into broad families for balanced sampling.
    This does not change the original attack label.
    """
    name = filename.lower()

    if any(k in name for k in [
        "dos", "ddos", "hulk", "slowhttp",
        "slowloris", "golden", "loic", "hoic"
    ]):
        return "dos_ddos"

    elif any(k in name for k in [
        "brute_force_ssh",
        "brute_force_ftp",
        "hydra"
    ]):
        return "bruteforce"

    elif any(k in name for k in [
        "brute_force_web",
        "brute_force_xss",
        "sql_injection",
        "xss",
        "sql"
    ]):
        return "web_attack"

    elif "bot" in name:
        return "botnet"

    elif "infil" in name:
        return "infiltration"

    return "other_attack"


def ask_label_choice():
    """
    Ask whether to collapse all attack labels to 'attack'
    or preserve the original attack names.
    """
    print("\n" + "=" * 65)
    print(" LABEL MODE")
    print("=" * 65)

    print("\nChoose how labels should be saved:\n")

    print("1. Rename every attack label to 'attack'")
    print("   Recommended for Gatekeeper binary model.\n")

    print("2. Keep the original attack labels")
    print("   Recommended for multiclass attack model.\n")

    while True:
        choice = input("Enter 1 or 2: ").strip()

        if choice == "1":
            print("\n[+] All attack labels will be changed to 'attack'.")
            return True

        elif choice == "2":
            print("\n[+] Original attack labels will be preserved.")
            return False

        else:
            print("[!] Invalid choice. Please enter 1 or 2.")


def build_balanced_dataset(target_total_rows: int, output_filename: str):
    print("=" * 65)
    print(" STRICT SCHEMA ALIGNMENT: ATTACK DATA")
    print("=" * 65)

    rename_labels = ask_label_choice()

    output_path = os.path.join(SCRIPT_DIR, output_filename)

    # Find every CSV recursively.
    all_csvs = glob.glob(
        os.path.join(SCRIPT_DIR, "**", "*.csv"),
        recursive=True
    )

    # Prevent the output file from being used as an input.
    all_csvs = [
        f for f in all_csvs
        if os.path.abspath(f) != os.path.abspath(output_path)
    ]

    if not all_csvs:
        print("Error: No CSV files found.")
        return

    print(f"\n[+] Found {len(all_csvs)} CSV files.")


    # ========================================================
    # STEP 1: FIND UNIVERSAL COLUMN SCHEMA
    # ========================================================

    print("\n[+] Scanning all files for column schemas...")

    all_schemas = []
    readable_files = []

    for filepath in all_csvs:
        try:
            # Read only the header.
            raw_columns = pd.read_csv(filepath, nrows=0).columns

            # Normalize headers exactly the same way used later.
            normalized_columns = {
                str(c).strip().lower()
                for c in raw_columns
            }

            all_schemas.append(normalized_columns)
            readable_files.append(filepath)

        except Exception as e:
            print(
                f"[!] Could not read header: "
                f"{os.path.basename(filepath)}"
            )
            print(f"    Reason: {e}")

    if not all_schemas:
        print("Error: Could not read any CSV schemas.")
        return

    # Keep only columns that exist in EVERY readable CSV.
    universal_columns = sorted(
        set.intersection(*all_schemas)
    )

    print(
        f"[+] Universal matching columns retained: "
        f"{len(universal_columns)}"
    )

    if not universal_columns:
        print("[!] No columns are shared by every CSV.")
        return

    if "label" not in universal_columns:
        print("\n[!] WARNING: 'label' is not present in every CSV.")
        print(
            "[!] The final dataset will not have a universal "
            "label column."
        )


    # ========================================================
    # STEP 2: GROUP FILES INTO ATTACK FAMILIES
    # ========================================================

    print("\n[+] Grouping attack files into families...")

    families = {}

    for filepath in readable_files:
        filename = os.path.basename(filepath)
        family = get_attack_family(filename)

        families.setdefault(family, []).append(filepath)

    print("\nAttack families discovered:")

    for family, files in families.items():
        print(
            f"    {family:<20} "
            f"{len(files)} file(s)"
        )


    # ========================================================
    # STEP 3: LOAD EACH FILE
    # ========================================================

    print("\n[+] Loading attack datasets...")

    family_dfs = {}
    skipped_files = []

    for family, file_list in families.items():
        sub_list = []

        print(f"\nFamily: {family}")

        for filepath in file_list:
            filename = os.path.basename(filepath)

            try:
                # IMPORTANT:
                # Load the CSV first.
                df = pd.read_csv(
                    filepath,
                    low_memory=False
                )

                # THEN normalize the actual DataFrame headers.
                df = clean_columns(df)

                # Check whether every universal column now exists.
                missing_columns = [
                    col for col in universal_columns
                    if col not in df.columns
                ]

                if missing_columns:
                    print(f"    [!] Failed: {filename}")
                    print(
                        f"        Missing "
                        f"{len(missing_columns)} universal columns."
                    )

                    print(
                        f"        Missing examples: "
                        f"{missing_columns[:20]}"
                    )

                    skipped_files.append(filename)
                    continue

                # Keep only the columns shared across every CSV.
                # This also forces the exact same column order.
                df = df[universal_columns].copy()

                print(
                    f"    Loaded {filename:<45} "
                    f"{len(df):>10,} rows | "
                    f"{len(df.columns)} columns"
                )

                sub_list.append(df)

            except Exception as e:
                print(f"    [!] Failed: {filename}")
                print(f"        {e}")

                skipped_files.append(filename)

        if sub_list:
            pooled = pd.concat(
                sub_list,
                ignore_index=True
            )

            family_dfs[family] = pooled

            print(
                f"    Total pooled rows: "
                f"{len(pooled):,}"
            )

        else:
            print(
                f"    [!] WARNING: No usable files "
                f"were loaded for family '{family}'."
            )

    if not family_dfs:
        print("\nError: No attack datasets were successfully loaded.")
        return


    # ========================================================
    # STEP 4: REPORT SKIPPED FILES
    # ========================================================

    print("\n" + "=" * 65)
    print(" FILE LOADING SUMMARY")
    print("=" * 65)

    if skipped_files:
        print(
            f"\n[!] Skipped files: "
            f"{len(skipped_files)}"
        )

        for filename in skipped_files:
            print(f"    - {filename}")

    else:
        print("\n[+] No files were skipped.")


    # ========================================================
    # STEP 5: BALANCED FAMILY ALLOCATION
    # ========================================================

    print("\n" + "=" * 65)
    print(" BALANCING ATTACK FAMILIES")
    print("=" * 65)

    allocated_dfs = []
    remaining_rows = target_total_rows

    # Small families first.
    sorted_families = sorted(
        family_dfs.items(),
        key=lambda x: len(x[1])
    )

    families_left = len(sorted_families)

    for family, df_family in sorted_families:
        available = len(df_family)
        quota = remaining_rows // families_left

        if available <= quota:
            selected = df_family.copy()
            remaining_rows -= available

        else:
            selected = df_family.sample(
                n=quota,
                random_state=42
            )

            remaining_rows -= quota

        allocated_dfs.append(selected)

        print(
            f"{family:<20} "
            f"Available: {available:>10,} | "
            f"Selected: {len(selected):>10,}"
        )

        families_left -= 1


    # ========================================================
    # STEP 6: COMBINE SELECTED DATA
    # ========================================================

    print("\n[+] Combining selected attack data...")

    combined_df = pd.concat(
        allocated_dfs,
        ignore_index=True
    )

    print(
        f"[+] Combined rows before shuffle: "
        f"{len(combined_df):,}"
    )


    # ========================================================
    # STEP 7: HANDLE LABELS
    # ========================================================

    if "label" in combined_df.columns:
        print("\n" + "=" * 65)
        print(" LABEL PROCESSING")
        print("=" * 65)

        combined_df["label"] = (
            combined_df["label"]
            .astype(str)
            .str.strip()
        )

        print("\nLabels before processing:")

        print(
            combined_df["label"]
            .value_counts()
            .to_string()
        )

        print(
            f"\nUnique labels before processing: "
            f"{combined_df['label'].nunique()}"
        )

        if rename_labels:
            # Gatekeeper mode.
            combined_df["label"] = "attack"

            print(
                "\n[+] All attack labels renamed "
                "to 'attack'."
            )

        else:
            # Multiclass mode.
            # Original attack labels are preserved.
            print(
                "\n[+] Original attack labels preserved."
            )

        print("\nFinal label distribution:")

        print(
            combined_df["label"]
            .value_counts()
            .to_string()
        )

        print(
            f"\nUnique final labels: "
            f"{combined_df['label'].nunique()}"
        )

    else:
        print(
            "\n[!] No 'label' column exists "
            "in the universal schema."
        )


    # ========================================================
    # STEP 8: SHUFFLE FINAL DATASET
    # ========================================================

    print("\n[+] Shuffling final dataset...")

    shuffled_df = (
        combined_df
        .sample(
            frac=1.0,
            random_state=42
        )
        .reset_index(drop=True)
    )


    # ========================================================
    # STEP 9: SAVE
    # ========================================================

    shuffled_df.to_csv(
        output_path,
        index=False
    )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print(" COMPLETE")
    print("=" * 65)

    print(
        f"\nSaved rows      : "
        f"{len(shuffled_df):,}"
    )

    print(
        f"Saved columns   : "
        f"{len(shuffled_df.columns)}"
    )

    print(
        f"Universal cols  : "
        f"{len(universal_columns)}"
    )

    print(
        f"Skipped files   : "
        f"{len(skipped_files)}"
    )

    print(
        f"Output file     : "
        f"{output_path}"
    )

    if "label" in shuffled_df.columns:
        print(
            f"Unique labels   : "
            f"{shuffled_df['label'].nunique()}"
        )

        if rename_labels:
            print(
                "Label mode      : "
                "Gatekeeper - all attacks = 'attack'"
            )

        else:
            print(
                "Label mode      : "
                "Multiclass - original attack labels preserved"
            )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Build a balanced attack dataset using only "
            "columns shared by every CSV file."
        )
    )

    parser.add_argument(
        "--max-rows",
        type=int,
        default=200000,
        help="Maximum number of attack rows to include."
    )

    parser.add_argument(
        "--output",
        type=str,
        default="Combined_Attack_Master.csv",
        help="Output CSV filename."
    )

    args = parser.parse_args()

    build_balanced_dataset(
        args.max_rows,
        args.output
    )