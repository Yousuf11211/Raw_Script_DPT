
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Final_Test_Data"

FILES = [
    "Final_benign.csv",
    "Final_ssh_bruteforce.csv",
    "Final_slowloris.csv",
    "Final_syn_flood.csv",
    "Final_portscan.csv",
]

COLUMNS = {
    "timestamp",
    "duration",
    "packets_count",
    "packets_iat_mean",
    "fwd_packets_iat_max",
}

print("=" * 65)
print("FINAL DATASET IAT ANOMALY CHECK")
print("=" * 65)

for filename in FILES:
    path = DATA / filename

    total = 0
    single_packet = 0
    huge_iat = 0
    timestamp_matches = 0

    reader = pd.read_csv(
        path,
        usecols=lambda c: c.strip().lower() in COLUMNS,
        chunksize=20000,
        low_memory=False
    )

    for chunk in reader:
        chunk.columns = chunk.columns.str.strip().str.lower()

        packets = pd.to_numeric(
            chunk["packets_count"],
            errors="coerce"
        )

        iat = pd.to_numeric(
            chunk["packets_iat_mean"],
            errors="coerce"
        )

        timestamps = pd.to_datetime(
            chunk["timestamp"],
            errors="coerce",
            utc=True
        )

        epoch_seconds = timestamps.astype("int64") / 1e9

        is_single = packets == 1
        is_huge = iat > 100_000_000

        is_timestamp = (
            timestamps.notna()
            & np.isclose(
                iat,
                epoch_seconds,
                rtol=0,
                atol=0.01
            )
        )

        total += len(chunk)
        single_packet += int(is_single.sum())
        huge_iat += int(is_huge.sum())
        timestamp_matches += int(is_timestamp.sum())

    print(f"\n{filename}")
    print(f"  Total flows: {total:,}")
    print(f"  Single-packet flows: {single_packet:,}")
    print(f"  IAT above 100 million: {huge_iat:,}")
    print(f"  IAT matches Unix timestamp: {timestamp_matches:,}")
    print(
        f"  Timestamp-matching percentage: "
        f"{timestamp_matches / total * 100:.2f}%"
    )
