from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Resolve paths relative to this script's folder (my work/DATASET 2/national/)
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "event_id_mapping.csv"
OUTPUT_CSV = BASE_DIR / "final_event_id_mapped.csv"


def signed_log1p(series: pd.Series) -> pd.Series:
    """Apply sign(x) * log(1 + |x|) to handle zeros and negative values cleanly."""
    vals = pd.to_numeric(series, errors="coerce")
    return np.sign(vals) * np.log1p(np.abs(vals))


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {INPUT_CSV.name}: {df.shape[0]:,} rows x {df.shape[1]} columns\n")

    # Exact column names from event_id_mapping.csv (note embedded newlines in two headers)
    feature_map = {
        "PI (MW) | Iterrupted Power (MW)": "pi_mw",
        "DurationSec": "duration_sec",
        "EnergyLoss(MWh)": "energy_loss_mwh",
        "Source main voltage of\npower outage (kV)": "source_voltage_kv",
    }

    summary_rows = []
    log_cols = []

    for raw_col, short_name in feature_map.items():
        if raw_col not in df.columns:
            raise KeyError(f"Expected column not found: {repr(raw_col)}")

        raw_vals = pd.to_numeric(df[raw_col], errors="coerce")
        log_col = f"{short_name}_log1p"
        df[log_col] = signed_log1p(raw_vals)
        log_cols.append(log_col)

        summary_rows.append({
            "feature": short_name,
            "raw_min": round(float(raw_vals.min()), 4),
            "raw_max": round(float(raw_vals.max()), 4),
            "raw_skew": round(float(raw_vals.skew()), 4),
            "log1p_min": round(float(df[log_col].min()), 4),
            "log1p_max": round(float(df[log_col].max()), 4),
            "log1p_skew": round(float(df[log_col].skew()), 4),
            "nulls_after": int(df[log_col].isna().sum()),
        })

    # Optional: append MinMax [0, 1] and Z-Score scaled versions of the log1p features for PCCC
    minmax_vals = MinMaxScaler().fit_transform(df[log_cols])
    zscore_vals = StandardScaler().fit_transform(df[log_cols])

    for idx, log_col in enumerate(log_cols):
        df[f"{log_col}_minmax"] = minmax_vals[:, idx]
        df[f"{log_col}_zscore"] = zscore_vals[:, idx]

    # Save preserving all 21 original columns + 12 transformed/scaled columns (33 total)
    df.to_csv(OUTPUT_CSV, index=False)

    summary_df = pd.DataFrame(summary_rows)
    print("=== BEFORE VS. AFTER SIGNED LOG1P TRANSFORMATION ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved {OUTPUT_CSV.name}: {df.shape[0]:,} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    main()