from pathlib import Path
import numpy as np
import pandas as pd

# Resolve paths relative to this script's folder (my work\DATASET 2\national\)
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "National_dataset_updated_2008_2022.xlsx"
OUTPUT_FILE = BASE_DIR / "event_id_mapping.csv"

if not INPUT_FILE.exists():
    xlsx_found = [f.name for f in BASE_DIR.glob("*.xlsx")]
    raise FileNotFoundError(
        f"Could not find {INPUT_FILE}. Excel files in {BASE_DIR}: {xlsx_found}"
    )

# 1. Load the main dataset directly from Sheet1 without altering values or dtypes
df_raw = pd.read_excel(INPUT_FILE, sheet_name="Sheet1")

assert len(df_raw) == 40527, f"Expected 40,527 rows, got {len(df_raw)}"
assert df_raw["Unique Event Identifier"].isna().sum() == 0, "Nulls found in Unique Event Identifier"

# 2. Exact columns extracted from Sheet1 using their verbatim headings from the main data
# (Note: two headers in Sheet1 contain a literal newline character '\n')
extracted_cols = [
    "Unique Event Identifier",
    "n° Power Outage",
    "Timestamp",
    "Year",
    "Month",
    "Day",
    "Type",
    "Isolated Event, Common Cause, Cascade suspect",
    "Same event & Different Cause",
    "Main Cause",
    "Region",
    "Network element description source of the\npower outage",
    "Network owner of the source of the power outage",
    "PI (MW) | Iterrupted Power (MW)",
    "DurationSec",
    "EnergyLoss(MWh)",
    "Source main voltage of\npower outage (kV)",
]

# Copy the exact slice with zero value, whitespace, or dtype modifications
extracted_df = df_raw[extracted_cols].copy()

# 3. Compute 1-to-1 row index and event-group pair counts from exact Unique Event Identifier
event_counts = extracted_df["Unique Event Identifier"].value_counts()
event_group_size = extracted_df["Unique Event Identifier"].map(event_counts).astype("int64")
event_num_pairs = ((event_group_size * (event_group_size - 1)) // 2).astype("int64")

index_df = pd.DataFrame({
    "processed_row_idx": np.arange(len(df_raw), dtype="int64"),
    "original_excel_row": np.arange(2, len(df_raw) + 2, dtype="int64"),  # Row 1 is Excel header
    "event_group_size": event_group_size,
    "event_num_same_event_pairs": event_num_pairs,
})

# 4. Combine into the Master Event ID Mapping table and export
master_map = pd.concat([index_df, extracted_df], axis=1)
master_map.to_csv(OUTPUT_FILE, index=False)

# 5. Verify round-trip fidelity of every heading and every cell value against Sheet1
reloaded = pd.read_csv(OUTPUT_FILE)
for col in extracted_cols:
    assert col in reloaded.columns, f"Missing heading: {repr(col)}"
    if pd.api.types.is_numeric_dtype(df_raw[col]):
        assert np.allclose(
            df_raw[col].values, reloaded[col].values, rtol=1e-14, atol=1e-12
        ), f"Numeric mismatch in {repr(col)}"
    else:
        orig_s = df_raw[col].fillna("").astype(str)
        saved_s = reloaded[col].fillna("").astype(str)
        assert (orig_s == saved_s).all(), f"String mismatch in {repr(col)}"

print(f"Saved {OUTPUT_FILE}: {master_map.shape[0]:,} rows x {master_map.shape[1]} columns")
print(f"Unique Event Identifiers: {master_map['Unique Event Identifier'].nunique():,}")
print(f"Total unordered same-event pairs: {int(sum(m * (m - 1) // 2 for m in event_counts)):,}")