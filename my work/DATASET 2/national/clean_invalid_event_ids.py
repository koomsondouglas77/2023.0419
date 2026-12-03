from pathlib import Path
import re
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_XLSX = BASE_DIR / "National_dataset_updated_2008_2022.xlsx"
MAPPED_CSV = BASE_DIR / "event_id_mapping.csv"

OUT_FULL_CLEAN = BASE_DIR / "event_id_mapping_clean.csv"
OUT_2022_CLEAN = BASE_DIR / "event_id_mapping_2022_clean.csv"

# Load from event_id_mapping.csv if already generated; otherwise read Sheet1 directly
if MAPPED_CSV.exists():
    df = pd.read_csv(MAPPED_CSV)
else:
    df = pd.read_excel(RAW_XLSX, sheet_name="Sheet1")
    df.insert(0, "processed_row_idx", range(len(df)))
    df.insert(1, "original_excel_row", range(2, len(df) + 2))

# Drop completely empty trailing rows (ignore generated index columns when checking)
data_cols = [c for c in df.columns if c not in ("processed_row_idx", "original_excel_row")]
df = df.dropna(subset=data_cols, how="all").copy()

# Canonical TERNA Unique Event Identifier formats:
#   1) YYYY-M#ID or YYYY-MM#ID          (e.g., 2008-1#10, 2022-12#3346)
#   2) YYYY-M#ID-SubID or YYYY-MM#ID-SubID (e.g., 2020-06#822-4598, 2022-12#3259-566)
VALID_ID_REGEX = re.compile(r"^\d{4}-\d{1,2}#\d+(?:-\d+)?$")

raw_id_str = df["Unique Event Identifier"].fillna("").astype(str).str.strip()
is_valid_id = (
    df["Unique Event Identifier"].notna()
    & raw_id_str.apply(lambda s: bool(VALID_ID_REGEX.match(s)))
)

invalid_df = df[~is_valid_id].copy()
print(f"Total non-empty rows inspected: {len(df):,}")
print(f"Invalid / missing Event ID rows found: {len(invalid_df)}\n")

print("=== EXACT ROWS WITH INVALID / MISSING EVENT IDs ===")
for _, row in invalid_df.iterrows():
    excel_row = int(row["original_excel_row"]) if pd.notna(row.get("original_excel_row")) else "N/A"
    proc_idx = int(row["processed_row_idx"]) if pd.notna(row.get("processed_row_idx")) else "N/A"
    year_val = int(row["Year"]) if pd.notna(row.get("Year")) else "N/A"
    print(
        f"  Excel Row {excel_row} (idx={proc_idx}, Year={year_val}): "
        f"Unique Event Identifier = {repr(row.get('Unique Event Identifier'))} | "
        f"Timestamp = {repr(row.get('Timestamp'))} | "
        f"Outage# = {repr(row.get('n° Power Outage'))} | "
        f"Cause = {repr(row.get('Main Cause'))}"
    )

# Check if any invalid row belongs to Year == 2022
invalid_2022 = invalid_df[invalid_df["Year"] == 2022]
print(f"\nInvalid rows in Year == 2022: {len(invalid_2022)}")
if len(invalid_2022) > 0:
    print("  -> 2022 affected Excel rows:", invalid_2022["original_excel_row"].dropna().astype(int).tolist())

# Filter out the invalid rows while preserving original_excel_row untouched
df_clean = df[is_valid_id].copy()
df_clean["Unique Event Identifier"] = (
    df_clean["Unique Event Identifier"].astype(str).str.strip()
)

# Recompute event_group_size (m) and event_num_same_event_pairs (m*(m-1)//2)
event_counts = df_clean["Unique Event Identifier"].value_counts()
df_clean["event_group_size"] = df_clean["Unique Event Identifier"].map(event_counts).astype(int)
df_clean["event_num_same_event_pairs"] = (
    df_clean["event_group_size"] * (df_clean["event_group_size"] - 1) // 2
).astype(int)

# Export cleaned full dataset and cleaned 2022 subset (original_excel_row preserved)
df_clean.to_csv(OUT_FULL_CLEAN, index=False)

df_2022_clean = df_clean[df_clean["Year"] == 2022].copy()
counts_2022 = df_2022_clean["Unique Event Identifier"].value_counts()
df_2022_clean["event_group_size"] = df_2022_clean["Unique Event Identifier"].map(counts_2022).astype(int)
df_2022_clean["event_num_same_event_pairs"] = (
    df_2022_clean["event_group_size"] * (df_2022_clean["event_group_size"] - 1) // 2
).astype(int)
df_2022_clean.to_csv(OUT_2022_CLEAN, index=False)

print(f"\nSaved cleaned full mapping ({len(df_clean):,} rows): {OUT_FULL_CLEAN}")
print(f"Saved cleaned 2022 mapping ({len(df_2022_clean):,} rows): {OUT_2022_CLEAN}")