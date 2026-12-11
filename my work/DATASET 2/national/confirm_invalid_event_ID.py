from pathlib import Path
import pandas as pd

base = Path(r"my work\DATASET 2\national")
xlsx_path = base / "National_dataset_updated_2008_2022.xlsx"

# 1. Check all sheets in the Excel workbook
xls = pd.ExcelFile(xlsx_path)
print("Workbook sheets:", xls.sheet_names)
for sheet in xls.sheet_names:
    s_df = pd.read_excel(xlsx_path, sheet_name=sheet)
    id_cols = [c for c in s_df.columns if "event" in str(c).lower() or "outage" in str(c).lower()]
    print(f"  Sheet '{sheet}' ({len(s_df):,} rows): { {c: int(s_df[c].isna().sum()) for c in id_cols} }")

# 2. Check Sheet1 for zero outage numbers or '#0' event IDs
df = pd.read_excel(xlsx_path, sheet_name="Sheet1")
zero_outage = df[df["n° Power Outage"].fillna(0) == 0]
zero_suffix = df[df["Unique Event Identifier"].astype(str).str.endswith("#0")]
print(f"\nSheet1 rows with n° Power Outage == 0: {len(zero_outage)}")
print(f"Sheet1 rows with Event ID ending in '#0': {len(zero_suffix)}")

# 3. Check row counts of all CSVs in the folder
print("\nCSV files in folder:")
for csv_file in sorted(base.glob("*.csv")):
    c_df = pd.read_csv(csv_file)
    na_id = int(c_df["Unique Event Identifier"].isna().sum()) if "Unique Event Identifier" in c_df.columns else "N/A"
    print(f"  {csv_file.name}: {len(c_df):,} rows (null Event IDs: {na_id})")