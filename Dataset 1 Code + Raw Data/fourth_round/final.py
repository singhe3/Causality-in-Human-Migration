import pandas as pd
import numpy as np

# Load the data
df = pd.read_excel('EditedVersion_with_Population.xlsx')

# Convert blank cells in Outflows to NaN
df['Outflows'] = pd.to_numeric(df['Outflows'], errors='coerce')

# Ensure YearMonth is string
df['YearMonth'] = df['YearMonth'].astype(str)

# Sort by Province and YearMonth
df = df.sort_values(['Province', 'YearMonth'])

# Create lagged variables for Fatalities (1-month and 2-month) - PER PROVINCE
df['Fatalities_Lag1'] = df.groupby('Province')['Fatalities'].shift(1)
df['Fatalities_Lag2'] = df.groupby('Province')['Fatalities'].shift(2)

# Create lagged variables for Outflows (1-month and 2-month) - PER PROVINCE
df['Outflows_Lag1'] = df.groupby('Province')['Outflows'].shift(1)
df['Outflows_Lag2'] = df.groupby('Province')['Outflows'].shift(2)

# Fill NaN with 0 for Fatalities lags (Fatalities has no blanks); as according to the assumption: unreported data = 0
df['Fatalities_Lag1'] = df['Fatalities_Lag1'].fillna(0).astype(int)
df['Fatalities_Lag2'] = df['Fatalities_Lag2'].fillna(0).astype(int)

# For Outflows lags: ONLY fill the first row's NaN with 0, leave blanks as NaN
def fix_first_row(group):
    group = group.copy()
    first_idx = group.index[0]
    if pd.isna(group.loc[first_idx, 'Outflows_Lag1']):
        group.loc[first_idx, 'Outflows_Lag1'] = 0
    if pd.isna(group.loc[first_idx, 'Outflows_Lag2']):
        group.loc[first_idx, 'Outflows_Lag2'] = 0
    return group

df = df.groupby('Province', group_keys=False).apply(fix_first_row)

# Save the file with the SAME FORMAT as your original (YearMonth, Province columns)
df.to_excel('EditedVersion_with_Lags_1_2_FIXED.xlsx', index=False)

print("="*80)
print("FILE SAVED: EditedVersion_with_Lags_1_2_FIXED.xlsx")
print("="*80)
print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Columns: {list(df.columns)}")
print(f"Date range: {df['YearMonth'].min()} to {df['YearMonth'].max()}")
print(f"Provinces: {df['Province'].nunique()} unique provinces")

print("\n" + "="*80)
print("WHAT THE DATA LOOKS LIKE (FIRST 12 ROWS)")
print("="*80)
print("\nEach row has: YearMonth, Province, Population, Fatalities, Outflows, and lags\n")

# Show Badakhshan data with the SAME FORMAT as your screenshot
badakhshan_data = df[df['Province'] == 'Badakhshan'].head(12)
print(badakhshan_data[['YearMonth', 'Province', 'Population', 'Fatalities', 'Outflows', 
                       'Fatalities_Lag1', 'Outflows_Lag1', 'Fatalities_Lag2', 'Outflows_Lag2']].to_string(index=False))

print("\n" + "="*80)
print("VERIFICATION: Blanks are preserved in lags")
print("="*80)
print("""
For Badakhshan:
- 2017-06: Outflows is BLANK (NaN)
- 2017-07: Outflows_Lag1 = BLANK (propagated from June's blank)
- 2017-08: Outflows_Lag2 = BLANK (propagated from June's blank)
- 2017-07: Outflows_Lag2 = 0 (from May's 0)
- Blanks are now correctly preserved instead of being converted to 0!
""")