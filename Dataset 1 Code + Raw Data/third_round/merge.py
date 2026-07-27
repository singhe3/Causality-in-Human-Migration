#Two dataframes are merged in this program
import pandas as pd
import numpy as np

print("="*80)
print("MERGING DISPLACEMENT AND FATALITIES DATA - 4 COLUMNS ONLY")
print("="*80)

# ============================================================================
# STEP 1: LOAD THE DATA
# ============================================================================

# Load the combined displacement data
displacement_df = pd.read_excel("displacement_2017_2021_complete_merged.xlsx", sheet_name="Combined_Data")

# Load the fatalities data
fatalities_df = pd.read_excel("fatalities_complete_2017_to_2021_fixed.xlsx", sheet_name="Complete_Data")

print(f"Displacement data: {len(displacement_df):,} rows")
print(f"Fatalities data: {len(fatalities_df):,} rows")

# ============================================================================
# STEP 2: ENSURE DATE TYPES ARE CONSISTENT
# ============================================================================

displacement_df['Date'] = pd.to_datetime(displacement_df['Date'])
fatalities_df['Date'] = pd.to_datetime(fatalities_df['Date'])

# ============================================================================
# STEP 3: CREATE YearMonth COLUMN
# ============================================================================

displacement_df['YearMonth'] = displacement_df['Date'].dt.strftime('%Y-%m')
fatalities_df['YearMonth'] = fatalities_df['Date'].dt.strftime('%Y-%m')

# ============================================================================
# STEP 4: MERGE THE DATASETS
# ============================================================================

# Merge on Province and Date, keeping only the 4 columns we need
merged_df = pd.merge(
    displacement_df[['Province', 'YearMonth', 'Outflows']],
    fatalities_df[['Province', 'YearMonth', 'Fatalities']],
    on=['Province', 'YearMonth'],
    how='inner'
)

print(f"\nMerged data: {len(merged_df):,} rows")

# Verify no NaN values
nan_count = merged_df.isna().sum().sum()
print(f"NaN values: {nan_count}")
if nan_count == 0:
    print("✅ No NaN values found!")
else:
    print(f"⚠️ Found {nan_count} NaN values")

# ============================================================================
# STEP 5: SORT AND REORGANIZE
# ============================================================================

# Sort by YearMonth and Province
merged_df = merged_df.sort_values(['YearMonth', 'Province']).reset_index(drop=True)

# Reorder columns
column_order = ['YearMonth', 'Province', 'Fatalities', 'Outflows']
merged_df = merged_df[column_order]

print(f"\nFinal dataset columns: {merged_df.columns.tolist()}")
print(f"Final dataset shape: {merged_df.shape}")

# ============================================================================
# STEP 6: VERIFY DATA INTEGRITY
# ============================================================================

print("\n" + "="*60)
print("VERIFICATION")
print("="*60)

# Check that every province has data for every month
province_month_counts = merged_df.groupby('Province').size()
expected_count = 60  # 5 years × 12 months

print(f"\nExpected records per province: {expected_count}")
provinces_with_issues = province_month_counts[province_month_counts != expected_count]

if len(provinces_with_issues) > 0:
    print(f"⚠️ Provinces with incorrect counts:")
    print(provinces_with_issues)
else:
    print(f"✅ All {len(province_month_counts)} provinces have data for all {expected_count} months")

print(f"\nDate range: {merged_df['YearMonth'].min()} to {merged_df['YearMonth'].max()}")
print(f"Unique provinces: {merged_df['Province'].nunique()}")

# ============================================================================
# STEP 7: SUMMARY STATISTICS
# ============================================================================

print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

print(f"Total Outflows (2017-2021): {merged_df['Outflows'].sum():,.0f}")
print(f"Total Fatalities (2017-2021): {merged_df['Fatalities'].sum():,.0f}")

print(f"\nAverage monthly Outflows: {merged_df['Outflows'].mean():.2f}")
print(f"Average monthly Fatalities: {merged_df['Fatalities'].mean():.2f}")

print(f"\nMax monthly Outflows: {merged_df['Outflows'].max():,.0f}")
print(f"Max monthly Fatalities: {merged_df['Fatalities'].max():,.0f}")

# Correlation between Outflows and Fatalities
correlation = merged_df['Outflows'].corr(merged_df['Fatalities'])
print(f"\nCorrelation between Outflows and Fatalities: {correlation:.3f}")

# ============================================================================
# STEP 8: EXPORT TO EXCEL
# ============================================================================

output_file = "displacement_fatalities_combined_4cols.xlsx"
merged_df.to_excel(output_file, index=False, sheet_name="Combined_Data")

print(f"\n✅ Exported to: {output_file}")

# ============================================================================
# STEP 9: SHOW SAMPLE DATA
# ============================================================================

print("\n" + "="*60)
print("SAMPLE DATA (First 20 rows)")
print("="*60)
print(merged_df.head(20).to_string(index=False))

print("\n" + "="*60)
print("SAMPLE: Kunduz province full time series")
print("="*60)
kunduz_data = merged_df[merged_df['Province'] == 'Kunduz']
print(kunduz_data.to_string(index=False))

# ============================================================================
# STEP 10: FINAL SUMMARY
# ============================================================================

print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)

print(f"Total records: {len(merged_df):,}")
print(f"Total Outflows: {merged_df['Outflows'].sum():,.0f}")
print(f"Total Fatalities: {merged_df['Fatalities'].sum():,.0f}")

print(f"\nTop 5 provinces by outflows:")
top_outflows = merged_df.groupby('Province')['Outflows'].sum().sort_values(ascending=False).head(5)
for province, total in top_outflows.items():
    print(f"  {province}: {total:,.0f}")

print(f"\nTop 5 provinces by fatalities:")
top_fatalities = merged_df.groupby('Province')['Fatalities'].sum().sort_values(ascending=False).head(5)
for province, total in top_fatalities.items():
    print(f"  {province}: {total:,.0f}")

print("\n✅ Processing complete!")