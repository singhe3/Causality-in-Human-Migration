'''
This program just simply stack (concatenate vertically) all of the migration data.
'''
import pandas as pd
import numpy as np

print("="*80)
print("MERGING ALL DISPLACEMENT DATA (2017-2021)")
print("="*80)

# ============================================================================
# STEP 1: LOAD ALL INDIVIDUAL YEAR FILES
# ============================================================================

displacement_files = {
    2017: "monthly_displacement_2017_complete.xlsx",
    2018: "monthly_displacement_2018_complete.xlsx",
    2019: "monthly_displacement_2019_complete.xlsx",
    2020: "monthly_displacement_2020_complete.xlsx",
    2021: "monthly_displacement_2021_complete.xlsx"
}

# Load all files into a list of dataframes
dfs = []
for year, filename in displacement_files.items():
    df = pd.read_excel(filename, sheet_name="Complete_Data")
    # Ensure columns are in order
    df = df[['Province', 'Date', 'Outflows', 'Year']]
    print(f"Loaded {year}: {len(df):,} rows")
    dfs.append(df)

# ============================================================================
# STEP 2: CONCATENATE ALL DATA
# ============================================================================

# Stack all dataframes vertically
combined_df = pd.concat(dfs, ignore_index=True)

print(f"\nCombined data: {len(combined_df):,} rows")

# Verify we have correct number of rows
expected_rows = 34 * 60  # 34 provinces × 60 months (Jan 2017 - Dec 2021)
print(f"Expected rows: {expected_rows:,}")
print(f"Actual rows: {len(combined_df):,}")
print(f"Match: {'✅' if len(combined_df) == expected_rows else '❌'}")

# ============================================================================
# STEP 3: SORT AND VERIFY
# ============================================================================

# Sort by Date and Province
combined_df = combined_df.sort_values(['Date', 'Province']).reset_index(drop=True)

# Add a Year-Month column for easier grouping
combined_df['YearMonth'] = combined_df['Date'].dt.strftime('%Y-%m')

# ============================================================================
# STEP 4: VERIFICATION
# ============================================================================

print("\n" + "="*60)
print("VERIFICATION")
print("="*60)

# Check that every province has data for every month
province_month_counts = combined_df.groupby('Province').size()
expected_count = 60  # 5 years × 12 months

print(f"\nExpected records per province: {expected_count}")
provinces_with_issues = province_month_counts[province_month_counts != expected_count]

if len(provinces_with_issues) > 0:
    print(f"⚠️ Provinces with incorrect counts:")
    print(provinces_with_issues)
else:
    print(f"✅ All {len(province_month_counts)} provinces have data for all {expected_count} months")

# Show year summary
year_summary = combined_df.groupby('Year').agg({
    'Outflows': ['sum', 'mean', 'count']
}).round(2)
print("\nYearly Summary:")
print(year_summary)

# Show monthly totals
monthly_totals = combined_df.groupby('Date')['Outflows'].sum().reset_index()
print(f"\nTotal outflows (2017-2021): {combined_df['Outflows'].sum():,.0f}")
print(f"Average monthly outflows: {combined_df['Outflows'].mean():.2f}")
print(f"Maximum monthly outflows: {combined_df['Outflows'].max():,.0f}")

# ============================================================================
# STEP 5: EXPORT TO EXCEL WITH MULTIPLE SHEETS
# ============================================================================

output_file = "displacement_2017_2021_complete_merged.xlsx"

with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    # Main combined data
    combined_df.to_excel(writer, sheet_name='Combined_Data', index=False)
    
    # Summary by year
    year_summary_reset = year_summary.reset_index()
    year_summary_reset.columns = ['Year', 'Total_Outflows', 'Average_Outflows', 'Record_Count']
    year_summary_reset.to_excel(writer, sheet_name='Yearly_Summary', index=False)
    
    # Summary by province
    province_summary = combined_df.groupby('Province').agg({
        'Outflows': ['sum', 'mean', 'max', 'count']
    }).round(2)
    province_summary.columns = ['Total_Outflows', 'Average_Outflows', 'Max_Outflows', 'Record_Count']
    province_summary = province_summary.sort_values('Total_Outflows', ascending=False)
    province_summary.reset_index().to_excel(writer, sheet_name='Province_Summary', index=False)
    
    # Monthly totals (time series)
    monthly_totals.to_excel(writer, sheet_name='Monthly_Totals', index=False)
    
    # Pivot table: Provinces × Years
    pivot_year = combined_df.pivot_table(
        values='Outflows',
        index='Province',
        columns='Year',
        aggfunc='sum',
        fill_value=0
    )
    pivot_year['Total'] = pivot_year.sum(axis=1)
    pivot_year = pivot_year.sort_values('Total', ascending=False)
    pivot_year.to_excel(writer, sheet_name='Province_by_Year')
    
    # Pivot table: Provinces × Months (average over all years)
    pivot_month = combined_df.pivot_table(
        values='Outflows',
        index='Province',
        columns=combined_df['Date'].dt.month,
        aggfunc='mean',
        fill_value=0
    )
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    pivot_month.columns = month_names
    pivot_month['Average'] = pivot_month.mean(axis=1)
    pivot_month = pivot_month.sort_values('Average', ascending=False)
    pivot_month.to_excel(writer, sheet_name='Province_by_Month')

print(f"\n✅ Exported to: {output_file}")

# ============================================================================
# STEP 6: FINAL SUMMARY
# ============================================================================

print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)

print(f"Total records: {len(combined_df):,}")
print(f"Unique provinces: {combined_df['Province'].nunique()}")
print(f"Date range: {combined_df['Date'].min().strftime('%Y-%m')} to {combined_df['Date'].max().strftime('%Y-%m')}")
print(f"Total months: {combined_df['Date'].nunique()}")

print(f"\nTotal outflows (2017-2021): {combined_df['Outflows'].sum():,.0f}")

# Top 5 provinces by total outflows
top_outflows = combined_df.groupby('Province')['Outflows'].sum().sort_values(ascending=False).head(5)
print(f"\nTop 5 provinces by total outflows:")
for province, total in top_outflows.items():
    print(f"  {province}: {total:,.0f}")

# Year with highest outflows
year_totals = combined_df.groupby('Year')['Outflows'].sum()
print(f"\nYear with highest outflows: {year_totals.idxmax()} ({year_totals.max():,.0f})")

# Month with highest average outflows (seasonality)
monthly_avg = combined_df.groupby(combined_df['Date'].dt.month)['Outflows'].mean()
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
print(f"\nMonth with highest average outflows: {month_names[monthly_avg.idxmax()-1]} ({monthly_avg.max():,.0f})")

# Check for any zeros
zero_count = (combined_df['Outflows'] == 0).sum()
print(f"\nZero-value records: {zero_count:,} ({zero_count/len(combined_df)*100:.1f}%)")

print("\n✅ Processing complete!")