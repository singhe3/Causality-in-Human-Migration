'''
process_displacement_year function will just process migration data; it sets up a new grid and adds rows of the province for which no data for reported (here the imputed value is 0)
similar process is repeated for fatalities data in the main script.
'''


import pandas as pd
import numpy as np

print("="*80)
print("FIXING DISPLACEMENT DATA - ALL PROVINCES, ALL MONTHS PER YEAR")
print("="*80)

# ============================================================================
# FUNCTION TO PROCESS DISPLACEMENT DATA FOR A SINGLE YEAR
# ============================================================================

def process_displacement_year(input_file, output_file, year):
    """Process a single year of displacement data to include all provinces for all months"""
    
    print(f"\n{'='*60}")
    print(f"PROCESSING {year}")
    print(f"{'='*60}")
    
    # Load the data
    df = pd.read_excel(input_file, sheet_name="Sheet1")
    
    # Rename columns if needed
    if len(df.columns) == 3:
        df.columns = ['Date', 'Province', 'Outflows']
    else:#for fatalities case
        # If there's a Year column, drop it
        df = df[['Date', 'Origin_Province', 'Total_Displaced_Individuals']]
        df.columns = ['Date', 'Province', 'Outflows']
    
    # Extract month from Date (format: "2017-01")
    df['Date'] = pd.to_datetime(df['Date'] + '-01', format='%Y-%m-%d')# saying the day is 1st
    
    print(f"Original data: {len(df)} records")
    print(f"Original provinces: {df['Province'].nunique()}")
    print(f"Date range: {df['Date'].min().strftime('%Y-%m')} to {df['Date'].max().strftime('%Y-%m')}")
    
    # Get all provinces (hardcoded list of 34 Afghan provinces)
    all_provinces = [
        'Badakhshan', 'Badghis', 'Baghlan', 'Balkh', 'Bamyan', 'Daykundi', 
        'Farah', 'Faryab', 'Ghazni', 'Ghor', 'Helmand', 'Herat', 'Jawzjan', 
        'Kabul', 'Kandahar', 'Kapisa', 'Khost', 'Kunar', 'Kunduz', 'Laghman', 
        'Logar', 'Nangarhar', 'Nimroz', 'Nuristan', 'Paktika', 'Paktya', 
        'Panjsher', 'Parwan', 'Samangan', 'Sar-e-Pul', 'Takhar', 'Uruzgan', 
        'Wardak', 'Zabul'
    ]
    
    # Get unique provinces from the data
    data_provinces = sorted(df['Province'].unique())
    print(f"Provinces in data: {len(data_provinces)}")
    
    # Check which provinces are missing
    missing_provinces = set(all_provinces) - set(data_provinces)
    if missing_provinces:
        print(f"⚠️ Missing provinces: {sorted(missing_provinces)}")
    
    # Create all months for this year
    all_months = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-01', freq='MS')
    print(f"All months: {len(all_months)} ({all_months[0].strftime('%Y-%m')} to {all_months[-1].strftime('%Y-%m')})")
    
    # Create complete grid
    complete_grid = pd.DataFrame(
        [(province, date) for province in all_provinces for date in all_months],# a double for loop
        columns=['Province', 'Date']
    )
    
    print(f"Complete grid: {len(complete_grid):,} rows ({len(all_provinces)} provinces × {len(all_months)} months)")
    
    # Merge with actual data
    complete_df = pd.merge(
        complete_grid,
        df[['Date', 'Province', 'Outflows']],
        on=['Date', 'Province'],
        how='left'
    )
    
    # Fill NaN with 0
    complete_df['Outflows'] = complete_df['Outflows'].fillna(0).astype(int)
    
    # Sort
    complete_df = complete_df.sort_values(['Date', 'Province']).reset_index(drop=True)
    
    # Add Year column
    complete_df['Year'] = year
    
    # Verify
    province_counts = complete_df.groupby('Province').size()
    expected = len(all_months)
    
    issues = province_counts[province_counts != expected]
    if len(issues) > 0:
        print(f"⚠️ Issues found: {len(issues)} provinces have incorrect counts")
    else:
        print(f"✅ All {len(all_provinces)} provinces have data for all {expected} months")
    
    # Monthly totals
    monthly_totals = complete_df.groupby('Date')['Outflows'].sum()
    print(f"Total outflows for {year}: {complete_df['Outflows'].sum():,.0f}")
    print(f"Average monthly outflows: {complete_df['Outflows'].mean():.2f}")
    
    # Export
    complete_df.to_excel(output_file, index=False, sheet_name="Complete_Data")
    print(f"✅ Exported to: {output_file}")
    
    return complete_df

# ============================================================================
# PROCESS EACH DISPLACEMENT YEAR
# ============================================================================

# Displacement files
displacement_files = {
    2017: ("monthly_displacement_2017.xlsx", "monthly_displacement_2017_complete.xlsx"),
    2018: ("monthly_displacement_2018.xlsx", "monthly_displacement_2018_complete.xlsx"),
    2019: ("monthly_displacement_2019.xlsx", "monthly_displacement_2019_complete.xlsx"),
    2020: ("monthly_displacement_2020.xlsx", "monthly_displacement_2020_complete.xlsx"),
    2021: ("monthly_displacement_2021.xlsx", "monthly_displacement_2021_complete.xlsx"),
}

displacement_dfs = {}
for year, (input_file, output_file) in displacement_files.items():
    displacement_dfs[year] = process_displacement_year(input_file, output_file, year)

# ============================================================================
# PROCESS FATALITIES DATA
# ============================================================================

print(f"\n{'='*60}")
print("PROCESSING FATALITIES DATA (2017-2021)")
print(f"{'='*60}")

# Load fatalities data
fatalities_df = pd.read_excel("fatalities_complete_2017_to_2021.xlsx")
fatalities_df.columns = ['Date', 'Province', 'Fatalities']

# Convert Date to datetime
fatalities_df['Date'] = pd.to_datetime(fatalities_df['Date'])

print(f"Original fatalities data: {len(fatalities_df)} records")
print(f"Date range: {fatalities_df['Date'].min().strftime('%Y-%m')} to {fatalities_df['Date'].max().strftime('%Y-%m')}")
print(f"Unique provinces: {fatalities_df['Province'].nunique()}")

# Get all provinces (34)
all_provinces = [
    'Badakhshan', 'Badghis', 'Baghlan', 'Balkh', 'Bamyan', 'Daykundi', 
    'Farah', 'Faryab', 'Ghazni', 'Ghor', 'Helmand', 'Herat', 'Jawzjan', 
    'Kabul', 'Kandahar', 'Kapisa', 'Khost', 'Kunar', 'Kunduz', 'Laghman', 
    'Logar', 'Nangarhar', 'Nimroz', 'Nuristan', 'Paktika', 'Paktya', 
    'Panjsher', 'Parwan', 'Samangan', 'Sar-e-Pul', 'Takhar', 'Uruzgan', 
    'Wardak', 'Zabul'
]

# Create all months from Jan 2017 to Dec 2021
all_months = pd.date_range(start='2017-01-01', end='2021-12-01', freq='MS')
print(f"All months: {len(all_months)} ({all_months[0].strftime('%Y-%m')} to {all_months[-1].strftime('%Y-%m')})")

# Create complete grid
complete_grid = pd.DataFrame(
    [(province, date) for province in all_provinces for date in all_months],
    columns=['Province', 'Date']
)

print(f"Complete grid: {len(complete_grid):,} rows ({len(all_provinces)} provinces × {len(all_months)} months)")

# Merge with actual data
fatalities_complete = pd.merge(
    complete_grid,
    fatalities_df[['Date', 'Province', 'Fatalities']],
    on=['Date', 'Province'],
    how='left'
)

# Fill NaN with 0
fatalities_complete['Fatalities'] = fatalities_complete['Fatalities'].fillna(0).astype(int)

# Sort
fatalities_complete = fatalities_complete.sort_values(['Date', 'Province']).reset_index(drop=True)

# Verify
province_counts = fatalities_complete.groupby('Province').size()
expected = len(all_months)

issues = province_counts[province_counts != expected]
if len(issues) > 0:
    print(f"⚠️ Issues found: {len(issues)} provinces have incorrect counts")
else:
    print(f"✅ All {len(all_provinces)} provinces have data for all {expected} months")

# Monthly totals
monthly_totals = fatalities_complete.groupby('Date')['Fatalities'].sum()
print(f"Total fatalities (2017-2021): {fatalities_complete['Fatalities'].sum():,.0f}")
print(f"Average monthly fatalities: {fatalities_complete['Fatalities'].mean():.2f}")

# Export
output_file = "fatalities_complete_2017_to_2021_fixed.xlsx"
fatalities_complete.to_excel(output_file, index=False, sheet_name="Complete_Data")
print(f"✅ Exported to: {output_file}")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("FINAL SUMMARY")
print("="*80)

print("\nDisplacement files created:")
for year, df in displacement_dfs.items():
    print(f"  {year}: {len(df):,} rows, total outflows: {df['Outflows'].sum():,.0f}")

print(f"\nFatalities file created:")
print(f"  {output_file}: {len(fatalities_complete):,} rows, total fatalities: {fatalities_complete['Fatalities'].sum():,.0f}")

print("\n✅ All files processed successfully!")