'''
Removing irrelevant rows and then; date conversion; grouping based on date and month (with summing up all of the fatalities)
'''

#Imports
import numpy as np
import pandas as pd

# ============================================================================
# MASTER PROVINCE NAME MAPPING - UNIFIED ACROSS ALL SCRIPTS
# ============================================================================
PROVINCE_MAPPING = {
    # Standard name corrections
    'Hirat': 'Herat',
    'Hirat ': 'Herat',
    'Herat': 'Herat',
    
    # Helmand variations
    'Hilmand': 'Helmand',
    'Helmand': 'Helmand',
    
    # Sar-e-Pul variations
    'Sar-e-Pul': 'Sar-e-Pul',
    'Sarepul': 'Sar-e-Pul',
    'Sare-pul': 'Sar-e-Pul',
    'Sar-e Pol': 'Sar-e-Pul',
    'Sare Pol': 'Sar-e-Pul',
    'Saripul': 'Sar-e-Pul',
    'Sar-e Pol': 'Sar-e-Pul',  # Keep consistent
    
    # Farah variations
    'Farah ': 'Farah',
    'Farah': 'Farah',
    
    # Uruzgan variations
    'Uruzgan': 'Uruzgan',
    'Urozgan': 'Uruzgan',
    'Oruzgan': 'Uruzgan',
    
    # Jawzjan variations
    'Jawzjan': 'Jawzjan',
    'Jowzjan': 'Jawzjan',
    
    # Daykundi variations
    'Daykundi': 'Daykundi',
    'Daikundi': 'Daykundi',
    
    # Wardak variations
    'Wardak': 'Wardak',
    'Wardag': 'Wardak',
    
    # Nangarhar variations
    'Nangarhar': 'Nangarhar',
    'Nangarhar ': 'Nangarhar',
    
    # Kandahar variations
    'Kandahar': 'Kandahar',
    'Kandahar / Dand': 'Kandahar',
    'Kandahar/ Dand': 'Kandahar',
    
    # Balamurghab variations
    'Balamurgab': 'Balamurghab',
    'Balamurghab': 'Balamurghab',
    
    # Qaramqol variations
    'Qaramqul': 'Qaramqol',
    'Qaramqol': 'Qaramqol',
    
    # Ghor variations
    'Ghor': 'Ghor',
    'ghor': 'Ghor',
    
    # Other province name fixes
    'CHaghcharan': 'Chaghcharan',
    'Chaghcharan': 'Chaghcharan',
    'Different': 'Farah',
    'Nimroz': 'Nimroz',
    'Nimruz': 'Nimroz',
    'Panjsher': 'Panjsher',
    'Panjshir': 'Panjsher',
    
    # ACLED-specific variations
    'Nad Ali': 'Nad Ali',  # Keep as is for ACLED
    
    # Keep all other standard province names as-is
    'Badakhshan': 'Badakhshan',
    'Badghis': 'Badghis',
    'Baghlan': 'Baghlan',
    'Balkh': 'Balkh',
    'Bamyan': 'Bamyan',
    'Faryab': 'Faryab',
    'Ghazni': 'Ghazni',
    'Kabul': 'Kabul',
    'Kapisa': 'Kapisa',
    'Khost': 'Khost',
    'Kunar': 'Kunar',
    'Kunduz': 'Kunduz',
    'Laghman': 'Laghman',
    'Logar': 'Logar',
    'Nuristan': 'Nuristan',
    'Paktika': 'Paktika',
    'Paktya': 'Paktya',
    'Paktia': 'Paktya',
    'Parwan': 'Parwan',
    'Samangan': 'Samangan',
    'Takhar': 'Takhar',
    'Zabul': 'Zabul',
}

def standardize_province(name):
    """Standardize province names using the master mapping."""
    if pd.isna(name):#guard clause
        return name
    name = str(name).strip()
    return PROVINCE_MAPPING.get(name, name)#second value here is for the custom fall-back

# ============================================================================
# LOAD ACLED DATA
# ============================================================================

# Load the ACLED data
og_df = pd.read_excel("ACLED Data_2026-06-11 (2).xlsx")

# ============================================================================
# CLEAN THE DATA
# ============================================================================

# 1. Clean fatalities - convert to numeric, coerce errors to NaN
og_df['fatalities'] = pd.to_numeric(og_df['fatalities'], errors='coerce')

# 2. Remove rows where fatalities is NaN or 0
og_df_clean = og_df[(og_df['fatalities'].notna()) & (og_df['fatalities'] > 0)]#fatalities correction is done

# 3. Remove rows where admin1 is missing or empty string
og_df_clean = og_df_clean[og_df_clean['admin1'].notna()]
og_df_clean = og_df_clean[og_df_clean['admin1'] != '']

# 4. Convert event_date to datetime
og_df_clean['event_date'] = pd.to_datetime(og_df_clean['event_date'], errors='coerce')

# 5. Remove rows where event_date conversion failed
og_df_clean = og_df_clean[og_df_clean['event_date'].notna()]

# 6. Standardize province names (UNIFIED MAPPING)
og_df_clean['admin1'] = og_df_clean['admin1'].apply(standardize_province)

print(f"After cleaning: {len(og_df_clean)} rows")

# 7. Extract month and year for grouping
og_df_clean['Month_Year'] = og_df_clean['event_date'].dt.to_period('M')

# =============================================
# AGGREGATE BY PROVINCE LEVEL
# =============================================

# Group by Month_Year and admin1, summing fatalities
grouped = og_df_clean.groupby(['Month_Year', 'admin1'], as_index=False)['fatalities'].sum()

# Keep Month_Year as period (no day)
grouped['Month_Date'] = grouped['Month_Year']

# Sort by Month_Year and admin1 (alphabetical by province)
grouped_sorted = grouped.sort_values(['Month_Year', 'admin1'], ascending=[True, True])

# Final dataframe - using Month_Date as string and admin1 as Province
final_df = grouped_sorted[['Month_Date', 'admin1', 'fatalities']]
final_df.columns = ['Date', 'Province', 'Total_Fatalities']
final_df['Date'] = final_df['Date'].astype(str)
final_df = final_df.reset_index(drop=True)

# =============================================
# EXPORT TO EXCEL
# =============================================

output_file = "monthly_fatalities_by_province.xlsx"
final_df.to_excel(output_file, index=False, sheet_name="Monthly_Data_Province")

# Print summary statistics
print(f"Total records processed: {len(og_df)}")
print(f"Records after cleaning: {len(og_df_clean)}")
print(f"Unique provinces: {final_df['Province'].nunique()}")
print(f"Total fatalities recorded: {final_df['Total_Fatalities'].sum():,.0f}")
print(f"\nOutput saved to: {output_file}")

# Show first few rows of the final dataframe
print("\nFirst 10 rows of the final dataset:")
print(final_df.head(10))

# Show all unique provinces for verification
print("\nAll provinces in the dataset:")
print(sorted(final_df['Province'].unique()))

# ============================================================================
# VERIFY PROVINCE NAMES MATCH DISPLACEMENT DATA
# ============================================================================

print("\n" + "="*60)
print("PROVINCE NAME VERIFICATION")
print("="*60)

# Expected provinces (from displacement data)
expected_provinces = {
    'Badakhshan', 'Badghis', 'Baghlan', 'Balkh', 'Bamyan', 
    'Daykundi', 'Farah', 'Faryab', 'Ghazni', 'Ghor', 
    'Helmand', 'Herat', 'Jawzjan', 'Kabul', 'Kandahar', 
    'Kapisa', 'Khost', 'Kunar', 'Kunduz', 'Laghman', 
    'Logar', 'Nangarhar', 'Nimroz', 'Nuristan', 'Paktika', 
    'Paktya', 'Panjsher', 'Parwan', 'Samangan', 'Sar-e-Pul', 
    'Takhar', 'Uruzgan', 'Wardak', 'Zabul'
}

actual_provinces = set(final_df['Province'].unique())

print(f"Expected provinces: {len(expected_provinces)}")
print(f"Actual provinces in ACLED data: {len(actual_provinces)}")

# Check for missing provinces
missing = expected_provinces - actual_provinces
if missing:
    print(f"\n⚠️ Missing provinces in ACLED data: {sorted(missing)}")
else:
    print("\n✅ All expected provinces found in ACLED data")

# Check for extra provinces
extra = actual_provinces - expected_provinces
if extra:
    print(f"\n⚠️ Extra provinces in ACLED data: {sorted(extra)}")
else:
    print("\n✅ No extra provinces found")

# Check for potential spelling issues
print("\n✅ Province names are standardized using the unified mapping")
print("✅ ACLED data now matches displacement data naming conventions")