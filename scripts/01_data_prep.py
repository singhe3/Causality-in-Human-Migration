"""
AFGHANISTAN COMPLETE DATA PROCESSING
====================================
Combined pipeline that:
1. Processes displacement data (2018-2021) and ACLED fatalities data
2. Adds lagged variables, incident counts, and per-capita metrics
3. Merges with geographic feature data (roads, population density, poverty rate, etc.)
4. Merges with additional features (Net Attendance, NHLP, ATF, WB Programs, etc.)
5. Outputs final dataset with all columns

Output: merged_dataset_complete.xlsx with Merged_Data, Features_Reference, and New_Features_Summary sheets
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime
import warnings
import os

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS
# ============================================================================

# All 34 Afghanistan provinces
ALL_PROVINCES = [
    'Badakhshan', 'Badghis', 'Baghlan', 'Balkh', 'Bamyan', 
    'Daykundi', 'Farah', 'Faryab', 'Ghazni', 'Ghor', 
    'Helmand', 'Herat', 'Jawzjan', 'Kabul', 'Kandahar', 
    'Kapisa', 'Khost', 'Kunar', 'Kunduz', 'Laghman', 
    'Logar', 'Nangarhar', 'Nimroz', 'Nuristan', 'Paktika', 
    'Paktya', 'Panjsher', 'Parwan', 'Samangan', 'Sar-e-Pul', 
    'Takhar', 'Uruzgan', 'Wardak', 'Zabul'
]

# Month order
MONTH_ORDER = ['January', 'February', 'March', 'April', 'May', 'June', 
               'July', 'August', 'September', 'October', 'November', 'December']

# Province mapping for ACLED data - expanded with missing mappings
PROVINCE_NAME_MAP = {
    'Badakhshan': 'Badakhshan', 'Badakhshan Province': 'Badakhshan',
    'Badakhshan Prov.': 'Badakhshan',
    'Badghis': 'Badghis', 'Badghis Province': 'Badghis',
    'Baghlan': 'Baghlan', 'Baghlan Province': 'Baghlan',
    'Balkh': 'Balkh', 'Balkh Province': 'Balkh',
    'Bamyan': 'Bamyan', 'Bamiyan': 'Bamyan', 'Bamian': 'Bamyan',
    'Daykundi': 'Daykundi', 'Daikundi': 'Daykundi',
    'Farah': 'Farah', 'Farah Province': 'Farah',
    'Faryab': 'Faryab', 'Faryab Province': 'Faryab',
    'Ghazni': 'Ghazni', 'Ghazni Province': 'Ghazni',
    'Ghor': 'Ghor', 'Ghor Province': 'Ghor', 'Ghur': 'Ghor',
    'Helmand': 'Helmand', 'Hilmand': 'Helmand', 'Helmand Province': 'Helmand',
    'Herat': 'Herat', 'Hirat': 'Herat', 'Herat Province': 'Herat',
    'Jawzjan': 'Jawzjan', 'Jowzjan': 'Jawzjan',
    'Kabul': 'Kabul', 'Kabul Province': 'Kabul',
    'Kandahar': 'Kandahar', 'Qandahar': 'Kandahar',
    'Kapisa': 'Kapisa', 'Kapisa Province': 'Kapisa',
    'Khost': 'Khost', 'Khost Province': 'Khost', 'Khōst': 'Khost',
    'Kunar': 'Kunar', 'Kunar Province': 'Kunar', 'Kunarha': 'Kunar',
    'Kunduz': 'Kunduz', 'Kunduz Province': 'Kunduz',
    'Laghman': 'Laghman', 'Laghman Province': 'Laghman',
    'Logar': 'Logar', 'Logar Province': 'Logar', 'Lowgar': 'Logar',
    'Nangarhar': 'Nangarhar', 'Nangarhar Province': 'Nangarhar',
    'Nimroz': 'Nimroz', 'Nimruz': 'Nimroz', 'Nimrooz': 'Nimroz',
    'Nuristan': 'Nuristan', 'Nurestan': 'Nuristan', 'Noristan': 'Nuristan',
    'Paktika': 'Paktika', 'Paktika Province': 'Paktika',
    'Paktya': 'Paktya', 'Paktia': 'Paktya', 'Paktiya': 'Paktya',
    'Panjsher': 'Panjsher', 'Panjshir': 'Panjsher',
    'Parwan': 'Parwan', 'Parwan Province': 'Parwan',
    'Samangan': 'Samangan', 'Samangan Province': 'Samangan',
    'Sar-e-Pul': 'Sar-e-Pul', 'Sar-e-Pol': 'Sar-e-Pul', 'Sarepol': 'Sar-e-Pul',
    'Sar-e Pol': 'Sar-e-Pul', 'Sarepul': 'Sar-e-Pul',
    'Takhar': 'Takhar', 'Takhar Province': 'Takhar',
    'Uruzgan': 'Uruzgan', 'Oruzgan': 'Uruzgan', 'Urozgan': 'Uruzgan',
    'Wardak': 'Wardak', 'Wardak Province': 'Wardak', 'Vardak': 'Wardak',
    'Zabul': 'Zabul', 'Zabul Province': 'Zabul',
}

# Population data for each province
POPULATION_DICT = {
    'Badakhshan': 966789, 'Badghis': 504185, 'Baghlan': 926969,
    'Balkh': 1353626, 'Bamyan': 454633, 'Daykundi': 468178,
    'Farah': 515973, 'Faryab': 1015335, 'Ghazni': 1249376,
    'Ghor': 701653, 'Helmand': 940237, 'Herat': 1928327,
    'Jawzjan': 549900, 'Kabul': 4523718, 'Kandahar': 1252786,
    'Kapisa': 448245, 'Khost': 584075, 'Kunar': 458130,
    'Kunduz': 1029473, 'Laghman': 452922, 'Logar': 398535,
    'Nangarhar': 1545448, 'Nimroz': 167863, 'Nuristan': 150391,
    'Paktika': 441883, 'Paktya': 561200, 'Panjsher': 156001,
    'Parwan': 675795, 'Samangan': 394487, 'Sar-e-Pul': 569043,
    'Takhar': 1000336, 'Uruzgan': 356364, 'Wardak': 606077,
    'Zabul': 309192
}

# Feature file mapping for geographic features
GEO_FEATURE_FILE_MAPPING = {
    'Geography tertiary Road.xlsx': 'Tertiary_Road_Kms',
    'Geography tertiary Road perthou.xlsx': 'Tertiary_Road_PerThou',
    'Geography Primary Road.xlsx': 'Primary_Road_Kms',
    'Geography Primary Road perthou.xlsx': 'Primary_Road_PerThou',
    'Geography secondary Road.xlsx': 'Secondary_Road_Kms',
    'Geography secondary Road perthou.xlsx': 'Secondary_Road_PerThou',
    'Population Density.xlsx': 'Population_Density',
    'Poverty Rate.xlsx': 'Poverty_Rate',
    'Unsecure District - Male.xlsx': 'Unsecure_District_Pct',
    'Accessibility Driving Times.xlsx': 'Travel_Time_Minutes',
}

# Additional feature files
ADDITIONAL_FEATURE_FILES = {
    'Net_Attendence_Ratio.xlsx': {
        'column': 'Net_Attendance_Ratio',
        'description': 'Net primary school attendance ratio (%)'
    },
    'NHLP data.xlsx': {
        'column': 'NHLP_Districts',
        'description': 'Districts with active NHLP'
    },
    'Number of dist with ATF data.xlsx': {
        'column': 'ATF_Districts',
        'description': 'Districts with active ATF program'
    },
    'Overall World Bank Programs.xlsx': {
        'column': 'WB_Programs_Total',
        'description': 'Total World Bank active programs'
    },
    'Total_Area.xlsx': {
        'column': 'Total_Area_SqKm',
        'description': 'Total provincial area (sq km)'
    },
    'Unpaid_Labor.xlsx': {
        'column': 'Unpaid_Labor_Pct',
        'description': 'Unpaid labor percentage'
    },
    'Agriculture Irrigated Security Issues.xlsx': {
        'column': 'Ag_Security_Issues_Pct',
        'description': 'Not cultivating due to security (%)'
    },
    'Agriculture Irrigation Lack of Water.xlsx': {
        'column': 'Ag_Water_Shortage_Pct',
        'description': 'Not cultivating due to water shortage (%)'
    },
    'Agriculture_Area.xlsx': {
        'column': 'Agriculture_Area_SqKm',
        'description': 'Agricultural land area (sq km)'
    },
    'Cultivated_Area.xlsx': {
        'column': 'Cultivated_Area_Pct',
        'description': 'Cultivated land percentage'
    },
    'Elevation_Range.xlsx': {
        'column': 'Elevation_Range_M',
        'description': 'Elevation range (meters)'
    },
    'Elevation_std.xlsx': {
        'column': 'Elevation_Std_M',
        'description': 'Elevation standard deviation'
    },
    'Inhabit_area.xlsx': {
        'column': 'Inhabited_Area_Pct',
        'description': 'Inhabited area percentage'
    },
    'Irrigate_Share.xlsx': {
        'column': 'Irrigated_Cultivated_Pct',
        'description': 'Irrigated cultivated percentage'
    },
    'Literate_Labor_Force.xlsx': {
        'column': 'Literate_Labor_Force_Pct',
        'description': 'Literate labor force percentage'
    },
    'Negative_Shocks.xlsx': {
        'column': 'Negative_Shocks_Pct',
        'description': 'Population with negative shocks (%)'
    },
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def clean_province_name(name):
    """Clean province names for ACLED data."""
    if pd.isna(name):
        return ""
    name = str(name).strip()
    
    suffixes = [
        r'\s*Province\s*$', r'\s*province\s*$', 
        r'\s*Prov\.\s*$', r'\s*prov\.\s*$',
        r'\s*State\s*$', r'\s*state\s*$',
        r'\s*Region\s*$', r'\s*region\s*$',
        r'\s*District\s*$', r'\s*district\s*$',
        r'\s*\(.*?\)\s*$', r'\s*Afghanistan\s*$',
    ]
    
    for suffix in suffixes:
        name = re.sub(suffix, '', name, flags=re.IGNORECASE)
    
    name = re.sub(r'\s+', ' ', name).strip()
    
    if name.lower() in ['hilmand', 'helmand']:
        return 'Helmand'
    
    return name

def map_acled_province(name):
    """Map ACLED province names to standard names."""
    if pd.isna(name):
        return name
    name = str(name).strip()
    cleaned = clean_province_name(name)
    
    if cleaned in PROVINCE_NAME_MAP:
        return PROVINCE_NAME_MAP[cleaned]
    
    for key, value in PROVINCE_NAME_MAP.items():
        if cleaned.lower() == key.lower():
            return value
    
    if cleaned in ALL_PROVINCES:
        return cleaned
    
    for province in ALL_PROVINCES:
        if cleaned.lower() in province.lower() or province.lower() in cleaned.lower():
            return province
    
    return cleaned

def parse_date_flexible(date_val):
    """Parse dates in various formats."""
    if pd.isna(date_val):
        return pd.NaT
    
    if isinstance(date_val, pd.Timestamp):
        return date_val
    
    date_str = str(date_val).strip()
    
    formats = [
        '%Y-%m-%d', '%Y-%m', '%d-%m-%Y', '%m/%d/%Y', '%d/%m/%Y',
        '%b %d, %Y', '%d-%m-%y', '%m-%d-%y', '%Y%m%d', '%d.%m.%Y'
    ]
    
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt)
        except:
            continue
    
    try:
        return pd.to_datetime(date_str)
    except:
        return pd.NaT

def read_feature_file(filepath, value_row=2, value_col_start=2, has_province_row=True):
    """
    Read a feature file and extract values.
    
    File structure:
    - Row 0: Header (indicator definition)
    - Row 1: Province names (starts from column 2)
    - Row 2: Data values (starts from column 2)
    
    Args:
        filepath: Path to Excel file
        value_row: Row containing values (default: 2)
        value_col_start: Starting column for data (default: 2)
        has_province_row: Whether the file has a province name row
    
    Returns:
        dict: {province_name: value}
    """
    try:
        df = pd.read_excel(filepath, sheet_name='Sheet 1', header=None)
        
        # Get province names from row 1 (index 1), starting from column 2
        province_names = []
        if has_province_row and len(df) > 1:
            for col in range(value_col_start, len(df.columns)):
                val = df.iloc[1, col] if len(df) > 1 else None
                if pd.isna(val) or str(val).strip() == '':
                    province_names.append(None)
                else:
                    province_names.append(map_acled_province(str(val).strip()))
        else:
            province_names = ALL_PROVINCES.copy()
        
        # Get values from value_row
        data_values = []
        for col in range(value_col_start, len(df.columns)):
            if len(df) > value_row:
                val = df.iloc[value_row, col]
                try:
                    if isinstance(val, (int, float)):
                        val = float(val)
                    elif isinstance(val, str):
                        cleaned = val.replace('%', '').replace(',', '').replace(' ', '').strip()
                        if cleaned and cleaned != '0':
                            val = float(cleaned)
                        else:
                            val = None
                    else:
                        val = None
                except:
                    val = None
                data_values.append(val)
            else:
                data_values.append(None)
        
        # Create dictionary mapping provinces to values
        data_dict = {}
        for i, prov in enumerate(province_names):
            if prov is not None and prov in ALL_PROVINCES:
                if i < len(data_values) and data_values[i] is not None:
                    data_dict[prov] = data_values[i]
        
        return data_dict
        
    except Exception as e:
        print(f"    Error reading {filepath}: {e}")
        return None

def read_feature_file_simple(filepath, value_row=2, value_col_start=2):
    """
    Read a feature file using the simpler approach (without province row).
    """
    try:
        df = pd.read_excel(filepath, sheet_name='Sheet 1', header=None)
        
        data_values = []
        for col in range(value_col_start, len(df.columns)):
            if len(df) > value_row:
                val = df.iloc[value_row, col]
                try:
                    if isinstance(val, (int, float)):
                        val = float(val)
                    elif isinstance(val, str):
                        cleaned = val.replace('%', '').replace(',', '').replace(' ', '').strip()
                        if cleaned and cleaned != '0':
                            val = float(cleaned)
                        else:
                            val = None
                    else:
                        val = None
                except:
                    val = None
                data_values.append(val)
            else:
                data_values.append(None)
        
        data_dict = {}
        for i, province in enumerate(ALL_PROVINCES):
            if i < len(data_values):
                if data_values[i] is not None:
                    data_dict[province] = data_values[i]
        
        return data_dict
        
    except Exception as e:
        print(f"    Error reading {filepath}: {e}")
        return None

# ============================================================================
# PROCESS DISPLACEMENT DATA (2018-2021)
# ============================================================================

def process_displacement_2018():
    """Process 2018 displacement data."""
    print("  Processing 2018...", end=' ')
    try:
        df = pd.read_csv('afghanistan_conflict_displacements_2018.csv', comment='#')
        df = df.dropna(subset=['DISP_DATE'])
        
        df['Date'] = df['DISP_DATE'].apply(lambda x: parse_date_flexible(x))
        df = df.dropna(subset=['Date'])
        
        df['ORIG_PROV_NAME'] = df['ORIG_PROV_NAME'].str.strip()
        df['DISP_PROV_NAME'] = df['DISP_PROV_NAME'].str.strip()
        
        df = df[df['Date'].dt.year == 2018]
        
        df['DISP_IND'] = pd.to_numeric(df['DISP_IND'], errors='coerce')
        df = df[df['DISP_IND'].notna() & (df['DISP_IND'] > 0)]
        
        df['Month'] = df['Date'].dt.strftime('%B')
        df['Year'] = df['Date'].dt.year
        
        df['Displacement_Type'] = df.apply(
            lambda row: 'same' if row['ORIG_PROV_NAME'] == row['DISP_PROV_NAME'] else 'another',
            axis=1
        )
        
        same_agg = df[df['Displacement_Type'] == 'same'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        same_agg.columns = ['Month', 'Origin_Province', 'Same_Displaced']
        
        another_agg = df[df['Displacement_Type'] == 'another'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        another_agg.columns = ['Month', 'Origin_Province', 'Another_Displaced']
        
        merged = pd.merge(same_agg, another_agg, on=['Month', 'Origin_Province'], how='outer').fillna(0)
        merged['Total_Displaced'] = merged['Same_Displaced'] + merged['Another_Displaced']
        merged['Year'] = 2018
        
        print(f"✓ {len(merged)} records")
        return merged
        
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        return None

def process_displacement_2019():
    """Process 2019 displacement data."""
    print("  Processing 2019...", end=' ')
    try:
        df = pd.read_csv('afghanistan_conflict_displacements_2019.xls', encoding='latin1')
        df = df[~df['DISP_DATE'].astype(str).str.contains('#', na=False)]
        df = df.dropna(subset=['DISP_DATE'])
        
        df['Date'] = df['DISP_DATE'].apply(lambda x: parse_date_flexible(x))
        df = df.dropna(subset=['Date'])
        
        df['ORIG_PROV_NAME'] = df['ORIG_PROV_NAME'].str.strip()
        df['DISP_PROV_NAME'] = df['DISP_PROV_NAME'].str.strip()
        
        df = df[df['Date'].dt.year == 2019]
        
        df['DISP_IND'] = pd.to_numeric(df['DISP_IND'], errors='coerce')
        df = df[df['DISP_IND'].notna() & (df['DISP_IND'] > 0)]
        
        df['Month'] = df['Date'].dt.strftime('%B')
        df['Year'] = df['Date'].dt.year
        
        df['Displacement_Type'] = df.apply(
            lambda row: 'same' if row['ORIG_PROV_NAME'] == row['DISP_PROV_NAME'] else 'another',
            axis=1
        )
        
        same_agg = df[df['Displacement_Type'] == 'same'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        same_agg.columns = ['Month', 'Origin_Province', 'Same_Displaced']
        
        another_agg = df[df['Displacement_Type'] == 'another'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        another_agg.columns = ['Month', 'Origin_Province', 'Another_Displaced']
        
        merged = pd.merge(same_agg, another_agg, on=['Month', 'Origin_Province'], how='outer').fillna(0)
        merged['Total_Displaced'] = merged['Same_Displaced'] + merged['Another_Displaced']
        merged['Year'] = 2019
        
        print(f"✓ {len(merged)} records")
        return merged
        
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        return None

def process_displacement_2020():
    """Process 2020 displacement data."""
    print("  Processing 2020...", end=' ')
    try:
        df = pd.read_excel('afghanistan_conflict_displacements_2020.xlsx', sheet_name='Data')
        df = df[~df['DISP_DATE'].astype(str).str.contains('#', na=False)]
        df = df.dropna(subset=['DISP_DATE'])
        
        df['Date'] = df['DISP_DATE'].apply(lambda x: parse_date_flexible(x))
        df = df.dropna(subset=['Date'])
        
        df['ORIG_PROV_NAME'] = df['ORIG_PROV_NAME'].str.strip()
        df['DISP_PROV_NAME'] = df['DISP_PROV_NAME'].str.strip()
        
        df = df[df['Date'].dt.year == 2020]
        
        df['DISP_IND'] = pd.to_numeric(df['DISP_IND'], errors='coerce')
        df = df[df['DISP_IND'].notna() & (df['DISP_IND'] > 0)]
        
        df['Month'] = df['Date'].dt.strftime('%B')
        df['Year'] = df['Date'].dt.year
        
        df['Displacement_Type'] = df.apply(
            lambda row: 'same' if row['ORIG_PROV_NAME'] == row['DISP_PROV_NAME'] else 'another',
            axis=1
        )
        
        same_agg = df[df['Displacement_Type'] == 'same'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        same_agg.columns = ['Month', 'Origin_Province', 'Same_Displaced']
        
        another_agg = df[df['Displacement_Type'] == 'another'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        another_agg.columns = ['Month', 'Origin_Province', 'Another_Displaced']
        
        merged = pd.merge(same_agg, another_agg, on=['Month', 'Origin_Province'], how='outer').fillna(0)
        merged['Total_Displaced'] = merged['Same_Displaced'] + merged['Another_Displaced']
        merged['Year'] = 2020
        
        print(f"✓ {len(merged)} records")
        return merged
        
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        return None

def process_displacement_2021():
    """Process 2021 displacement data."""
    print("  Processing 2021...", end=' ')
    try:
        df = pd.read_excel('afghanistan_conflict_displacements_2021.xlsx', sheet_name='Data')
        df = df[~df['DISP_DATE'].astype(str).str.contains('#', na=False)]
        df = df.dropna(subset=['DISP_DATE'])
        
        df['Date'] = df['DISP_DATE'].apply(lambda x: parse_date_flexible(x))
        df = df.dropna(subset=['Date'])
        
        df['ORIG_PROV_NAME'] = df['ORIG_PROV_NAME'].str.strip()
        df['DISP_PROV_NAME'] = df['DISP_PROV_NAME'].str.strip()
        
        df = df[df['Date'].dt.year == 2021]
        
        df['DISP_IND'] = pd.to_numeric(df['DISP_IND'], errors='coerce')
        df = df[df['DISP_IND'].notna() & (df['DISP_IND'] > 0)]
        
        df['Month'] = df['Date'].dt.strftime('%B')
        df['Year'] = df['Date'].dt.year
        
        df['Displacement_Type'] = df.apply(
            lambda row: 'same' if row['ORIG_PROV_NAME'] == row['DISP_PROV_NAME'] else 'another',
            axis=1
        )
        
        same_agg = df[df['Displacement_Type'] == 'same'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        same_agg.columns = ['Month', 'Origin_Province', 'Same_Displaced']
        
        another_agg = df[df['Displacement_Type'] == 'another'].groupby(['Month', 'ORIG_PROV_NAME'])['DISP_IND'].sum().reset_index()
        another_agg.columns = ['Month', 'Origin_Province', 'Another_Displaced']
        
        merged = pd.merge(same_agg, another_agg, on=['Month', 'Origin_Province'], how='outer').fillna(0)
        merged['Total_Displaced'] = merged['Same_Displaced'] + merged['Another_Displaced']
        merged['Year'] = 2021
        
        print(f"✓ {len(merged)} records")
        return merged
        
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        return None

def fill_all_months(df, start_year=2018, end_year=2021):
    """Fill in all months for all provinces."""
    all_months = []
    for year in range(start_year, end_year + 1):
        for month in MONTH_ORDER:
            all_months.append({'Month': month, 'Year': year})
    
    all_combinations = []
    for month_info in all_months:
        for province in ALL_PROVINCES:
            all_combinations.append({
                'Month': month_info['Month'],
                'Year': month_info['Year'],
                'Origin_Province': province
            })
    
    complete_df = pd.DataFrame(all_combinations)
    
    result = pd.merge(complete_df, df, on=['Month', 'Year', 'Origin_Province'], how='left')
    
    for col in ['Same_Displaced', 'Another_Displaced', 'Total_Displaced']:
        if col in result.columns:
            result[col] = result[col].fillna(0)
        else:
            result[col] = 0
    
    result['%Another'] = (result['Another_Displaced'] / result['Total_Displaced'] * 100).round(2)
    result['%Another'] = result['%Another'].fillna(0).replace([np.inf, -np.inf], 0)
    
    month_num_map = {month: i+1 for i, month in enumerate(MONTH_ORDER)}
    result['Month_Num'] = result['Month'].map(month_num_map)
    result['Date'] = result['Year'].astype(str) + '-' + result['Month_Num'].astype(str).str.zfill(2)
    
    result = result.sort_values(['Year', 'Month_Num', 'Origin_Province'])
    
    return result

def process_all_displacement():
    """Process all displacement years and combine."""
    print("\n" + "="*60)
    print("PROCESSING DISPLACEMENT DATA (2018-2021)")
    print("="*60)
    
    all_data = []
    
    year_functions = [
        process_displacement_2018,
        process_displacement_2019,
        process_displacement_2020,
        process_displacement_2021
    ]
    
    for func in year_functions:
        result = func()
        if result is not None and len(result) > 0:
            all_data.append(result)
    
    if not all_data:
        print("  No displacement data found!")
        return None
    
    combined = pd.concat(all_data, ignore_index=True)
    print(f"\n  Combined {len(combined)} records from all years")
    
    complete = fill_all_months(combined)
    print(f"  Complete dataset: {len(complete)} rows")
    
    return complete

# ============================================================================
# PROCESS ACLED DATA
# ============================================================================

def process_acled_fatalities():
    """Process ACLED fatalities data."""
    print("\n" + "="*60)
    print("PROCESSING ACLED FATALITIES DATA")
    print("="*60)
    
    try:
        df = pd.read_excel('ACLED Data_2026-06-11 (2).xlsx')
        print(f"  Loaded ACLED data: {len(df)} rows")
        
        df['fatalities'] = pd.to_numeric(df['fatalities'], errors='coerce')
        df = df[df['fatalities'].notna() & (df['fatalities'] > 0)]
        
        df['admin1'] = df['admin1'].apply(map_acled_province)
        df = df[df['admin1'].notna() & (df['admin1'] != '')]
        df = df[df['admin1'].isin(ALL_PROVINCES)]
        
        df['event_date'] = pd.to_datetime(df['event_date'], errors='coerce')
        df = df[df['event_date'].notna()]
        
        df = df[(df['event_date'].dt.year >= 2018) & (df['event_date'].dt.year <= 2021)]
        
        df['YearMonth'] = df['event_date'].dt.strftime('%Y-%m')
        df['Province'] = df['admin1']
        
        fatalities_agg = df.groupby(['YearMonth', 'Province'])['fatalities'].sum().reset_index()
        fatalities_agg.columns = ['Date', 'Origin', 'Fatalities']
        
        print(f"  Aggregated fatalities: {len(fatalities_agg)} records")
        return fatalities_agg, df
        
    except FileNotFoundError:
        print("  ✗ ACLED file not found")
        return None, None
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        return None, None

def process_acled_incidents(df_raw):
    """Count incidents from raw ACLED data."""
    print("\n" + "="*60)
    print("COUNTING ACLED INCIDENTS")
    print("="*60)
    
    try:
        if df_raw is None:
            df_raw = pd.read_excel('ACLED Data_2026-06-11 (2).xlsx')
        
        df_raw['admin1'] = df_raw['admin1'].apply(map_acled_province)
        df_raw = df_raw[df_raw['admin1'].notna() & (df_raw['admin1'] != '')]
        df_raw = df_raw[df_raw['admin1'].isin(ALL_PROVINCES)]
        
        df_raw['event_date'] = pd.to_datetime(df_raw['event_date'], errors='coerce')
        df_raw = df_raw[df_raw['event_date'].notna()]
        
        df_raw = df_raw[(df_raw['event_date'].dt.year >= 2018) & (df_raw['event_date'].dt.year <= 2021)]
        
        df_raw['YearMonth'] = df_raw['event_date'].dt.strftime('%Y-%m')
        df_raw['Province'] = df_raw['admin1']
        
        incident_counts = df_raw.groupby(['YearMonth', 'Province']).size().reset_index(name='incident_count')
        incident_counts.columns = ['Date', 'Origin', 'incident_count']
        
        print(f"  Counted {len(incident_counts)} province-month incident counts")
        print(f"  Total incidents: {incident_counts['incident_count'].sum():,}")
        return incident_counts
        
    except Exception as e:
        print(f"  ✗ Error counting incidents: {str(e)}")
        return None

# ============================================================================
# MERGE ALL DATA
# ============================================================================

def merge_all_data(displacement_df, fatalities_df, incident_df):
    """Merge all data sources into final dataset."""
    print("\n" + "="*60)
    print("MERGING ALL DATA")
    print("="*60)
    
    if displacement_df is None:
        print("  Missing displacement data!")
        return None
    
    base_df = displacement_df[['Date', 'Origin_Province', 'Total_Displaced', '%Another']].copy()
    base_df.columns = ['Date', 'Origin', 'Total_Displaced', '%Another']
    
    base_df['Population'] = base_df['Origin'].map(POPULATION_DICT)
    
    if fatalities_df is not None:
        fatalities_df['Date'] = fatalities_df['Date'].astype(str)
        base_df = pd.merge(base_df, fatalities_df, on=['Date', 'Origin'], how='left')
        base_df['Fatalities'] = base_df['Fatalities'].fillna(0).astype(int)
    else:
        base_df['Fatalities'] = 0
    
    outflows_df = displacement_df[['Date', 'Origin_Province', 'Another_Displaced']].copy()
    outflows_df.columns = ['Date', 'Origin', 'Outflows']
    base_df = pd.merge(base_df, outflows_df, on=['Date', 'Origin'], how='left')
    base_df['Outflows'] = base_df['Outflows'].fillna(0).astype(int)
    
    if incident_df is not None:
        base_df = pd.merge(base_df, incident_df, on=['Date', 'Origin'], how='left')
        base_df['incident_count'] = base_df['incident_count'].fillna(0).astype(int)
    else:
        base_df['incident_count'] = 0
    
    # Filter to correct date range (May 2018 to November 2021)
    base_df = base_df[(base_df['Date'] >= '2018-05') & (base_df['Date'] <= '2021-11')]
    
    base_df = base_df.sort_values(['Date', 'Origin']).reset_index(drop=True)
    
    print(f"  Merged dataset: {len(base_df)} rows")
    print(f"  Date range: {base_df['Date'].min()} to {base_df['Date'].max()}")
    print(f"  Removed 2018-03 and 2018-04 data ({34 * 2} rows removed)")
    return base_df

# ============================================================================
# ADD LAGGED VARIABLES
# ============================================================================

def add_lagged_variables(df):
    """Add 1-month and 2-month lagged variables."""
    print("\n" + "="*60)
    print("ADDING LAGGED VARIABLES")
    print("="*60)
    
    df['Date_dt'] = pd.to_datetime(df['Date'] + '-01', format='%Y-%m-%d')
    df = df.sort_values(['Origin', 'Date_dt']).reset_index(drop=True)
    
    df['Fatalities_Lag1'] = df.groupby('Origin')['Fatalities'].shift(1)
    df['Fatalities_Lag2'] = df.groupby('Origin')['Fatalities'].shift(2)
    df['Outflows_Lag1'] = df.groupby('Origin')['Outflows'].shift(1)
    df['Outflows_Lag2'] = df.groupby('Origin')['Outflows'].shift(2)
    
    df['Fatalities_Lag1'] = df['Fatalities_Lag1'].fillna(0).astype(int)
    df['Fatalities_Lag2'] = df['Fatalities_Lag2'].fillna(0).astype(int)
    
    def fix_first_row(group):
        group = group.copy()
        first_idx = group.index[0]
        if pd.isna(group.loc[first_idx, 'Outflows_Lag1']):
            group.loc[first_idx, 'Outflows_Lag1'] = 0
        if pd.isna(group.loc[first_idx, 'Outflows_Lag2']):
            group.loc[first_idx, 'Outflows_Lag2'] = 0
        return group
    
    df = df.groupby('Origin', group_keys=False).apply(fix_first_row)
    
    df = df.drop('Date_dt', axis=1)
    
    print(f"  Added lagged variables")
    return df

# ============================================================================
# ADD PER-CAPITA COLUMNS
# ============================================================================

def add_per_capita_columns(df):
    """Add per-capita columns."""
    print("\n" + "="*60)
    print("ADDING PER-CAPITA COLUMNS")
    print("="*60)
    
    df['fatalities_per_capita'] = df['Fatalities'] / df['Population']
    df['fatalities_per_capita'] = df['fatalities_per_capita'].replace([np.inf, -np.inf], np.nan)
    
    df['outflow_per_capita'] = df['Outflows'] / df['Population']
    df['outflow_per_capita'] = df['outflow_per_capita'].replace([np.inf, -np.inf], np.nan)
    
    print(f"  Added per-capita columns")
    return df

# ============================================================================
# ADD Pct_Outflow_6Month COLUMN
# ============================================================================

def add_pct_outflow_6month(df):
    """Add 6-month outflow percentage column."""
    print("\n" + "="*60)
    print("ADDING 6-MONTH OUTFLOW PERCENTAGE")
    print("="*60)
    
    df['Date_dt'] = pd.to_datetime(df['Date'] + '-01', format='%Y-%m-%d')
    df = df.sort_values(['Origin', 'Date_dt']).reset_index(drop=True)
    
    df['Outflows_6Month'] = df.groupby('Origin')['Outflows'].rolling(6, min_periods=1).sum().reset_index(level=0, drop=True)
    df['Total_Displaced_6Month'] = df.groupby('Origin')['Total_Displaced'].rolling(6, min_periods=1).sum().reset_index(level=0, drop=True)
    
    df['Pct_Outflow_6Month'] = (df['Outflows_6Month'] / df['Total_Displaced_6Month'] * 100).round(2)
    df['Pct_Outflow_6Month'] = df['Pct_Outflow_6Month'].fillna(0).replace([np.inf, -np.inf], 0)
    
    df = df.drop(['Date_dt', 'Outflows_6Month', 'Total_Displaced_6Month'], axis=1)
    
    print(f"  Added 6-month outflow percentage column")
    return df

# ============================================================================
# LOAD ALL FEATURES
# ============================================================================

def load_geo_features():
    """Load geographic feature files."""
    print("\n" + "="*60)
    print("LOADING GEOGRAPHIC FEATURES")
    print("="*60)
    
    all_features = {}
    
    for filename, feature_name in GEO_FEATURE_FILE_MAPPING.items():
        if os.path.exists(filename):
            print(f"  Reading {filename} -> {feature_name}")
            data_dict = read_feature_file_simple(filename)
            
            if data_dict is not None and len(data_dict) > 0:
                all_features[feature_name] = pd.Series(data_dict)
                print(f"    ✓ Loaded {len(data_dict)} provinces")
            else:
                print(f"    ✗ Failed to load data from {filename}")
        else:
            print(f"    ✗ File not found: {filename}")
    
    if all_features:
        features_df = pd.DataFrame(all_features)
        print(f"\n  Geographic features shape: {features_df.shape}")
        print(f"  Features columns: {features_df.columns.tolist()}")
        return features_df
    else:
        print("  No geographic features were loaded!")
        return None

def load_additional_features():
    """Load additional feature files."""
    print("\n" + "="*60)
    print("LOADING ADDITIONAL FEATURES")
    print("="*60)
    
    all_features = {}
    descriptions = {}
    
    for filename, config in ADDITIONAL_FEATURE_FILES.items():
        if os.path.exists(filename):
            print(f"  Reading {filename} -> {config['column']}")
            data_dict = read_feature_file_simple(filename)
            
            if data_dict is not None and len(data_dict) > 0:
                all_features[config['column']] = pd.Series(data_dict)
                descriptions[config['column']] = config['description']
                print(f"    ✓ Loaded {len(data_dict)} provinces")
            else:
                print(f"    ✗ Failed to load data from {filename}")
        else:
            print(f"    ✗ File not found: {filename}")
    
    if all_features:
        features_df = pd.DataFrame(all_features)
        print(f"\n  Additional features shape: {features_df.shape}")
        print(f"  Features columns: {features_df.columns.tolist()}")
        return features_df, descriptions
    else:
        print("  No additional features were loaded!")
        return None, {}

def load_all_features():
    """Load all features (geographic and additional)."""
    geo_features = load_geo_features()
    additional_features, descriptions = load_additional_features()
    
    # Combine all features
    all_features = {}
    
    if geo_features is not None:
        for col in geo_features.columns:
            all_features[col] = geo_features[col]
    
    if additional_features is not None:
        for col in additional_features.columns:
            all_features[col] = additional_features[col]
    
    if all_features:
        combined_df = pd.DataFrame(all_features)
        print("\n" + "="*60)
        print("COMBINED FEATURES SUMMARY")
        print("="*60)
        print(f"  Total features: {len(combined_df.columns)}")
        print(f"  Features: {combined_df.columns.tolist()}")
        return combined_df, descriptions
    else:
        print("  No features were loaded!")
        return None, {}

# ============================================================================
# CREATE FINAL OUTPUT
# ============================================================================

def create_final_output():
    """Create the final output file with all data."""
    print("="*80)
    print("CREATING FINAL DATASET")
    print("="*80)
    
    # Process displacement data
    displacement_df = process_all_displacement()
    if displacement_df is None:
        print("❌ Failed to process displacement data")
        return
    
    # Process ACLED data
    fatalities_df, raw_acled = process_acled_fatalities()
    incident_df = process_acled_incidents(raw_acled)
    
    # Merge all data
    merged_df = merge_all_data(displacement_df, fatalities_df, incident_df)
    if merged_df is None:
        print("❌ Failed to merge data")
        return
    
    # Add lagged variables
    final_df = add_lagged_variables(merged_df)
    
    # Add per-capita columns
    final_df = add_per_capita_columns(final_df)
    
    # Add 6-month outflow percentage
    final_df = add_pct_outflow_6month(final_df)
    
    # Load all features
    features_df, descriptions = load_all_features()
    
    if features_df is not None:
        # Clean main dataset
        final_df['Origin'] = final_df['Origin'].astype(str).str.strip()
        
        # Reset index to make Province a column for merging
        features_for_merge = features_df.reset_index()
        features_for_merge.columns = ['Province'] + list(features_df.columns)
        
        # Merge features
        final_df = final_df.merge(features_for_merge, left_on='Origin', right_on='Province', how='left')
        final_df = final_df.drop('Province', axis=1)
        
        # Round numeric columns
        numeric_cols = features_df.columns.tolist()
        for col in numeric_cols:
            if col in final_df.columns:
                final_df[col] = pd.to_numeric(final_df[col], errors='coerce').round(2)
    
    # Define column order
    column_order = [
        'Date', 'Origin', 'Total_Displaced', '%Another', 'Population',
        'Fatalities', 'Outflows', 'Fatalities_Lag1', 'Fatalities_Lag2',
        'Outflows_Lag1', 'Outflows_Lag2', 'incident_count',
        'fatalities_per_capita', 'outflow_per_capita', 'Pct_Outflow_6Month'
    ]
    
    # Add feature columns after the main columns
    if features_df is not None:
        feature_cols = features_df.columns.tolist()
        column_order = column_order + feature_cols
    
    # Ensure all columns exist in final_df
    existing_cols = [col for col in column_order if col in final_df.columns]
    final_df = final_df[existing_cols]
    
    # Sort by Date and Origin
    final_df = final_df.sort_values(['Date', 'Origin']).reset_index(drop=True)
    
    # Create Features Reference sheet
    if features_df is not None:
        features_ref = features_df.reset_index()
        features_ref.columns = ['Province'] + list(features_df.columns)
    else:
        features_ref = pd.DataFrame({'Message': ['No features loaded']})
    
    # Create New Features Summary
    if descriptions:
        summary_data = {
            'Feature': list(descriptions.keys()),
            'Description': list(descriptions.values()),
            'Source': [ADDITIONAL_FEATURE_FILES.get(k, {}).get('column', 'Unknown') for k in descriptions.keys()]
        }
        # Fix source names
        source_map = {v['column']: k for k, v in ADDITIONAL_FEATURE_FILES.items()}
        for i, feature in enumerate(summary_data['Feature']):
            if feature in source_map:
                summary_data['Source'][i] = source_map[feature]
        summary_df = pd.DataFrame(summary_data)
    else:
        summary_df = pd.DataFrame({'Message': ['No additional features loaded']})
    
    # Save to Excel
    output_file = 'merged_dataset_complete.xlsx'
    try:
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            final_df.to_excel(writer, sheet_name='Merged_Data', index=False)
            features_ref.to_excel(writer, sheet_name='Features_Reference', index=False)
            summary_df.to_excel(writer, sheet_name='New_Features_Summary', index=False)
            
            # Auto-adjust column widths
            for sheet_name in writer.sheets:
                worksheet = writer.sheets[sheet_name]
                for column in worksheet.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column_letter].width = adjusted_width
    except PermissionError:
        output_file = 'merged_dataset_complete_v2.xlsx'
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            final_df.to_excel(writer, sheet_name='Merged_Data', index=False)
            features_ref.to_excel(writer, sheet_name='Features_Reference', index=False)
            summary_df.to_excel(writer, sheet_name='New_Features_Summary', index=False)
            
            for sheet_name in writer.sheets:
                worksheet = writer.sheets[sheet_name]
                for column in worksheet.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column_letter].width = adjusted_width
    
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"Output file: {output_file}")
    print(f"Total rows: {len(final_df):,}")
    print(f"Total columns: {len(final_df.columns)}")
    print(f"Date range: {final_df['Date'].min()} to {final_df['Date'].max()}")
    print(f"Provinces: {final_df['Origin'].nunique()}")
    print(f"Total displaced: {final_df['Total_Displaced'].sum():,.0f}")
    print(f"Total fatalities: {final_df['Fatalities'].sum():,.0f}")
    print(f"Total outflows: {final_df['Outflows'].sum():,.0f}")
    print(f"Total incidents: {final_df['incident_count'].sum():,.0f}")
    
    print("\n" + "="*80)
    print("SAMPLE DATA (First 5 rows)") 
    print("="*80)
    # Show only first few columns for readability
    sample_cols = ['Date', 'Origin', 'Total_Displaced', 'Fatalities', 'Outflows'] + \
                  [c for c in final_df.columns if c not in ['Date', 'Origin', 'Total_Displaced', 'Fatalities', 'Outflows']][:5]
    sample_cols = [c for c in sample_cols if c in final_df.columns]
    print(final_df[sample_cols].head(5).to_string(index=False))
    
    print("\n✅ Processing complete!")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    create_final_output()