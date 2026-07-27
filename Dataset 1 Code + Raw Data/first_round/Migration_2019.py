"""
Conflict Displacement Data Processing - 2019
Output: Date (YYYY-MM) | Origin_Province | Total_Displaced_Individuals
Sorted by: Date (ascending), Origin_Province (ascending)
"""
'''
1. Using a creating province mapping.
2. In the main function:
    Removing header rows.
    Name handling according to the mapping.
    Convert dates to yyyy-mm format.
    Aggregate by date and origin.
'''

import pandas as pd
import re

# ============================================================================
# UNIFIED PROVINCE NAME MAPPING
# ============================================================================

PROVINCE_MAPPING = {
    'Hirat': 'Herat',
    'Hirat ': 'Herat',
    'Kandahar / Dand': 'Kandahar',
    'Kandahar/ Dand': 'Kandahar',
    'Helmand': 'Helmand',
    'Hilmand': 'Helmand',
    'Sar-e-Pul': 'Sar-e-Pul',
    'Sarepul': 'Sar-e-Pul',
    'Sar-e Pol': 'Sar-e-Pul',
    'Jawzjan': 'Jawzjan',
    'Jowzjan': 'Jawzjan',
    'Daykundi': 'Daykundi',
    'Urozgan': 'Uruzgan',
    'Uruzgan': 'Uruzgan',
    'Nimroz': 'Nimroz',
    'Nimruz': 'Nimroz',
    'Panjsher': 'Panjsher',
    'Panjshir': 'Panjsher',
    'Paktya': 'Paktya',
    'Paktia': 'Paktya',
    'Paktika': 'Paktika',
    'Nuristan': 'Nuristan',
    'Noristan': 'Nuristan',
    'Kunar': 'Kunar',
    'Kunarha': 'Kunar',
    'Badghis': 'Badghis',
    'Badghes': 'Badghis',
    'Bamyan': 'Bamyan',
    'Ghazni': 'Ghazni',
    'Ghor': 'Ghor',
    'Kandahar': 'Kandahar',
    'Kapisa': 'Kapisa',
    'Khost': 'Khost',
    'Kunduz': 'Kunduz',
    'Laghman': 'Laghman',
    'Logar': 'Logar',
    'Nangarhar': 'Nangarhar',
    'Parwan': 'Parwan',
    'Samangan': 'Samangan',
    'Takhar': 'Takhar',
    'Wardak': 'Wardak',
    'Zabul': 'Zabul',
    'Badakhshan': 'Badakhshan',
    'Balkh': 'Balkh',
    'Faryab': 'Faryab',
    'Farah': 'Farah',
    'Farah ': 'Farah',
    'Kabul': 'Kabul',
    'Baghlan': 'Baghlan',
    'Herat': 'Herat',
    'CHaghcharan': 'Chaghcharan',
}

# ============================================================================
# FUNCTIONS
# ============================================================================

def standardize_province_name(name):
    if pd.isna(name):
        return name
    name = str(name).strip()
    return PROVINCE_MAPPING.get(name, name)

def standardize_date(date_val):
    """Convert various date formats to YYYY-MM."""
    if pd.isna(date_val):
        return None
    
    # If already datetime
    if isinstance(date_val, pd.Timestamp):
        return date_val.strftime('%Y-%m')
    
    # If string
    if isinstance(date_val, str):
        date_val = date_val.strip()
        
        # Format: "DD-MM-YY" (e.g., "15-01-19" -> 2019-01)
        match = re.match(r'(\d{2})-(\d{2})-(\d{2})', date_val)
        if match:
            day, month, year = match.groups()
            # All dates in 2019 data are 2019
            return f"2019-{month}"
        
        # Format: "DD-MM-YYYY" (e.g., "15-01-2019")
        match = re.match(r'(\d{2})-(\d{2})-(\d{4})', date_val)
        if match:
            day, month, year = match.groups()
            return f"{year}-{month}"
        
        # Format: "DD/MM/YYYY" (e.g., "15/01/2019")
        match = re.match(r'(\d{2})/(\d{2})/(\d{4})', date_val)
        if match:
            day, month, year = match.groups()
            return f"{year}-{month}"
        
        # Format: "DD/MM/YY" (e.g., "15/01/19")
        match = re.match(r'(\d{2})/(\d{2})/(\d{2})', date_val)
        if match:
            day, month, year = match.groups()
            return f"2019-{month}"
        
        # Format: "YYYY-MM-DD" (e.g., "2019-01-15")
        match = re.match(r'(\d{4})-(\d{2})-\d{2}', date_val)
        if match:
            return f"{match.group(1)}-{match.group(2)}"
    
    # Fallback: let pandas try
    try:
        dt = pd.to_datetime(date_val)
        return dt.strftime('%Y-%m')
    except:
        return None

# ============================================================================
# MAIN PROCESSING
# ============================================================================

def process_2019(input_file, output_file):
    
    # Load data (Excel file, but read as CSV with skiprows)
    df = pd.read_csv(input_file, skiprows=1)
    
    # Rename columns to standard names
    df.columns = ['DISP_DATE', 'ORIG_PROV_CODE', 'ORIG_PROV_NAME', 'ORIG_DIST_CODE', 
                  'ORIG_DIST_NAME', 'DISP_PROV_CODE', 'DISP_PROV_NAME', 'DISP_DIST_CODE', 
                  'DISP_DIST_NAME', 'DISP_IND', 'DISP_FAM', 'DISP_ADULT_MALE', 
                  'DISP_ADULT_FEMALE', 'DISP_CHILDREN_U18']
    
    # Remove header rows (rows starting with '#')
    df = df[~df['DISP_IND'].astype(str).str.startswith('#', na=False)]
    
    # Convert DISP_IND to numeric and remove invalid/zero
    df['DISP_IND'] = pd.to_numeric(df['DISP_IND'], errors='coerce')
    df = df[(df['DISP_IND'].notna()) & (df['DISP_IND'] > 0)]
    
    # Remove rows with missing province names
    df = df[df['ORIG_PROV_NAME'].notna() & (df['ORIG_PROV_NAME'] != '')]
    df = df[df['DISP_PROV_NAME'].notna() & (df['DISP_PROV_NAME'] != '')]
    
    # Standardize province names
    df['ORIG_PROV_NAME'] = df['ORIG_PROV_NAME'].apply(standardize_province_name)
    df['DISP_PROV_NAME'] = df['DISP_PROV_NAME'].apply(standardize_province_name)
    
    # Filter out intra-provincial displacement
    df = df[df['ORIG_PROV_NAME'] != df['DISP_PROV_NAME']]
    
    # Convert dates to YYYY-MM
    df['DATE'] = df['DISP_DATE'].apply(standardize_date)
    df = df[df['DATE'].notna()]
    
    # Aggregate by DATE and ORIG_PROV_NAME
    result = df.groupby(['DATE', 'ORIG_PROV_NAME'], as_index=False)['DISP_IND'].sum()
    result.columns = ['Date', 'Origin_Province', 'Total_Displaced_Individuals']
    
    # Sort and export
    result = result.sort_values(['Date', 'Origin_Province'], ascending=[True, True]).reset_index(drop=True)
    result.to_excel(output_file, index=False)

# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    process_2019(
        input_file="afghanistan_conflict_displacements_2019.xls",
        output_file="monthly_displacement_2019.xlsx"
    )