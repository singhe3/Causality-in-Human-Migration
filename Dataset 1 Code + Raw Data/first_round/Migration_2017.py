"""
Conflict Displacement Data Processing - 2017
Output: Date (YYYY-MM) | Origin_Province | Total_Displaced_Individuals
Sorted by: Date (ascending), Origin_Province (ascending)
"""

import pandas as pd
import re

# ============================================================================
# UNIFIED PROVINCE NAME MAPPING
# ============================================================================

PROVINCE_MAPPING = {
    'Hirat': 'Herat',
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
    'Kabul': 'Kabul',
    'Baghlan': 'Baghlan',
    'Herat': 'Herat',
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
        
        # Format: "DD/MM/YYYY" (e.g., "01/01/2017")
        match = re.match(r'(\d{2})/(\d{2})/(\d{4})', date_val)
        if match:
            day, month, year = match.groups()
            return f"{year}-{month}"
        
        # Format: "DD-MM-YYYY" (e.g., "01-01-2017")
        match = re.match(r'(\d{2})-(\d{2})-(\d{4})', date_val)
        if match:
            day, month, year = match.groups()
            return f"{year}-{month}"
        
        # Format: "DD.MM.YYYY" (e.g., "01.01.2017")
        match = re.match(r'(\d{2})\.(\d{2})\.(\d{4})', date_val)
        if match:
            day, month, year = match.groups()
            return f"{year}-{month}"
        
        # Format: "YYYY-MM-DD HH:MM:SS" (e.g., "2017-01-01 00:00:00")
        match = re.match(r'(\d{4})-(\d{2})-\d{2}', date_val)
        if match:
            return f"{match.group(1)}-{match.group(2)}"
        
        # Format: "DD/MM/YY" (e.g., "01/01/17")
        match = re.match(r'(\d{2})/(\d{2})/(\d{2})', date_val)
        if match:
            day, month, year = match.groups()
            year = '20' + year if int(year) <= 25 else '19' + year
            return f"{year}-{month}"
        
        # Format: "DD-MM-YY" (e.g., "01-01-17")
        match = re.match(r'(\d{2})-(\d{2})-(\d{2})', date_val)
        if match:
            day, month, year = match.groups()
            year = '20' + year if int(year) <= 25 else '19' + year
            return f"{year}-{month}"
    
    # Fallback: let pandas try
    try:
        dt = pd.to_datetime(date_val)
        return dt.strftime('%Y-%m')
    except:
        return None

# ============================================================================
# MAIN PROCESSING
# ============================================================================

def process_2017(input_file, output_file):
    
    # Load data (CSV format)
    df = pd.read_csv(input_file)
    
    # Remove header rows (rows starting with '#')
    df = df[~df['DISP_IND'].astype(str).str.startswith('#', na=False)]
    
    # Convert DISP_IND to numeric and remove invalid/zero
    df['DISP_IND'] = pd.to_numeric(df['DISP_IND'], errors='coerce')
    df = df[(df['DISP_IND'].notna()) & (df['DISP_IND'] > 0)]
    
    # Standardize province names
    df['ORIG_PROV_NAME'] = df['ORIG_PROV_NAME'].apply(standardize_province_name)
    df['DISP_PROV_NAME'] = df['DISP_PROV_NAME'].apply(standardize_province_name)
    
    # Filter out intra-provincial displacement
    df = df[df['ORIG_PROV_NAME'] != df['DISP_PROV_NAME']]
    
    # Convert dates to YYYY-MM (supports multiple formats)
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
    process_2017(
        input_file="afghanistan_conflict_displacements_2017.csv",
        output_file="monthly_displacement_2017.xlsx"
    )