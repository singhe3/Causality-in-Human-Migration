#imports
import pandas as pd
import numpy as np
import re
from difflib import get_close_matches

# ============================================================
# 1. LOAD THE PROCESSED DATASET from round_4
# ============================================================
df_processed = pd.read_excel('EditedVersion_with_Lags_1_2_FIXED.xlsx', sheet_name='Sheet1')


processed_provinces = df_processed['Province'].unique().tolist()

# ============================================================
# 2. LOAD THE RAW INCIDENT DATA
# ============================================================
df_raw = pd.read_excel('ACLED Data_2026-06-11 (2).xlsx')

# CORRECT COLUMN NAMES BASED ON YOUR RAW DATA:
date_col = 'event_date'      # Date column
province_col = 'admin1'      # admin1 = Province (administrative level 1)

raw_provinces = df_raw[province_col].dropna().unique().tolist()




# ============================================================
# 3. COMPREHENSIVE PROVINCE NAME MAPPING (HANDLES ALL VARIATIONS)
# ============================================================

# Afghanistan province name variations dictionary
# Format: 'raw_name_variation': 'processed_standard_name'
PROVINCE_NAME_MAP = {
    # Badakhshan
    'Badakhshan': 'Badakhshan',
    'Badakhshan Province': 'Badakhshan',
    'Badakhshan Prov.': 'Badakhshan',
    'Badakhshan (Afghanistan)': 'Badakhshan',
    
    # Badghis
    'Badghis': 'Badghis',
    'Badghis Province': 'Badghis',
    'Badghis Prov.': 'Badghis',
    
    # Baghlan
    'Baghlan': 'Baghlan',
    'Baghlan Province': 'Baghlan',
    'Baghlan Prov.': 'Baghlan',
    
    # Balkh
    'Balkh': 'Balkh',
    'Balkh Province': 'Balkh',
    'Balkh Prov.': 'Balkh',
    
    # Bamyan
    'Bamyan': 'Bamyan',
    'Bamiyan': 'Bamyan',  # Common spelling variation
    'Bamian': 'Bamyan',   # Another variation
    'Bamyan Province': 'Bamyan',
    'Bamyan Prov.': 'Bamyan',
    
    # Daykundi
    'Daykundi': 'Daykundi',
    'Daikundi': 'Daykundi',  # Common spelling variation
    'Day Kundi': 'Daykundi',
    'Daykundi Province': 'Daykundi',
    'Daykundi Prov.': 'Daykundi',
    
    # Farah
    'Farah': 'Farah',
    'Farah Province': 'Farah',
    'Farah Prov.': 'Farah',
    
    # Faryab
    'Faryab': 'Faryab',
    'Faryab Province': 'Faryab',
    'Faryab Prov.': 'Faryab',
    
    # Ghazni
    'Ghazni': 'Ghazni',
    'Ghazni Province': 'Ghazni',
    'Ghazni Prov.': 'Ghazni',
    
    # Ghor
    'Ghor': 'Ghor',
    'Ghor Province': 'Ghor',
    'Ghor Prov.': 'Ghor',
    'Ghur': 'Ghor',  # Common spelling variation
    
    # Helmand / Hilmand
    'Helmand': 'Hilmand',
    'Hilmand': 'Hilmand',
    'Helmand Province': 'Hilmand',
    'Helmand Prov.': 'Hilmand',
    'Hilmand Province': 'Hilmand',
    
    # Herat
    'Herat': 'Herat',
    'Herat Province': 'Herat',
    'Herat Prov.': 'Herat',
    'Hirat': 'Herat',  # Common spelling variation
    
    # Jawzjan
    'Jawzjan': 'Jawzjan',
    'Jowzjan': 'Jawzjan',  # Common spelling variation
    'Jawzjan Province': 'Jawzjan',
    'Jawzjan Prov.': 'Jawzjan',
    
    # Kabul
    'Kabul': 'Kabul',
    'Kabul Province': 'Kabul',
    'Kabul Prov.': 'Kabul',
    'Kābul': 'Kabul',
    
    # Kandahar
    'Kandahar': 'Kandahar',
    'Qandahar': 'Kandahar',  # Common spelling variation
    'Kandahar Province': 'Kandahar',
    'Kandahar Prov.': 'Kandahar',
    
    # Kapisa
    'Kapisa': 'Kapisa',
    'Kapisa Province': 'Kapisa',
    'Kapisa Prov.': 'Kapisa',
    
    # Khost
    'Khost': 'Khost',
    'Khost Province': 'Khost',
    'Khost Prov.': 'Khost',
    'Khōst': 'Khost',
    
    # Kunar
    'Kunar': 'Kunar',
    'Kunar Province': 'Kunar',
    'Kunar Prov.': 'Kunar',
    
    # Kunduz
    'Kunduz': 'Kunduz',
    'Kunduz Province': 'Kunduz',
    'Kunduz Prov.': 'Kunduz',
    'Qondoz': 'Kunduz',  # Common spelling variation
    'Kondoz': 'Kunduz',
    
    # Laghman
    'Laghman': 'Laghman',
    'Laghman Province': 'Laghman',
    'Laghman Prov.': 'Laghman',
    
    # Logar
    'Logar': 'Logar',
    'Logar Province': 'Logar',
    'Logar Prov.': 'Logar',
    'Lowgar': 'Logar',  # Common spelling variation
    
    # Nangarhar
    'Nangarhar': 'Nangarhar',
    'Nangarhar Province': 'Nangarhar',
    'Nangarhar Prov.': 'Nangarhar',
    'Nangarhār': 'Nangarhar',
    
    # Nimroz
    'Nimroz': 'Nimroz',
    'Nimrooz': 'Nimroz',  # Common spelling variation
    'Nimruz': 'Nimroz',
    'Nimroz Province': 'Nimroz',
    'Nimroz Prov.': 'Nimroz',
    
    # Nuristan
    'Nuristan': 'Nuristan',
    'Nuristan Province': 'Nuristan',
    'Nuristan Prov.': 'Nuristan',
    'Nurestan': 'Nuristan',  # Common spelling variation
    
    # Paktika
    'Paktika': 'Paktika',
    'Paktika Province': 'Paktika',
    'Paktika Prov.': 'Paktika',
    
    # Paktya
    'Paktya': 'Paktya',
    'Paktia': 'Paktya',  # Common spelling variation
    'Paktiya': 'Paktya',
    'Paktya Province': 'Paktya',
    'Paktya Prov.': 'Paktya',
    
    # Panjsher
    'Panjsher': 'Panjsher',
    'Panjshir': 'Panjsher',  # Common spelling variation
    'Panjsher Province': 'Panjsher',
    'Panjsher Prov.': 'Panjsher',
    
    # Parwan
    'Parwan': 'Parwan',
    'Parwan Province': 'Parwan',
    'Parwan Prov.': 'Parwan',
    
    # Samangan
    'Samangan': 'Samangan',
    'Samangan Province': 'Samangan',
    'Samangan Prov.': 'Samangan',
    
    # Sar-e-Pul
    'Sar-e-Pul': 'Sar-e-Pul',
    'Sar-e-Pol': 'Sar-e-Pul',  # Common spelling variation
    'Sarepol': 'Sar-e-Pul',
    'Sar-e-Pul Province': 'Sar-e-Pul',
    'Sar-e-Pul Prov.': 'Sar-e-Pul',
    
    # Takhar
    'Takhar': 'Takhar',
    'Takhar Province': 'Takhar',
    'Takhar Prov.': 'Takhar',
    
    # Uruzgan
    'Uruzgan': 'Uruzgan',
    'Oruzgan': 'Uruzgan',  # Common spelling variation
    'Urūzgān': 'Uruzgan',
    'Uruzgan Province': 'Uruzgan',
    'Uruzgan Prov.': 'Uruzgan',
    
    # Wardak
    'Wardak': 'Wardak',
    'Wardak Province': 'Wardak',
    'Wardak Prov.': 'Wardak',
    'Vardak': 'Wardak',  # Common spelling variation
    'Maidan Wardak': 'Wardak',
    
    # Zabul
    'Zabul': 'Zabul',
    'Zabul Province': 'Zabul',
    'Zabul Prov.': 'Zabul',
}

def clean_province_name(name):
    """
    Cleans province names by removing common suffixes and variations
    """
    if pd.isna(name):
        return ""   #returning blank
    name = str(name).strip()
    
    # Remove common suffixes
    suffixes = [
        r'\s*Province\s*$', r'\s*province\s*$', 
        r'\s*Prov\.\s*$', r'\s*prov\.\s*$',
        r'\s*State\s*$', r'\s*state\s*$',
        r'\s*Region\s*$', r'\s*region\s*$',
        r'\s*District\s*$', r'\s*district\s*$',
        r'\s*\(.*?\)\s*$',  # Remove parentheses and contents
        r'\s*Afghanistan\s*$',
    ]
    
    for suffix in suffixes:
        name = re.sub(suffix, '', name, flags=re.IGNORECASE)
    
    # Remove extra spaces
    name = re.sub(r'\s+', ' ', name).strip()
    
    return name

def create_smart_mapping(raw_provinces, processed_provinces):
    """
    Creates a mapping from raw province names to processed province names
    using multiple matching strategies:
    1. Direct lookup in PROVINCE_NAME_MAP
    2. Exact match (case-insensitive)
    3. Cleaned name match
    4. Fuzzy matching (difflib)
    5. Substring matching
    """
    mapping = {}
    unmatched = []
    
    # Strategy 1: Direct lookup in the comprehensive map
    for raw in raw_provinces:
        cleaned = clean_province_name(raw)
        if cleaned in PROVINCE_NAME_MAP:
            mapping[raw] = PROVINCE_NAME_MAP[cleaned]# raw_name gets mapped to cleaned one
            continue
        
        # Try case-insensitive match in the map
        for key, value in PROVINCE_NAME_MAP.items():
            if raw.lower() == key.lower() or cleaned.lower() == key.lower():
                mapping[raw] = value
                break
    
    # Strategy 2: Try exact match (case-insensitive) for remaining
    remaining_raw = [r for r in raw_provinces if r not in mapping]
    for raw in remaining_raw:
        for proc in processed_provinces:
            if raw.lower() == proc.lower():
                mapping[raw] = proc
                break
    
    # Strategy 3: Try cleaned name match
    cleaned_raw = {raw: clean_province_name(raw) for raw in raw_provinces if raw not in mapping}
    cleaned_processed = {proc: clean_province_name(proc) for proc in processed_provinces}
    
    # Create reverse lookup: cleaned_name -> original_processed_name
    reverse_lookup = {}
    for proc, cleaned in cleaned_processed.items():
        if cleaned not in reverse_lookup:
            reverse_lookup[cleaned] = proc
        else:
            if isinstance(reverse_lookup[cleaned], list):
                reverse_lookup[cleaned].append(proc)
            else:
                reverse_lookup[cleaned] = [reverse_lookup[cleaned], proc]
    
    for raw in remaining_raw:
        if raw in mapping:
            continue
        cleaned = cleaned_raw.get(raw, '')
        if cleaned in reverse_lookup:
            proc = reverse_lookup[cleaned]
            if isinstance(proc, list):
                mapping[raw] = proc[0]  # Take first match
            else:
                mapping[raw] = proc
    
    # Strategy 4: Fuzzy matching for remaining
    remaining_raw = [r for r in raw_provinces if r not in mapping]
    
    for raw in remaining_raw:
        cleaned = cleaned_raw.get(raw, raw)
        # Try to find close matches
        matches = get_close_matches(cleaned, list(cleaned_processed.values()), n=3, cutoff=0.8)
        if matches:
            # Find the actual processed province name
            for proc, cleaned_proc in cleaned_processed.items():
                if cleaned_proc == matches[0]:
                    mapping[raw] = proc
                    break
        else:
            unmatched.append(raw)
    
    # Strategy 5: Substring matching (last resort)
    for raw in unmatched:
        cleaned = cleaned_raw.get(raw, raw).lower()
        for proc in processed_provinces:
            proc_cleaned = cleaned_processed.get(proc, proc).lower()
            if cleaned in proc_cleaned or proc_cleaned in cleaned:
                mapping[raw] = proc
                break
        else:
            # Still unmatched, keep original with warning
            mapping[raw] = raw
            print(f" WARNING: Could not map '{raw}' to any processed province. Keeping as is.")
    
    return mapping

# Create the mapping
province_mapping = create_smart_mapping(raw_provinces, processed_provinces)


# ============================================================
# 4. APPLY THE MAPPING AND COUNT INCIDENTS
# ============================================================

# Map province names
df_raw['Province'] = df_raw[province_col].map(province_mapping)

# Drop rows where province mapping failed
df_raw = df_raw.dropna(subset=['Province'])

# Convert dates to YearMonth format with multiple format support
def parse_date(date_val):
    if pd.isna(date_val):
        return pd.NaT
    date_str = str(date_val).strip()
    
    # Try common formats
    formats = [
        '%Y-%m-%d', '%d-%m-%Y', '%m/%d/%Y', '%d/%m/%Y',
        '%Y-%m', '%b %d, %Y', '%d-%m-%y', '%m-%d-%y',
        '%Y%m%d', '%d.%m.%Y', '%m.%d.%Y'
    ]
    
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt)
        except:
            continue
    
    # Try pandas auto-parsing
    try:
        return pd.to_datetime(date_str)
    except:
        return pd.NaT

df_raw['Date_parsed'] = df_raw[date_col].apply(parse_date)
df_raw['YearMonth'] = df_raw['Date_parsed'].dt.strftime('%Y-%m')

# Drop rows with invalid dates
df_raw = df_raw.dropna(subset=['YearMonth'])


# Count incidents: every row = one incident
incident_counts = df_raw.groupby(['YearMonth', 'Province']).size().reset_index(name='incident_count')


# ============================================================
# 5. MERGE WITH PROCESSED DATA
# ============================================================
df_merged = df_processed.merge(incident_counts, on=['YearMonth', 'Province'], how='left')

# Fill NaN with 0 (province-month pairs in processed but no incidents in raw)
df_merged['incident_count'] = df_merged['incident_count'].fillna(0).astype(int)

# ============================================================
# 6. CHECK FOR UNMATCHED PROVINCES
# ============================================================

# Check if any processed province-month pairs have incident_count = 0
problematic = df_merged[df_merged['incident_count'] == 0]
if len(problematic) > 0:
    print(f" WARNING: {len(problematic):,} rows have incident_count = 0")
    print("   These province-month pairs exist in processed but NOT in raw data")
    print("\n   First 10 problematic rows:")
    print(problematic[['YearMonth', 'Province', 'incident_count']].head(10))
    
    # Show which provinces have issues
    problematic_provinces = problematic['Province'].value_counts()
    print("\n   Provinces with most missing incident counts:")
    print(problematic_provinces.head(10))
else:
    print("✅ All processed province-month pairs have matching incidents in raw data!")

# ============================================================
# 7. ADD PER-CAPITA COLUMNS
# ============================================================
df_merged['fatalities_per_capita'] = df_merged['Fatalities'] / df_merged['Population']
df_merged['fatalities_per_capita'] = df_merged['fatalities_per_capita'].replace([np.inf, -np.inf], np.nan)

df_merged['outflow_per_capita'] = df_merged['Outflows'] / df_merged['Population']
df_merged['outflow_per_capita'] = df_merged['outflow_per_capita'].replace([np.inf, -np.inf], np.nan)

# ============================================================
# 8. SAVE TO NEW FILE
# ============================================================
output_filename = 'EditedVersion_with_Lags_1_2_AND_NEW_COLUMNS.xlsx'
df_merged.to_excel(output_filename, index=False, sheet_name='Sheet1')

print(f"\n New file created: {output_filename}")



# ============================================================
# 11. SHOW ANY REMAINING UNMAPPED PROVINCES
# ============================================================
unmapped_raw = [r for r in raw_provinces if province_mapping.get(r) == r]
if unmapped_raw:
    print("\n⚠️ The following raw provinces could not be mapped to processed provinces:")
    for prov in unmapped_raw:
        print(f"   - {prov}")
    print("\n   You may need to add manual mappings for these.")
else:
    print("\n✅ All raw provinces were successfully mapped to processed provinces!")