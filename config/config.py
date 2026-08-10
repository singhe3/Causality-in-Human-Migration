# Update config.py with proper root paths
@"
\"\"\"Configuration settings for Afghanistan causal analysis project\"\"\"

from pathlib import Path

# Base paths - everything relative to project root
BASE_DIR = Path(__file__).parent  # Project root
DATA_DIR = BASE_DIR / 'data'
DATA_RAW = DATA_DIR / 'raw'
DATA_CLEAN = DATA_DIR / 'clean'
DATA_OUTPUT = DATA_DIR / 'output'
SCRIPTS_DIR = BASE_DIR / 'scripts'
NOTEBOOKS_DIR = BASE_DIR / 'notebooks'
REPORT_DIR = BASE_DIR / 'report'
TESTS_DIR = BASE_DIR / 'tests'

# Create directories if they don't exist
for path in [DATA_RAW, DATA_CLEAN, DATA_OUTPUT, SCRIPTS_DIR, 
             NOTEBOOKS_DIR, REPORT_DIR, TESTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Model settings
RANDOM_SEED = 42
DML_MODEL = 'GradientBoosting'

# Variable definitions
TREATMENT_VAR = 'worldbank_programs'
OUTCOME_VAR = 'outflow_rate'
PROVINCE_VAR = 'province'
DATE_VAR = 'date'

# Confounders for DML
CONFOUNDERS = [
    'poverty_rate_std',
    'food_poverty_pct_std', 
    'fatalities_lag1_std',
    'incident_count_std',
    'tertiary_road_per_thou_std'
]

# File paths for input data
DISPLACEMENT_2018 = DATA_RAW / 'afghanistan_conflict_displacements_2018.csv'
DISPLACEMENT_2019 = DATA_RAW / 'afghanistan_conflict_displacements_2019.xls'
DISPLACEMENT_2020 = DATA_RAW / 'afghanistan_conflict_displacements_2020.xlsx'
DISPLACEMENT_2021 = DATA_RAW / 'afghanistan_conflict_displacements_2021.xlsx'
ACLED_DATA = DATA_RAW / 'ACLED Data_2026-06-11 (2).xlsx'

# Feature files
FEATURE_FILES = {
    'tertiary_road': DATA_RAW / 'Geography tertiary Road.xlsx',
    'tertiary_road_per_thou': DATA_RAW / 'Geography tertiary Road perthou.xlsx',
    'primary_road': DATA_RAW / 'Geography Primary Road.xlsx',
    'primary_road_per_thou': DATA_RAW / 'Geography Primary Road perthou.xlsx',
    'secondary_road': DATA_RAW / 'Geography secondary Road.xlsx',
    'secondary_road_per_thou': DATA_RAW / 'Geography secondary Road perthou.xlsx',
    'population_density': DATA_RAW / 'Population Density.xlsx',
    'poverty_rate': DATA_RAW / 'Poverty Rate.xlsx',
    'unsecure_district': DATA_RAW / 'Unsecure District - Male.xlsx',
    'travel_time': DATA_RAW / 'Accessibility Driving Times.xlsx',
    'net_attendance': DATA_RAW / 'Net_Attendence_Ratio.xlsx',
    'nhlp_districts': DATA_RAW / 'NHLP data.xlsx',
    'atf_districts': DATA_RAW / 'Number of dist with ATF data.xlsx',
    'wb_programs': DATA_RAW / 'Overall World Bank Programs.xlsx',
    'total_area': DATA_RAW / 'Total_Area.xlsx',
    'unpaid_labor': DATA_RAW / 'Unpaid_Labor.xlsx',
    'ag_security': DATA_RAW / 'Agriculture Irrigated Security Issues.xlsx',
    'ag_water': DATA_RAW / 'Agriculture Irrigation Lack of Water.xlsx',
    'agriculture_area': DATA_RAW / 'Agriculture_Area.xlsx',
    'cultivated_area': DATA_RAW / 'Cultivated_Area.xlsx',
    'elevation_range': DATA_RAW / 'Elevation_Range.xlsx',
    'elevation_std': DATA_RAW / 'Elevation_std.xlsx',
    'inhabited_area': DATA_RAW / 'Inhabit_area.xlsx',
    'irrigated_cultivated': DATA_RAW / 'Irrigate_Share.xlsx',
    'literate_labor': DATA_RAW / 'Literate_Labor_Force.xlsx',
    'negative_shocks': DATA_RAW / 'Negative_Shocks.xlsx',
}

# Output files
FINAL_OUTPUT = DATA_OUTPUT / 'merged_dataset_complete.xlsx'
CLEAN_DATA = DATA_CLEAN / 'clean_data.csv'
"@ | Out-File -FilePath config.py -Encoding utf8