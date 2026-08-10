\"\"\"Configuration settings for Afghanistan causal analysis project\"\"\"

from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
DATA_RAW = DATA_DIR / 'raw'
DATA_CLEAN = DATA_DIR / 'clean'
DATA_OUTPUT = DATA_DIR / 'output'
SCRIPTS_DIR = BASE_DIR / 'scripts'
NOTEBOOKS_DIR = BASE_DIR / 'notebooks'
REPORT_DIR = BASE_DIR / 'report'
CONFIG_DIR = BASE_DIR / 'config'
TESTS_DIR = BASE_DIR / 'tests'

for path in [DATA_RAW, DATA_CLEAN, DATA_OUTPUT, SCRIPTS_DIR, 
             NOTEBOOKS_DIR, REPORT_DIR, CONFIG_DIR, TESTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
DML_MODEL = 'GradientBoosting'
TREATMENT_VAR = 'worldbank_programs'
OUTCOME_VAR = 'outflow_rate'
PROVINCE_VAR = 'province'
DATE_VAR = 'date'
CONFOUNDERS = [
    'poverty_rate_std',
    'food_poverty_pct_std', 
    'fatalities_lag1_std',
    'incident_count_std',
    'tertiary_road_per_thou_std'
]
