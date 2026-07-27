import pandas as pd
import polars as pl
from py_did_multiplegt_dyn import DidMultiplegtDyn  # FIXED: correct name
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. LOAD YOUR EXCEL FILE
# =============================================================================

file_path = 'EditedVersion_with_Lags_1_2.xlsx'

print(f"📂 Loading file: {file_path}")
df = pd.read_excel(file_path, sheet_name=0)

print(f"✓ Data loaded successfully")
print(f"  Shape: {df.shape} rows × {df.shape[1]} columns")
print(f"  Columns: {df.columns.tolist()}")
print(f"  Date range: {df['YearMonth'].min()} to {df['YearMonth'].max()}")

# =============================================================================
# 2. DATA PREPARATION
# =============================================================================

data = df.copy()

# Convert date
data['date'] = pd.to_datetime(data['YearMonth'] + '-01')
data['year'] = data['date'].dt.year
data['month'] = data['date'].dt.month

# Filter for 2018-2021
data = data[(data['year'] >= 2018) & (data['year'] <= 2021)]
print(f"✓ Filtered to 2018-2021: {data.shape[0]} rows")

# Sort by province and date
data = data.sort_values(['Province', 'date'])

# Create unique identifiers
data['province_id'] = data['Province'].astype('category').cat.codes + 1
data['time_id'] = data['date'].dt.year * 12 + data['date'].dt.month

print(f"✓ Unique provinces: {data['Province'].nunique()}")
print(f"✓ Time period: {data['time_id'].min()} to {data['time_id'].max()}")

# =============================================================================
# 3. CONVERT TO POLARS
# =============================================================================

data_pl = pl.from_pandas(data)
print("✓ Data converted to Polars format")

# =============================================================================
# 4. RUN DID_MULTIPLEGT_DYN
# =============================================================================

print("\n" + "=" * 70)
print("DID_MULTIPLEGT_DYN: DYNAMIC EFFECT OF FATALITIES ON OUTFLOWS")
print("=" * 70)

try:
    # Estimate dynamic effects
    # This estimates the effect of Fatalities on Outflows over multiple periods
    model = DidMultiplegtDyn(
        df=data_pl,
        outcome="Outflows",           # Outcome variable
        group="province_id",          # Group identifier (province)
        time="time_id",               # Time identifier (numeric)
        treatment="Fatalities",       # Treatment variable (continuous)
        effects=6,                    # Estimate effects for 6 periods after treatment change
        placebo=3,                    # Estimate 3 pre-treatment placebos for testing
        cluster="province_id",        # Cluster standard errors at province level
        normalized=True,              # Normalize effects by treatment dose
        same_switchers=True,          # Use same switchers across all horizons
        effects_equal=True,           # Test if all effects are equal
        ci_level=95                   # 95% confidence intervals
    )

    print("✓ Model fitted successfully")

    # =============================================================================
    # 5. RESULTS
    # =============================================================================

    print("\n" + "-" * 70)
    print("RESULTS:")
    print("-" * 70)

    summary = model.summary()
    print("\n📊 Event-Study Effects:")
    print(summary)

    # =============================================================================
    # 6. PLOT EVENT-STUDY
    # =============================================================================

    print("\n" + "=" * 70)
    print("EVENT-STUDY PLOT")
    print("=" * 70)

    # Generate the event-study plot
    model.plot()

    plt.title("Effect of Conflict Fatalities on Displacement Outflows")
    plt.xlabel("Horizon (months since treatment change)")
    plt.ylabel("Average Treatment Effect")
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.axvline(x=0, color='black', linestyle=':', alpha=0.5)
    plt.show()

    print("✓ Plot generated successfully")

except ImportError as e:
    print(f"\n✗ Import Error: {e}")
    print("\nPlease install the package using:")
    print("  pip install py-did-multiplegt-dyn")

except Exception as e:
    print(f"\n✗ Error: {e}")
    print("\nThis might be because:")
    print("  1. The package is not installed correctly")
    print("  2. The data format is not compatible")
    print("  3. The model parameters need adjustment")