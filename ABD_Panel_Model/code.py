import pandas as pd
import numpy as np
from pydynpd import regression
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
# 2. DATA PREPARATION FOR DYNAMIC PANEL
# =============================================================================

data = df.copy()

# Convert date
data['date'] = pd.to_datetime(data['YearMonth'] + '-01')
data['year'] = data['date'].dt.year
data['month'] = data['date'].dt.month

# Filter for 2018-2021
data = data[(data['year'] >= 2018) & (data['year'] <= 2021)]
print(f"✓ Filtered to 2018-2021: {data.shape[0]} rows")

# Create numeric identifiers for pydynpd
data['id'] = data['Province'].astype('category').cat.codes + 1
data['time'] = data['year'] * 12 + data['month']  # Numeric time

# Sort by id and time
data = data.sort_values(['id', 'time'])

print(f"✓ Unique provinces (groups): {data['id'].nunique()}")
print(f"✓ Time period: {data['time'].min()} to {data['time'].max()}")

# =============================================================================
# 3. ARELLANO-BOND DIFFERENCE GMM
# =============================================================================

print("\n" + "=" * 70)
print("ARELLANO-BOND DIFFERENCE GMM")
print("=" * 70)

# pydynpd command syntax:
# "outcome L(1:2).outcome exog_vars | gmm(endog_var, lag_range) iv(exog_var) | options"
#
# For your data:
# - n (Outflows) is the dependent variable
# - L(1:2).n means include lag 1 and lag 2 of outflows as regressors
# - Fatalities is treated as endogenous (gmm instruments)
# - Population is treated as exogenous (iv instruments)
# - nolevel = difference GMM (not system GMM)

command_str = (
    "Outflows L(1:2).Outflows Fatalities Population "
    "| gmm(Outflows, 2:4) gmm(Fatalities, 1:3) iv(Population) "
    "| nolevel"
)

print(f"✓ Model specification: {command_str}")
print(f"✓ Sample size: {data.shape[0]} observations")

try:
    # Estimate Difference GMM (Arellano-Bond)
    diff_gmm = regression.abond(command_str, data, ['id', 'time'])
    
    print("\n" + "-" * 70)
    print("RESULTS - DIFFERENCE GMM (Arellano-Bond 1991):")
    print("-" * 70)
    print(diff_gmm)
    
except Exception as e:
    print(f"✗ Error: {e}")

# =============================================================================
# 4. ARELLANO-BOND SYSTEM GMM (Blundell-Bond)
# =============================================================================

print("\n" + "=" * 70)
print("SYSTEM GMM (Blundell-Bond 1998)")
print("=" * 70)

# System GMM adds the level equation - remove "nolevel" option
command_str_sys = (
    "Outflows L(1:2).Outflows Fatalities Population "
    "| gmm(Outflows, 2:4) gmm(Fatalities, 1:3) iv(Population) "
    "| collapse"  # collapse instruments to avoid proliferation
)

print(f"✓ Model specification: {command_str_sys}")

try:
    # Estimate System GMM
    sys_gmm = regression.abond(command_str_sys, data, ['id', 'time'])
    
    print("\n" + "-" * 70)
    print("RESULTS - SYSTEM GMM (Blundell-Bond 1998):")
    print("-" * 70)
    print(sys_gmm)
    
except Exception as e:
    print(f"✗ Error: {e}")

# =============================================================================
# 5. INTERPRETATION
# =============================================================================

print("\n" + "=" * 70)
print("INTERPRETATION GUIDE")
print("=" * 70)

print("\n📊 What the Arellano-Bond estimator does:")
print("-" * 50)

print("""
1. **Dynamic Panel Model**:
   Outflows_t = α·Outflows_{t-1} + β·Fatalities_t + γ·Population_t + u_i + ε_t
   
   where u_i is province fixed effect

2. **The Problem**: 
   Outflows_{t-1} is correlated with u_i (Nickell bias)
   Fatalities may be endogenous (conflict may respond to displacement)

3. **The Solution**:
   - First-difference the equation to remove u_i
   - Use lagged levels of Outflows and Fatalities as instruments
   - The instruments are valid if no serial correlation in ε_t

4. **Key Diagnostic Tests**:
   - AR(1) test: Should be significant (first differences correlated)
   - AR(2) test: Should NOT be significant (no second-order correlation)
   - Hansen J test: Tests instrument validity (should NOT be significant)
""")

print("\n📊 Coefficient Interpretation:")
print("-" * 50)
print("""
   L1.Outflows: Effect of last month's outflows on this month's outflows
                (persistence/autoregressive coefficient)
   
   L2.Outflows: Effect of outflows from two months ago
   
   Fatalities:  Effect of current fatalities on current outflows
                (this is your main coefficient of interest!)
   
   Population:  Effect of population on outflows
""")

print("\n📊 What to Look For:")
print("-" * 50)
print("""
   ✓ Positive and significant L1.Outflows → Outflows are persistent
   ✓ Positive Fatalities coefficient → Conflict causes displacement
   ✓ AR(2) p-value > 0.10 → No second-order correlation (instruments valid)
   ✓ Hansen p-value > 0.10 → Instruments are valid
""")

print("\n" + "=" * 70)
print("✓ Analysis Complete!")
print("=" * 70)