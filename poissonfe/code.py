import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Poisson
from statsmodels.genmod.families.links import log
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

# Ensure all numeric columns are float
numeric_cols = ['Population', 'Fatalities', 'Outflows', 
                'Fatalities_Lag1', 'Outflows_Lag1', 
                'Fatalities_Lag2', 'Outflows_Lag2']
for col in numeric_cols:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')

# Drop rows with missing values
data = data.dropna()
print(f"✓ After dropping missing: {data.shape[0]} rows")

# =============================================================================
# 3. CREATE FIXED EFFECTS
# =============================================================================

# Province FE
province_dummies = pd.get_dummies(data['Province'], prefix='prov', drop_first=True)
province_dummies = province_dummies.astype(float)  # Ensure float type

# Month FE
month_dummies = pd.get_dummies(data['month'], prefix='month', drop_first=True)
month_dummies = month_dummies.astype(float)  # Ensure float type

# Year FE
year_dummies = pd.get_dummies(data['year'], prefix='year', drop_first=True)
year_dummies = year_dummies.astype(float)  # Ensure float type

print(f"✓ Created fixed effects dummies")
print(f"  Province dummies: {province_dummies.shape[1]}")
print(f"  Month dummies: {month_dummies.shape[1]}")
print(f"  Year dummies: {year_dummies.shape[1]}")

# =============================================================================
# 4. BUILD THE DESIGN MATRIX
# =============================================================================

# Start with intercept (statsmodels adds this by default, but we'll add manually)
X_cols = []

# Main variables of interest
main_vars = ['Fatalities', 'Population']
main_df = data[main_vars].astype(float)
X_cols.extend(main_vars)

# Add lag columns if they exist
lag_vars = []
for lag in ['Fatalities_Lag1', 'Outflows_Lag1', 'Fatalities_Lag2', 'Outflows_Lag2']:
    if lag in data.columns:
        lag_vars.append(lag)
        X_cols.append(lag)

# Combine all variables into one DataFrame
X_parts = [main_df]
if lag_vars:
    X_parts.append(data[lag_vars].astype(float))
X_parts.append(province_dummies)
X_parts.append(month_dummies)
X_parts.append(year_dummies)

# Concatenate all parts
X = pd.concat(X_parts, axis=1)

# Convert everything to float and ensure no missing values
X = X.astype(float)

# Outcome variable
Y = data['Outflows'].values.astype(float)

print(f"✓ Design matrix shape: {X.shape}")
print(f"✓ Total variables: {X.shape[1]}")
print(f"✓ Outcome has {np.sum(Y == 0)} zeros out of {len(Y)} observations")

# =============================================================================
# 5. FIT POISSON REGRESSION
# =============================================================================

print("\n" + "=" * 70)
print("POISSON REGRESSION WITH FIXED EFFECTS (PPMLHDFE)")
print("=" * 70)

try:
    # Convert to numpy arrays
    X_array = X.values
    Y_array = Y
    
    # Check for any remaining issues
    if np.any(np.isnan(X_array)) or np.any(np.isnan(Y_array)):
        print("⚠️ Found NaN values. Dropping...")
        valid_idx = ~(np.isnan(X_array).any(axis=1) | np.isnan(Y_array))
        X_array = X_array[valid_idx]
        Y_array = Y_array[valid_idx]
    
    print(f"✓ Final sample size: {len(Y_array)}")
    
    # Add intercept
    X_with_intercept = sm.add_constant(X_array)
    
    # Fit Poisson GLM
    poisson_model = sm.GLM(Y_array, X_with_intercept, 
                           family=sm.families.Poisson(link=sm.families.links.log()))
    poisson_results = poisson_model.fit(cov_type='cluster', 
                                        cov_kwds={'groups': data['Province'].values[:len(Y_array)]})

    print("✓ Model fitted successfully")
    
    # =============================================================================
    # 6. RESULTS
    # =============================================================================
    
    print("\n" + "-" * 70)
    print("RESULTS:")
    print("-" * 70)
    
    # Get Fatalities coefficient (second variable after intercept)
    fatalities_idx = 1  # After intercept
    fatalities_coef = poisson_results.params[fatalities_idx]
    fatalities_se = poisson_results.bse[fatalities_idx]
    fatalities_pval = poisson_results.pvalues[fatalities_idx]
    
    # Calculate IRR
    irr = np.exp(fatalities_coef)
    irr_lower = np.exp(fatalities_coef - 1.96 * fatalities_se)
    irr_upper = np.exp(fatalities_coef + 1.96 * fatalities_se)
    
    # =============================================================================
    # 7. INTERPRETATION
    # =============================================================================
    
    print("\n" + "-" * 70)
    print("INTERPRETATION:")
    print("-" * 70)
    
    print(f"\n📊 Effect of Fatalities on Outflows:")
    print(f"   Coefficient (log scale): {fatalities_coef:.6f}")
    print(f"   Standard Error: {fatalities_se:.6f}")
    print(f"   P-value: {fatalities_pval:.6f}")
    
    if fatalities_pval < 0.05:
        print(f"   ✓ STATISTICALLY SIGNIFICANT at 5% level")
    else:
        print(f"   ✗ NOT statistically significant at 5% level")
    
    print(f"\n📊 Incidence Rate Ratio (IRR):")
    print(f"   Each additional fatality multiplies outflows by {irr:.4f}")
    print(f"   95% CI: [{irr_lower:.4f}, {irr_upper:.4f}]")
    
    if irr > 1:
        percent_change = (irr - 1) * 100
        print(f"   → Each additional fatality INCREASES outflows by {percent_change:.2f}%")
        print(f"\n   📌 This means: 1 fatality → {percent_change:.1f}% more outflows")
        print(f"      Which is approximately {percent_change/100 * np.mean(Y):.4f} additional outflows per fatality")
    elif irr < 1:
        percent_change = (1 - irr) * 100
        print(f"   → Each additional fatality DECREASES outflows by {percent_change:.2f}%")
    else:
        print(f"   → No detectable effect")
    
    # Calculate the ATE in levels (approximate)
    mean_outflows = np.mean(Y)
    ate_approx = fatalities_coef * mean_outflows  # For small coefficients
    print(f"\n📊 Approximate ATE (in levels):")
    print(f"   Each additional fatality causes approximately {ate_approx:.4f} more outflows")
    print(f"   (This is an approximation using the mean outcome level)")

except Exception as e:
    print(f"\n✗ Error: {e}")
    
    # Try alternative: use Quasi-Poisson with robust SE
    print("\nTrying alternative: Quasi-Poisson with robust SE...")
    
    try:
        poisson_model = sm.GLM(Y_array, X_with_intercept, 
                               family=sm.families.Poisson(link=sm.families.links.log()))
        poisson_results = poisson_model.fit(cov_type='HC1')
        
        print("✓ Model fitted with HC1 robust standard errors")
        
        # Extract results
        fatalities_coef = poisson_results.params[fatalities_idx]
        fatalities_se = poisson_results.bse[fatalities_idx]
        fatalities_pval = poisson_results.pvalues[fatalities_idx]
        
        print(f"\n📊 Effect of Fatalities on Outflows:")
        print(f"   Coefficient: {fatalities_coef:.6f}")
        print(f"   P-value: {fatalities_pval:.6f}")
        
        irr = np.exp(fatalities_coef)
        print(f"\n📊 IRR: {irr:.4f}")
        print(f"   → Each additional fatality changes outflows by {(irr-1)*100:.2f}%")
        
        if fatalities_pval < 0.05:
            print(f"   ✓ STATISTICALLY SIGNIFICANT at 5% level")
        else:
            print(f"   ✗ NOT statistically significant at 5% level")
            
    except Exception as e2:
        print(f"✗ Alternative also failed: {e2}")

print("\n" + "=" * 70)
print("✓ Analysis Complete!")
print("=" * 70)