import pandas as pd
import numpy as np
import statsmodels.api as sm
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

# =============================================================================
# 3. CREATE LAGS FOR CONTROLS
# =============================================================================

for lag in range(1, 4):
    data[f'fatalities_lag_{lag}'] = data.groupby('Province')['Fatalities'].shift(lag)
    data[f'outflows_lag_{lag}'] = data.groupby('Province')['Outflows'].shift(lag)

# Drop rows with missing values
data = data.dropna()
print(f"✓ After cleaning: {data.shape[0]} rows")
print(f"  Unique provinces: {data['Province'].nunique()}")

# =============================================================================
# 4. CREATE LEADS (FUTURE OUTFLOWS) FOR LOCAL PROJECTIONS
# =============================================================================

max_horizon = 12
print(f"✓ Creating leads for horizons 0 to {max_horizon}")

for h in range(0, max_horizon + 1):
    if h == 0:
        data[f'outflows_lead_{h}'] = data['Outflows']
    else:
        data[f'outflows_lead_{h}'] = data.groupby('Province')['Outflows'].shift(-h)

# Drop rows with missing leads
data = data.dropna()
print(f"✓ Sample size after creating leads: {data.shape[0]} rows")

# =============================================================================
# 5. CREATE FIXED EFFECTS DUMMIES
# =============================================================================

# Province dummies
province_dummies = pd.get_dummies(data['Province'], prefix='prov', drop_first=True)

# Month dummies
month_dummies = pd.get_dummies(data['month'], prefix='month', drop_first=True)

# Year dummies
year_dummies = pd.get_dummies(data['year'], prefix='year', drop_first=True)

# Combine all dummies
dummies = pd.concat([province_dummies, month_dummies, year_dummies], axis=1)

# Join with data
data = pd.concat([data, dummies], axis=1)

print(f"✓ Created fixed effects dummies:")
print(f"  Province dummies: {province_dummies.shape[1]}")
print(f"  Month dummies: {month_dummies.shape[1]}")
print(f"  Year dummies: {year_dummies.shape[1]}")

# =============================================================================
# 6. RUN LOCAL PROJECTIONS
# =============================================================================

def run_local_projections(data, max_horizon, treatment='Fatalities'):
    """
    Run panel local projections for each horizon
    """
    print("\n" + "=" * 70)
    print("PANEL LOCAL PROJECTIONS")
    print("=" * 70)
    
    results = []
    
    # Control variables
    controls = [
        'Population',
        'fatalities_lag_1', 'outflows_lag_1',
        'fatalities_lag_2', 'outflows_lag_2',
        'fatalities_lag_3', 'outflows_lag_3'
    ]
    
    # Get dummy columns
    dummy_cols = [col for col in data.columns if col.startswith('prov_') or 
                  col.startswith('month_') or col.startswith('year_')]
    
    # All variables
    all_vars = [treatment] + controls + dummy_cols
    
    print(f"✓ Total variables: {len(all_vars)}")
    
    for h in range(0, max_horizon + 1):
        outcome = f'outflows_lead_{h}'
        
        print(f"\n📊 Estimating horizon: h = {h}")
        print("-" * 50)
        
        # Prepare data
        X = data[all_vars].copy()
        y = data[outcome].copy()
        
        # Convert to numeric
        X = X.astype(float)
        y = y.astype(float)
        
        # Add constant
        X = sm.add_constant(X)
        
        # Drop missing
        valid_idx = ~(y.isna() | X.isna().any(axis=1))
        X_clean = X[valid_idx]
        y_clean = y[valid_idx]
        
        if len(y_clean) == 0:
            print(f"✗ No valid observations")
            results.append({
                'horizon': h,
                'coefficient': np.nan,
                'std_error': np.nan,
                'p_value': np.nan,
                'ci_lower': np.nan,
                'ci_upper': np.nan,
                'r_squared': np.nan,
                'n_obs': 0
            })
            continue
        
        try:
            # Fit with clustered SE
            model = sm.OLS(y_clean, X_clean).fit(
                cov_type='cluster',
                cov_kwds={'groups': data.loc[valid_idx, 'Province'].values}
            )
            
            # Extract coefficient
            coef = model.params[treatment]
            se = model.bse[treatment]
            p_value = model.pvalues[treatment]
            ci_lower = coef - 1.96 * se
            ci_upper = coef + 1.96 * se
            
            results.append({
                'horizon': h,
                'coefficient': coef,
                'std_error': se,
                'p_value': p_value,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'r_squared': model.rsquared,
                'n_obs': len(y_clean)
            })
            
            print(f"✓ Coefficient: {coef:.6f}")
            print(f"  P-value: {p_value:.6f}")
            print(f"  95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]")
            
            if p_value < 0.05:
                print(f"  ✓ SIGNIFICANT at 5% level")
            else:
                print(f"  ✗ NOT significant")
                
        except Exception as e:
            print(f"✗ Error: {e}")
            results.append({
                'horizon': h,
                'coefficient': np.nan,
                'std_error': np.nan,
                'p_value': np.nan,
                'ci_lower': np.nan,
                'ci_upper': np.nan,
                'r_squared': np.nan,
                'n_obs': 0
            })
    
    return pd.DataFrame(results)

# =============================================================================
# 7. RUN THE ANALYSIS
# =============================================================================

results = run_local_projections(data, max_horizon, treatment='Fatalities')

# =============================================================================
# 8. DISPLAY RESULTS TABLE
# =============================================================================

print("\n" + "=" * 70)
print("RESULTS TABLE")
print("=" * 70)

valid_results = results.dropna(subset=['coefficient'])

if len(valid_results) > 0:
    print("\n" + "-" * 90)
    print(f"{'Horizon':<10} {'Coefficient':>12} {'Std Error':>12} {'P-value':>10} {'95% CI':>25} {'Sig':>6}")
    print("-" * 90)
    
    for _, row in valid_results.iterrows():
        sig = "✓" if row['p_value'] < 0.05 else "✗"
        ci_str = f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
        print(f"{int(row['horizon']):<10} {row['coefficient']:>12.6f} {row['std_error']:>12.6f} {row['p_value']:>10.4f} {ci_str:>25} {sig:>6}")
    
    print("-" * 90)
else:
    print("✗ No valid results")

# =============================================================================
# 9. VISUALIZE IMPULSE RESPONSE
# =============================================================================

print("\n" + "=" * 70)
print("IMPULSE RESPONSE FUNCTION")
print("=" * 70)

if len(valid_results) > 0:
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot impulse response
    ax.plot(valid_results['horizon'], 
            valid_results['coefficient'], 
            linewidth=2.5, color='blue', label='Point Estimate')
    
    # Plot confidence intervals
    ax.fill_between(valid_results['horizon'], 
                    valid_results['ci_lower'], 
                    valid_results['ci_upper'], 
                    alpha=0.2, color='blue', label='95% CI')
    
    # Highlight significant horizons
    sig_horizons = valid_results[valid_results['p_value'] < 0.05]
    if len(sig_horizons) > 0:
        ax.scatter(sig_horizons['horizon'], sig_horizons['coefficient'], 
                  color='red', s=100, zorder=5, label='Significant (p<0.05)')
    
    # Reference lines
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle=':', alpha=0.5, linewidth=1)
    
    ax.set_xlabel('Horizon (months after treatment)', fontsize=13)
    ax.set_ylabel('Effect of 1 additional fatality on Outflows', fontsize=13)
    ax.set_title('Panel Local Projections: Dynamic Effect of Fatalities on Outflows', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Impulse response function plotted successfully!")
else:
    print("✗ No valid results to plot")

# =============================================================================
# 10. INTERPRETATION
# =============================================================================

print("\n" + "=" * 70)
print("INTERPRETATION SUMMARY")
print("=" * 70)

if len(valid_results) > 0:
    # Find peak effect
    peak_idx = valid_results['coefficient'].abs().idxmax()
    peak_horizon = valid_results.loc[peak_idx, 'horizon']
    peak_effect = valid_results.loc[peak_idx, 'coefficient']
    peak_p = valid_results.loc[peak_idx, 'p_value']
    
    print(f"\n📊 Peak Effect:")
    print(f"   Occurs at horizon {int(peak_horizon)} months after treatment")
    print(f"   Effect size: {peak_effect:.6f}")
    print(f"   P-value: {peak_p:.6f}")
    if peak_p < 0.05:
        print(f"   ✓ Statistically significant at 5% level")
    else:
        print(f"   ✗ Not statistically significant at 5% level")
    
    # Immediate effect
    h0 = valid_results[valid_results['horizon'] == 0]
    if len(h0) > 0:
        h0_row = h0.iloc[0]
        print(f"\n📊 Immediate Effect (same month):")
        print(f"   Coefficient: {h0_row['coefficient']:.6f}")
        print(f"   P-value: {h0_row['p_value']:.6f}")
        if h0_row['p_value'] < 0.05:
            print(f"   ✓ Statistically significant")
        else:
            print(f"   ✗ Not statistically significant")
    
    # Cumulative effect
    cum_effect = valid_results['coefficient'].sum()
    print(f"\n📊 Cumulative Effect (0 to {max_horizon} months):")
    print(f"   Total: {cum_effect:.6f}")
    
    # Dynamic pattern
    print(f"\n📊 Dynamic Pattern:")
    if len(valid_results) > 6:
        first_effects = valid_results[valid_results['horizon'] <= 3]['coefficient'].mean()
        later_effects = valid_results[valid_results['horizon'] > 6]['coefficient'].mean()
        
        if abs(first_effects) > abs(later_effects):
            print(f"   Effect is stronger in the first 3 months (avg: {first_effects:.4f})")
            print(f"   Effect diminishes after 6 months (avg: {later_effects:.4f})")
            print(f"   → This is a temporary/transitory effect")
        else:
            print(f"   Effect is persistent (doesn't diminish over time)")
    
    # Number of significant horizons
    n_sig = len(valid_results[valid_results['p_value'] < 0.05])
    print(f"\n📊 Significance Pattern:")
    print(f"   {n_sig} out of {len(valid_results)} horizons are statistically significant")

# =============================================================================
# 11. SAVE RESULTS
# =============================================================================

results.to_csv('panel_local_projections_results.csv', index=False)
print("\n💾 Results saved to 'panel_local_projections_results.csv'")

print("\n" + "=" * 70)
print("✓ Analysis Complete!")
print("=" * 70)