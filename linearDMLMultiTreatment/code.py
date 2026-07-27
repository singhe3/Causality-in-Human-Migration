import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from econml.dml import LinearDML
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. LOAD AND PREPARE DATA
# =============================================================================

def load_and_prepare_data():
    """Load and prepare the data"""
    file_path = 'EditedVersion_with_Lags_1_2.xlsx'
    print(f"📂 Loading file: {file_path}")
    df = pd.read_excel(file_path, sheet_name=0)
    
    print(f"✓ Data loaded: {df.shape} rows × {df.shape[1]} columns")
    print(f"  Columns: {df.columns.tolist()}")
    
    data = df.copy()
    
    # Convert date
    data['date'] = pd.to_datetime(data['YearMonth'] + '-01')
    data['year'] = data['date'].dt.year
    data['month'] = data['date'].dt.month
    
    # Filter for 2018-2021
    data = data[(data['year'] >= 2018) & (data['year'] <= 2021)]
    print(f"✓ Filtered to 2018-2021: {data.shape[0]} rows")
    
    # Province encoding
    data['province_encoded'] = data['Province'].astype('category').cat.codes
    
    # Create time features
    data['quarter'] = data['date'].dt.quarter
    data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
    data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
    
    # Rename lag columns
    if 'Fatalities_Lag1' in data.columns:
        data['fatalities_lag_1'] = data['Fatalities_Lag1']
    if 'Outflows_Lag1' in data.columns:
        data['outflows_lag_1'] = data['Outflows_Lag1']
    if 'Fatalities_Lag2' in data.columns:
        data['fatalities_lag_2'] = data['Fatalities_Lag2']
    if 'Outflows_Lag2' in data.columns:
        data['outflows_lag_2'] = data['Outflows_Lag2']
    
    # Create joint treatment
    data['treatment_joint'] = data['Fatalities']
    data['any_conflict'] = (data['Fatalities'] > 0).astype(int)
    
    # Sort and clean
    data = data.sort_values(['Province', 'date'])
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    data[numeric_cols] = data.groupby('Province')[numeric_cols].ffill()
    data[numeric_cols] = data.groupby('Province')[numeric_cols].bfill()
    data = data.dropna()
    
    print(f"✓ After cleaning: {data.shape[0]} rows")
    print(f"  Unique provinces: {data['Province'].nunique()}")
    
    return data

# =============================================================================
# 2. FIXED DML WITH CORRECT ATE EXTRACTION
# =============================================================================

def run_dml_corrected(data, treatment_col, treatment_name, is_binary=False):
    """
    Run DML with CORRECT ATE extraction (not coef_!)
    """
    print("\n" + "=" * 70)
    print(f"Treatment: {treatment_name}")
    print("=" * 70)
    
    Y = data['Outflows'].values
    T = data[treatment_col].values
    
    # Confounders
    confounders = [
        'Population', 'province_encoded', 'quarter', 
        'month_sin', 'month_cos', 'year',
        'fatalities_lag_1', 'outflows_lag_1',
        'fatalities_lag_2', 'outflows_lag_2'
    ]
    X = data[confounders].values
    
    print(f"✓ Sample size: {len(Y)} observations")
    print(f"✓ Confounders: {len(confounders)}")
    
    # First stage models
    model_y = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=5,
        min_samples_split=10, min_samples_leaf=5,
        random_state=42, subsample=0.8, loss='huber'
    )
    
    if is_binary:
        model_t = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5,
            min_samples_split=10, min_samples_leaf=5,
            random_state=42, subsample=0.8
        )
    else:
        model_t = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=5,
            min_samples_split=10, min_samples_leaf=5,
            random_state=42, subsample=0.8, loss='huber'
        )
    
    # DML model
    dml = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=is_binary,
        cv=5,
        mc_iters=3,
        random_state=42
    )
    
    print("✓ Fitting model...")
    dml.fit(Y, T, X=X)
    print("✓ Model fitted")
    
    # ================================================================
    # CORRECT: Use effect() for ATE, NOT coef_!
    # ================================================================
    
    # Get the ATE (Average Treatment Effect) - THIS IS WHAT WE WANT
    try:
        ate = dml.effect(X=X)
        ate_mean = np.mean(ate)
        print(f"✓ ATE from effect(): {ate_mean:.10f}")
    except Exception as e:
        print(f"✗ Could not get effect(): {e}")
        ate_mean = None
    
    # Get the confidence interval for the ATE
    try:
        ci_result = dml.effect_interval(X=X, alpha=0.05)
        
        if isinstance(ci_result, tuple) and len(ci_result) == 2:
            lower_bounds, upper_bounds = ci_result
            
            if hasattr(lower_bounds, '__len__') and len(lower_bounds) > 0:
                ci_lower = lower_bounds[0]
                ci_upper = upper_bounds[0]
            else:
                ci_lower = lower_bounds
                ci_upper = upper_bounds
        else:
            ci_lower = ci_result[0] if hasattr(ci_result, '__len__') else ci_result
            ci_upper = ci_result[1] if hasattr(ci_result, '__len__') and len(ci_result) > 1 else ci_result
            
        print(f"✓ CI from effect_interval(): [{ci_lower:.6f}, {ci_upper:.6f}]")
        
    except Exception as e:
        print(f"✗ Could not get effect_interval(): {e}")
        ci_lower = None
        ci_upper = None
    
    # Get p-value (if available)
    try:
        p_value = dml.pvalues_[0] if hasattr(dml, 'pvalues_') else None
        if p_value is not None:
            print(f"✓ P-value: {p_value:.6f}")
        else:
            print("✗ P-value not available")
    except:
        p_value = None
        print("✗ P-value not available")
    
    # ================================================================
    # VALIDATE: Does CI contain the ATE?
    # ================================================================
    
    print("\n" + "-" * 70)
    print("VALIDATION CHECK:")
    print("-" * 70)
    
    if ate_mean is not None and ci_lower is not None and ci_upper is not None:
        contains_ate = ci_lower <= ate_mean <= ci_upper
        contains_zero = ci_lower <= 0 <= ci_upper
        
        if contains_ate:
            print(f"✓ CI CORRECTLY contains the ATE ({ate_mean:.10f})")
        else:
            print(f"✗ ERROR: CI does NOT contain the ATE!")
            print(f"   ATE: {ate_mean:.10f}")
            print(f"   CI: [{ci_lower:.6f}, {ci_upper:.6f}]")
            print(f"   This indicates a bug in CI extraction!")
    
    # ================================================================
    # FINAL RESULTS
    # ================================================================
    
    print("\n" + "-" * 70)
    print("FINAL RESULTS:")
    print("-" * 70)
    
    if ate_mean is not None:
        print(f"📊 Average Treatment Effect (ATE): {ate_mean:.10f}")
    else:
        print(f"📊 ATE: N/A")
    
    if p_value is not None:
        print(f"📊 P-value: {p_value:.6f}")
        if p_value < 0.05:
            print(f"   ✓ STATISTICALLY SIGNIFICANT at 5% level")
        else:
            print(f"   ✗ NOT statistically significant at 5% level")
    
    if ci_lower is not None and ci_upper is not None:
        print(f"📊 95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]")
        if ci_lower <= 0 <= ci_upper:
            print(f"   → CI contains ZERO → NOT statistically significant")
        else:
            print(f"   → CI does NOT contain zero → STATISTICALLY SIGNIFICANT")
    
    # Print the coefficient for reference (but note it's NOT the ATE)
    try:
        if hasattr(dml, 'coef_'):
            print(f"\n📌 Note: dml.coef_ = {dml.coef_[0]:.10f} (NOT the ATE - this is CATE coefficient)")
    except:
        pass
    
    return {
        'model': dml,
        'ate': ate_mean,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    }

# =============================================================================
# 3. MAIN EXECUTION
# =============================================================================

def main():
    print("\n" + "=" * 70)
    print("DML WITH CORRECT ATE EXTRACTION")
    print("=" * 70)
    
    # Load and prepare data
    print("\n📂 Loading and preparing data...")
    data = load_and_prepare_data()
    
    # Run continuous treatment
    results_cont = run_dml_corrected(
        data, 
        treatment_col='treatment_joint',
        treatment_name="Total Fatalities (Continuous)",
        is_binary=False
    )
    
    # Run binary treatment
    results_binary = run_dml_corrected(
        data,
        treatment_col='any_conflict',
        treatment_name="Any Conflict (Binary)",
        is_binary=True
    )
    
    # Final comparison
    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Treatment Type':<25} {'ATE':>15} {'95% CI':>30} {'Significant':>12}")
    print("-" * 85)
    
    for name, res in [('Total Fatalities', results_cont), 
                      ('Any Conflict (Binary)', results_binary)]:
        if res['ate'] is not None:
            ci_str = f"[{res['ci_lower']:.6f}, {res['ci_upper']:.6f}]" if res['ci_lower'] is not None else "N/A"
            sig = "✓" if (res['p_value'] is not None and res['p_value'] < 0.05) else "✗"
            print(f"{name:<25} {res['ate']:>15.10f} {ci_str:>30} {sig:>12}")
    
    print("\n" + "=" * 70)
    print("✅ Analysis Complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()