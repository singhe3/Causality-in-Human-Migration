import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from econml.dml import LinearDML
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. LOAD YOUR EXCEL FILE
# =============================================================================

def load_data():
    """
    Load your specific Excel file
    """
    file_path = 'EditedVersion_with_Lags_1_2.xlsx'
    
    print(f"📂 Loading file: {file_path}")
    df = pd.read_excel(file_path, sheet_name=0)
    
    print(f"✓ Data loaded successfully")
    print(f"  Shape: {df.shape} rows × {df.shape[1]} columns")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  Date range: {df['YearMonth'].min()} to {df['YearMonth'].max()}")
    
    return df

# =============================================================================
# 2. DATA PREPARATION
# =============================================================================

def prepare_data(df):
    """
    Prepare data for DML analysis
    """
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
    
    # Sort by province and date for panel structure
    data = data.sort_values(['Province', 'date'])
    
    # Forward fill missing values within each province
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    data[numeric_cols] = data.groupby('Province')[numeric_cols].ffill()
    data[numeric_cols] = data.groupby('Province')[numeric_cols].bfill()
    
    # Drop rows with missing values
    data = data.dropna()
    print(f"✓ After cleaning: {data.shape[0]} rows")
    print(f"  Unique provinces: {data['Province'].nunique()}")
    
    return data

# =============================================================================
# 3. HELPER: Extract ATE and CI correctly
# =============================================================================

def extract_ate_and_ci(dml, X):
    """
    Extract ATE and confidence intervals correctly from DML model
    """
    ate = None
    ate_mean = None
    ci_lower = None
    ci_upper = None
    p_value = None
    
    # Get the ATE (Average Treatment Effect) - THIS IS WHAT WE WANT
    try:
        ate = dml.effect(X=X)
        ate_mean = np.mean(ate)
        print(f"✓ ATE from effect(): {ate_mean:.10f}")
    except Exception as e:
        print(f"✗ Could not get effect(): {e}")
    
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
    
    # Get p-value (if available)
    try:
        if hasattr(dml, 'pvalues_'):
            p_value = dml.pvalues_[0]
            print(f"✓ P-value: {p_value:.6f}")
        else:
            print("✗ P-value not available")
    except:
        print("✗ P-value not available")
    
    return ate_mean, p_value, ci_lower, ci_upper

# =============================================================================
# 4. SINGLE TREATMENT DML - CURRENT FATALITIES ONLY
# =============================================================================

def single_treatment_dml(data):
    """
    DML with single treatment (Current Fatalities only)
    Lagged fatalities are confounders
    """
    print("\n" + "=" * 70)
    print("SINGLE TREATMENT DML - EFFECT OF CURRENT FATALITIES ON OUTFLOWS")
    print("=" * 70)
    
    # Variables
    Y = data['Outflows'].values
    T = data['Fatalities'].values  # CURRENT FATALITIES ONLY
    
    # Confounders: EVERYTHING ELSE including lagged fatalities
    confounders = [
        'Population',
        'province_encoded',
        'quarter',
        'month_sin',
        'month_cos',
        'year',
        # Lagged fatalities are CONFOUNDERS, not treatments
        'Fatalities_Lag1',
        'Outflows_Lag1',
        'Fatalities_Lag2',
        'Outflows_Lag2'
    ]
    
    X = data[confounders].values
    
    print(f"✓ Treatment: Fatalities (current month only)")
    print(f"✓ Outcome: Outflows")
    print(f"✓ Confounders include: {confounders}")
    print(f"✓ Sample size: {len(Y)} observations")
    
    # First-stage models with Gradient Boosting
    model_y = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        subsample=0.8,
        loss='huber'
    )
    
    model_t = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        subsample=0.8,
        loss='huber'
    )
    
    # DML model
    dml = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=False,
        cv=5,
        mc_iters=3,
        random_state=42
    )
    
    print("✓ Building DML model...")
    dml.fit(Y, T, X=X)
    print("✓ Model fitted successfully")
    
    # Extract ATE and CI correctly
    ate, p_value, ci_lower, ci_upper = extract_ate_and_ci(dml, X)
    
    # Get coef_ for reference (NOT the ATE!)
    coef_cate = None
    try:
        if hasattr(dml, 'coef_'):
            coef_cate = dml.coef_[0]
            print(f"📌 Note: dml.coef_ = {coef_cate:.10f} (NOT the ATE - this is CATE coefficient)")
    except:
        pass
    
    return dml, ate, p_value, confounders, ci_lower, ci_upper

# =============================================================================
# 5. CHECK STATISTICAL SIGNIFICANCE
# =============================================================================

def check_statistical_significance(results):
    """
    Check statistical significance of the results
    """
    print("\n" + "=" * 70)
    print("CHECKING STATISTICAL SIGNIFICANCE")
    print("=" * 70)
    
    # Check Single Treatment
    print("\n📊 SINGLE TREATMENT (Current Fatalities → Outflows):")
    print("-" * 50)
    
    ate = results['single_treatment']['ate']
    p_value = results['single_treatment']['p_value']
    ci_lower = results['single_treatment']['ci_lower']
    ci_upper = results['single_treatment']['ci_upper']
    
    print(f"ATE: {ate:.10f}")
    
    if p_value is not None:
        print(f"P-value: {p_value:.6f}")
        if p_value < 0.05:
            print(f"✓ STATISTICALLY SIGNIFICANT at 5% level")
        else:
            print(f"✗ NOT statistically significant at 5% level")
    else:
        print("  (P-value not available)")
    
    if ci_lower is not None and ci_upper is not None:
        print(f"95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]")
        if ci_lower <= 0 <= ci_upper:
            print("  → Confidence interval contains ZERO → NOT statistically significant")
        else:
            print("  → Confidence interval does NOT contain ZERO → STATISTICALLY SIGNIFICANT")
    else:
        print("  (Confidence intervals not available)")

# =============================================================================
# 6. VISUALIZE THE RESULTS
# =============================================================================

def visualize_results(data):
    """
    Create visualizations of the data
    """
    print("\n" + "=" * 70)
    print("VISUALIZING THE RESULTS")
    print("=" * 70)
    
    # Create a simple visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Current Fatalities vs Outflows (raw data)
    axes[0, 0].scatter(data['Fatalities'], data['Outflows'], alpha=0.3, s=10)
    axes[0, 0].set_xlabel('Current Fatalities', fontsize=12)
    axes[0, 0].set_ylabel('Outflows', fontsize=12)
    axes[0, 0].set_title('Raw Data: Current Fatalities vs Outflows', fontsize=14)
    
    # Plot 2: Distribution of Current Fatalities
    axes[0, 1].hist(data['Fatalities'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Current Fatalities', fontsize=12)
    axes[0, 1].set_ylabel('Frequency', fontsize=12)
    axes[0, 1].set_title('Distribution of Current Fatalities', fontsize=14)
    
    # Plot 3: Outflows over time
    time_data = data.groupby('date')['Outflows'].sum().reset_index()
    axes[1, 0].plot(time_data['date'], time_data['Outflows'], linewidth=2)
    axes[1, 0].set_xlabel('Date', fontsize=12)
    axes[1, 0].set_ylabel('Total Outflows', fontsize=12)
    axes[1, 0].set_title('Outflows Over Time', fontsize=14)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Plot 4: Current Fatalities over time
    time_data_fatal = data.groupby('date')['Fatalities'].sum().reset_index()
    axes[1, 1].plot(time_data_fatal['date'], time_data_fatal['Fatalities'], linewidth=2, color='red')
    axes[1, 1].set_xlabel('Date', fontsize=12)
    axes[1, 1].set_ylabel('Total Fatalities', fontsize=12)
    axes[1, 1].set_title('Fatalities Over Time', fontsize=14)
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.suptitle('Somalia Displacement Analysis - Descriptive Statistics', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
    
    print("✓ Visualizations created successfully!")

# =============================================================================
# 7. MAIN EXECUTION
# =============================================================================

def main():
    """
    Main function to run all analyses
    """
    print("\n" + "=" * 70)
    print("CAUSAL ML WITH DML - CONFLICT & DISPLACEMENT ANALYSIS")
    print("File: EditedVersion_with_Lags_1_2.xlsx")
    print("=" * 70)
    
    # Step 1: Load data
    print("\n📂 Step 1: Loading data...")
    df = load_data()
    
    # Step 2: Prepare data
    print("\n🔧 Step 2: Preparing data...")
    data = prepare_data(df)
    
    # Step 3: Single treatment DML
    print("\n📊 Step 3: Single treatment analysis...")
    dml, ate, p_value, confounders, ci_lower, ci_upper = single_treatment_dml(data)
    
    # Step 4: Store results
    results = {
        'data': data,
        'confounders': confounders,
        'single_treatment': {
            'model': dml,
            'ate': ate,
            'p_value': p_value,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper
        }
    }
    
    # Step 5: Print final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    
    print(f"\n📋 Dataset: EditedVersion_with_Lags_1_2.xlsx")
    print(f"   Time period: 2018-2021")
    print(f"   Observations used: {data.shape[0]}")
    print(f"   Provinces: {data['Province'].nunique()}")
    
    print(f"\n📊 Research Question: Does current fatalities cause outflows?")
    print(f"   Treatment: Current Fatalities (t)")
    print(f"   Confounders: Population, Province, Time, Lagged Fatalities (t-1, t-2), Lagged Outflows (t-1, t-2)")
    
    if ate is not None:
        print(f"\n📊 Average Treatment Effect (ATE):")
        print(f"   Coefficient: {ate:.10f}")
        print(f"   Meaning: Each additional fatality in the current month")
        if ate > 0:
            print(f"   → increases outflows by {ate:.4f} people")
        elif ate < 0:
            print(f"   → decreases outflows by {abs(ate):.4f} people")
        else:
            print(f"   → has no detectable effect on outflows")
        
        if p_value is not None:
            print(f"   P-value: {p_value:.6f}")
            print(f"   {'✓ SIGNIFICANT at 5% level' if p_value < 0.05 else '✗ NOT SIGNIFICANT at 5% level'}")
        
        if ci_lower is not None and ci_upper is not None:
            print(f"   95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]")
            if ci_lower <= 0 <= ci_upper:
                print(f"   → CI contains zero → NOT statistically significant")
            else:
                print(f"   → CI does NOT contain zero → STATISTICALLY SIGNIFICANT")
    
    # Step 6: Check statistical significance
    check_statistical_significance(results)
    
    # Step 7: Visualize results
    visualize_results(data)
    
    print("\n" + "=" * 70)
    print("✓ Analysis Complete!")
    print("=" * 70)
    
    return results

# =============================================================================
# 8. RUN THE ANALYSIS
# =============================================================================

if __name__ == "__main__":
    results = main()