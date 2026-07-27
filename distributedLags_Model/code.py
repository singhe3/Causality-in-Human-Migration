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
# 2. DATA PREPARATION WITH FIXED EFFECTS
# =============================================================================

def prepare_data_with_FE(df):
    """
    Prepare data with Province FE, Month FE, and Distributed Lags
    """
    data = df.copy()
    
    # Convert date
    data['date'] = pd.to_datetime(data['YearMonth'] + '-01')
    data['year'] = data['date'].dt.year
    data['month'] = data['date'].dt.month
    
    # Filter for 2018-2021
    data = data[(data['year'] >= 2018) & (data['year'] <= 2021)]
    print(f"✓ Filtered to 2018-2021: {data.shape[0]} rows")
    
    # ================================================================
    # PROVINCE FIXED EFFECTS (One-hot encoding)
    # ================================================================
    province_dummies = pd.get_dummies(data['Province'], prefix='province')
    data = pd.concat([data, province_dummies], axis=1)
    
    # ================================================================
    # MONTH FIXED EFFECTS (One-hot encoding)
    # ================================================================
    month_dummies = pd.get_dummies(data['month'], prefix='month')
    data = pd.concat([data, month_dummies], axis=1)
    
    # ================================================================
    # DISTRIBUTED LAGS - Multiple lags for both treatment and outcome
    # ================================================================
    
    # Sort by province and date to create lags properly
    data = data.sort_values(['Province', 'date'])
    
    # Create up to 6 lags (or however many you want)
    max_lags = 6
    
    for lag in range(1, max_lags + 1):
        # Lagged fatalities
        data[f'fatalities_lag_{lag}'] = data.groupby('Province')['Fatalities'].shift(lag)
        # Lagged outflows
        data[f'outflows_lag_{lag}'] = data.groupby('Province')['Outflows'].shift(lag)
    
    # ================================================================
    # DROP rows with missing values (from lags)
    # ================================================================
    data = data.dropna()
    
    print(f"✓ After cleaning: {data.shape[0]} rows")
    print(f"  Unique provinces: {data['Province'].nunique()}")
    print(f"  Unique months: {data['month'].nunique()}")
    print(f"  Max lags: {max_lags}")
    
    return data, max_lags

# =============================================================================
# 3. HELPER: Extract ATE and CI correctly
# =============================================================================

def extract_ate_and_ci(dml, X):
    """
    Extract ATE and confidence intervals correctly from DML model
    """
    ate_mean = None
    ci_lower = None
    ci_upper = None
    p_value = None
    
    # Get the ATE (Average Treatment Effect)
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
# 4. DML WITH PROVINCE FE + MONTH FE + DISTRIBUTED LAGS
# =============================================================================

def run_dml_with_FE_and_lags(data, max_lags, treatment_col='Fatalities'):
    """
    Run DML with Province FE, Month FE, and Distributed Lags
    """
    print("\n" + "=" * 70)
    print("DML WITH PROVINCE FE + MONTH FE + DISTRIBUTED LAGS")
    print("=" * 70)
    
    # ================================================================
    # DEFINE VARIABLES
    # ================================================================
    
    # Outcome
    Y = data['Outflows'].values
    
    # Treatment (Current Fatalities)
    T = data[treatment_col].values
    
    # ================================================================
    # CONFOUNDERS: Everything except treatment and outcome
    # ================================================================
    
    # Province dummies (exclude one to avoid multicollinearity)
    province_cols = [col for col in data.columns if col.startswith('province_')]
    # Drop the first province dummy to avoid perfect multicollinearity
    if province_cols:
        province_cols = province_cols[1:]  # Drop first
    
    # Month dummies (exclude one to avoid multicollinearity)
    month_cols = [col for col in data.columns if col.startswith('month_')]
    if month_cols:
        month_cols = month_cols[1:]  # Drop first
    
    # Lagged variables
    lag_cols = []
    for lag in range(1, max_lags + 1):
        lag_cols.append(f'fatalities_lag_{lag}')
        lag_cols.append(f'outflows_lag_{lag}')
    
    # Other confounders
    other_confounders = [
        'Population',
        'year'
    ]
    
    # Combine all confounders
    confounders = province_cols + month_cols + lag_cols + other_confounders
    
    # Remove any duplicates
    confounders = list(dict.fromkeys(confounders))
    
    X = data[confounders].values
    
    print(f"✓ Treatment: {treatment_col} (current month)")
    print(f"✓ Outcome: Outflows")
    print(f"✓ Province FEs: {len(province_cols)}")
    print(f"✓ Month FEs: {len(month_cols)}")
    print(f"✓ Distributed Lags: {max_lags} lags each for fatalities and outflows")
    print(f"✓ Total Confounders: {len(confounders)}")
    print(f"✓ Sample size: {len(Y)} observations")
    
    # ================================================================
    # FIRST-STAGE MODELS
    # ================================================================
    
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
    
    # ================================================================
    # DML MODEL
    # ================================================================
    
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
    
    # ================================================================
    # EXTRACT RESULTS
    # ================================================================
    
    ate, p_value, ci_lower, ci_upper = extract_ate_and_ci(dml, X)
    
    # Get coef_ for reference (NOT the ATE!)
    try:
        if hasattr(dml, 'coef_'):
            coef_cate = dml.coef_[0]
            print(f"📌 Note: dml.coef_ = {coef_cate:.10f} (NOT the ATE - this is CATE coefficient)")
    except:
        pass
    
    return dml, ate, p_value, confounders, ci_lower, ci_upper

# =============================================================================
# 5. COMPARE DIFFERENT LAG STRUCTURES
# =============================================================================

def compare_lag_structures(data, max_lags_list=[3, 6, 12]):
    """
    Compare DML results with different lag structures
    """
    print("\n" + "=" * 70)
    print("COMPARING DIFFERENT LAG STRUCTURES")
    print("=" * 70)
    
    results_list = []
    
    for max_lags in max_lags_list:
        print(f"\n📊 Testing with {max_lags} lags...")
        print("-" * 50)
        
        # Prepare data with this many lags
        data_with_lags = data.copy()
        
        # Create lags up to max_lags
        for lag in range(1, max_lags + 1):
            data_with_lags[f'fatalities_lag_{lag}'] = data_with_lags.groupby('Province')['Fatalities'].shift(lag)
            data_with_lags[f'outflows_lag_{lag}'] = data_with_lags.groupby('Province')['Outflows'].shift(lag)
        
        data_with_lags = data_with_lags.dropna()
        
        # Run DML
        dml, ate, p_value, confounders, ci_lower, ci_upper = run_dml_with_FE_and_lags(
            data_with_lags, 
            max_lags=max_lags
        )
        
        results_list.append({
            'max_lags': max_lags,
            'ATE': ate,
            'p_value': p_value,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper
        })
    
    # Print comparison
    print("\n" + "=" * 70)
    print("LAG STRUCTURE COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Lags':<10} {'ATE':>15} {'95% CI':>35} {'Significant':>12}")
    print("-" * 75)
    
    for res in results_list:
        if res['ATE'] is not None:
            ci_str = f"[{res['ci_lower']:.6f}, {res['ci_upper']:.6f}]" if res['ci_lower'] is not None else "N/A"
            sig = "✓" if (res['p_value'] is not None and res['p_value'] < 0.05) else "✗"
            print(f"{res['max_lags']:<10} {res['ATE']:>15.10f} {ci_str:>35} {sig:>12}")
    
    return results_list

# =============================================================================
# 6. VISUALIZE RESULTS
# =============================================================================

def visualize_FE_results(data):
    """
    Visualize the data with fixed effects structure
    """
    print("\n" + "=" * 70)
    print("VISUALIZING THE DATA")
    print("=" * 70)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Fatalities vs Outflows by Province
    provinces = data.groupby('Province')['Outflows'].sum().nlargest(10).index
    data_top = data[data['Province'].isin(provinces)]
    
    for province in provinces:
        province_data = data_top[data_top['Province'] == province]
        axes[0, 0].scatter(province_data['Fatalities'], province_data['Outflows'], 
                          alpha=0.5, label=province, s=10)
    axes[0, 0].set_xlabel('Fatalities', fontsize=12)
    axes[0, 0].set_ylabel('Outflows', fontsize=12)
    axes[0, 0].set_title('Fatalities vs Outflows by Province', fontsize=14)
    axes[0, 0].legend(loc='upper left', fontsize=8)
    
    # Plot 2: Outflows by Month (seasonality)
    month_data = data.groupby('month')['Outflows'].mean().reset_index()
    axes[0, 1].bar(month_data['month'], month_data['Outflows'], alpha=0.7)
    axes[0, 1].set_xlabel('Month', fontsize=12)
    axes[0, 1].set_ylabel('Average Outflows', fontsize=12)
    axes[0, 1].set_title('Seasonality: Average Outflows by Month', fontsize=14)
    axes[0, 1].set_xticks(range(1, 13))
    
    # Plot 3: Outflows over time with province averages
    time_data = data.groupby('date')['Outflows'].mean().reset_index()
    axes[1, 0].plot(time_data['date'], time_data['Outflows'], linewidth=2, color='blue')
    axes[1, 0].set_xlabel('Date', fontsize=12)
    axes[1, 0].set_ylabel('Average Outflows', fontsize=12)
    axes[1, 0].set_title('Average Outflows Over Time', fontsize=14)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Plot 4: Correlation between current and lagged fatalities
    for lag in [1, 3, 6]:
        if f'fatalities_lag_{lag}' in data.columns:
            corr = data['Fatalities'].corr(data[f'fatalities_lag_{lag}'])
            axes[1, 1].scatter(data[f'fatalities_lag_{lag}'], data['Fatalities'], 
                             alpha=0.2, s=10, label=f'Lag {lag}: r={corr:.2f}')
    axes[1, 1].set_xlabel('Lagged Fatalities', fontsize=12)
    axes[1, 1].set_ylabel('Current Fatalities', fontsize=12)
    axes[1, 1].set_title('Autocorrelation: Current vs Lagged Fatalities', fontsize=14)
    axes[1, 1].legend()
    
    plt.suptitle('Panel Data Structure: Province FE + Month FE + Distributed Lags', 
                 fontsize=16, y=1.02)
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
    print("DML WITH PROVINCE FE + MONTH FE + DISTRIBUTED LAGS")
    print("File: EditedVersion_with_Lags_1_2.xlsx")
    print("=" * 70)
    
    # Step 1: Load data
    print("\n📂 Step 1: Loading data...")
    df = load_data()
    
    # Step 2: Prepare data with FE and lags
    print("\n🔧 Step 2: Preparing data with Province FE, Month FE, and Distributed Lags...")
    data, max_lags = prepare_data_with_FE(df)
    
    # Step 3: Run DML with full specification
    print("\n📊 Step 3: Running DML with full specification...")
    dml, ate, p_value, confounders, ci_lower, ci_upper = run_dml_with_FE_and_lags(
        data, 
        max_lags=max_lags,
        treatment_col='Fatalities'
    )
    
    # Step 4: Compare different lag structures
    print("\n📊 Step 4: Comparing different lag structures...")
    lag_results = compare_lag_structures(data, max_lags_list=[3, 6, 12])
    
    # Step 5: Visualize results
    visualize_FE_results(data)
    
    # Step 6: Final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    
    print(f"\n📋 Dataset: EditedVersion_with_Lags_1_2.xlsx")
    print(f"   Time period: 2018-2021")
    print(f"   Observations used: {data.shape[0]}")
    print(f"   Provinces: {data['Province'].nunique()}")
    print(f"   Months: {data['month'].nunique()}")
    print(f"   Max lags: {max_lags}")
    
    print(f"\n📊 Model Specification:")
    print(f"   • Province Fixed Effects (34 provinces)")
    print(f"   • Month Fixed Effects (12 months)")
    print(f"   • Distributed Lags ({max_lags} lags each for fatalities and outflows)")
    print(f"   • Additional Controls: Population, Year")
    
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
    
    print("\n" + "=" * 70)
    print("✓ Analysis Complete!")
    print("=" * 70)
    
    return {
        'data': data,
        'dml': dml,
        'ate': ate,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confounders': confounders,
        'lag_results': lag_results
    }

# =============================================================================
# 8. RUN THE ANALYSIS
# =============================================================================

if __name__ == "__main__":
    results = main()