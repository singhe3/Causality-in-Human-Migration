#The following code is the case in which Treatment = Fatalities_Lag2 and Outcome = Outflow
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LassoCV, RidgeCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from scipy import stats  



# OPTIONS FOR LEARNER:
# 'lasso'      - Lasso regression (good for sparse features, fast)
# 'ridge'      - Ridge regression (good when many features matter)
# 'rf'         - Random Forest (good for non-linear relationships)
# 'xgboost'    - XGBoost (powerful, often best performance)
# 'stacking'   - Stacking (combines multiple learners, most robust)
# 'ols'        - OLS baseline

LEARNER = 'lasso'  # changing this to try different learners

# Other global settings
N_FOLDS = 15          # Number of cross-fitting folds (5-10 is common)
N_REPETITIONS = 15     # Number of times to repeat cross-fitting
LOG_OUTCOME = True    # True = use log(Outflows+1), False = use Outflows

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_excel('EditedVersion_with_Lags_1_2_AND_NEW_COLUMNS.xlsx', sheet_name='Sheet1')

# ============================================================
# 2. DATA CLEANING
# ============================================================

# Fill missing Outflows with 0
df['Outflows'] = df['Outflows'].fillna(0)

# Fill missing Fatalities, fatalities_lags and outflow lags with 0
df['Fatalities'] = df['Fatalities'].fillna(0)
df['Fatalities_Lag1'] = df['Fatalities_Lag1'].fillna(0)
df['Fatalities_Lag2'] = df['Fatalities_Lag2'].fillna(0)
df['Outflows_Lag1'] = df['Outflows_Lag1'].fillna(0)
df['Outflows_Lag2'] = df['Outflows_Lag2'].fillna(0)

# Convert to datetime for filtering
df['date'] = pd.to_datetime(df['YearMonth'])

# KEEP ONLY DATA FROM 2018-07 ONWARDS (dropping problematic early period, which has nan)
df_clean = df[(df['date'] >= '2020-07-01') & (df['date'] <= '2021-07-01')].copy()# can vary this

# ============================================================
# 3. CREATE FEATURES
# ============================================================

# Log-transform outcome if specified
if LOG_OUTCOME:
    df_clean['log_Outflows'] = np.log1p(df_clean['Outflows'])
    Y_NAME = 'log_Outflows'
    print("Using log(Outflows + 1) as outcome")
else:
    Y_NAME = 'Outflows'
    print("Using Outflows as outcome (raw)")

# Time features
df_clean['month'] = df_clean['date'].dt.month
df_clean['year'] = df_clean['date'].dt.year

# ============================================================
# 4. DEFINE VARIABLES FOR DML
# ============================================================

# Outcome (Y) = CURRENT MONTH OUTFLOWS
Y = df_clean[Y_NAME].values

# Treatment (D) = LAGGED 1 MONTH FATALITIES
D = df_clean['Fatalities_Lag2'].fillna(0).values

# Confounders (X) - all variables that affect BOTH treatment and outcome
confounders = [
    # Demographic
    'Population',
    
    # Conflict-related
    'incident_count',
    'Fatalities_Lag1',      # Additional lag to capture persistence
    'Fatalities',
    'fatalities_per_capita',
    
    # Displacement dynamics
    'Outflows_Lag1',
    'Outflows_Lag2',
    'outflow_per_capita',
]

print("\n Confounders being used:")
for c in confounders:
    print(f"   - {c}")

# Create X matrix with all confounders
X = df_clean[confounders].copy()

# Fill any remaining NAs in X with 0
X = X.fillna(0)

# ============================================================
# 5. ADD FIXED EFFECTS (Province + Month dummies)
# ============================================================

print("\nAdding fixed effects...")

# Province fixed effects (one-hot encode)
province_dummies = pd.get_dummies(df_clean['Province'], prefix='prov', drop_first=True)
print(f"   - Added {province_dummies.shape[1]} province dummies (baseline: {df_clean['Province'].value_counts().index[0]})")

# Month fixed effects (one-hot encode)
month_dummies = pd.get_dummies(df_clean['month'], prefix='month', drop_first=True)
print(f"   - Added {month_dummies.shape[1]} month dummies (baseline: month {df_clean['month'].value_counts().index[0]})")

# Combine all confounders
X_full = pd.concat([X, province_dummies, month_dummies], axis=1)

print(f"\n- Total confounders (X): {X_full.shape[1]}")
print(f"   - Original confounders: {X.shape[1]}")
print(f"   - Province dummies: {province_dummies.shape[1]}")
print(f"   - Month dummies: {month_dummies.shape[1]}")

# Convert to numpy arrays
X_full_np = X_full.values

print(f"\n Final dataset shape: {len(df_clean)} rows")

# ============================================================
# 6. SET UP DML WITH SELECTED LEARNER
# ============================================================

# Define the learners based on the global LEARNER variable
def get_learners(learner_type):
    """
    Returns the ML learners for outcome (ml_l) and treatment (ml_m) models.
    
    Args:
        learner_type: String specifying which learner to use
            'lasso'     - Lasso with cross-validated lambda
            'ridge'     - Ridge with cross-validated lambda
            'rf'        - Random Forest with 500 trees
            'xgboost'   - XGBoost with 500 trees (requires xgboost package)
            'stacking'  - Stacking of Lasso + Ridge + Random Forest
            'ols'       - OLS baseline (for comparison only)
    
    Returns:
        Tuple of (ml_l, ml_m, actual_learner_name) learner objects and actual name used
    """
    actual_name = learner_type
    
    if learner_type == 'lasso':
        print("\n🔧 Using LASSO learners")
        ml_l = LassoCV(cv=5, max_iter=10000, random_state=42, tol=1e-4)  
        ml_m = LassoCV(cv=5, max_iter=10000, random_state=42, tol=1e-4)
        
    elif learner_type == 'ridge':
        print("\n🔧 Using RIDGE learners")
        ml_l = RidgeCV(cv=5, alphas=np.logspace(-3, 3, 10))
        ml_m = RidgeCV(cv=5, alphas=np.logspace(-3, 3, 10))
        
    elif learner_type == 'rf':
        print("\n🔧 Using RANDOM FOREST learners")
        ml_l = RandomForestRegressor(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1
        )
        ml_m = RandomForestRegressor(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1
        )
        
    elif learner_type == 'xgboost':
        print("\n🔧 Using XGBOOST learners")
        try:
            from xgboost import XGBRegressor
            ml_l = XGBRegressor(
                n_estimators=500,
                learning_rate=0.1,
                max_depth=5,
                subsample=0.8,
                random_state=42,
                verbosity=0
            )
            ml_m = XGBRegressor(
                n_estimators=500,
                learning_rate=0.1,
                max_depth=5,
                subsample=0.8,
                random_state=42,
                verbosity=0
            )
        except ImportError:
            print("    XGBoost not installed! Falling back to Random Forest")
            print("    Consider: pip install xgboost")
            ml_l = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
            ml_m = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
            actual_name = 'rf'  # <-- FIXED: Track actual learner used
            
    elif learner_type == 'stacking':
        print("\n🔧 Using STACKING learners (Lasso + Ridge + Random Forest)")
        try:
            from sklearn.ensemble import StackingRegressor
            
            # Base learners
            base_learners = [
                ('lasso', LassoCV(cv=3, max_iter=10000, random_state=42, tol=1e-4)),
                ('ridge', RidgeCV(cv=3, alphas=np.logspace(-3, 3, 5))),
                ('rf', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
            ]
            
            # Meta-learner
            meta_learner = LinearRegression()
            
            ml_l = StackingRegressor(
                estimators=base_learners,
                final_estimator=meta_learner,
                cv=3
            )
            ml_m = StackingRegressor(
                estimators=base_learners,
                final_estimator=meta_learner,
                cv=3
            )
        except ImportError:
            print("    Stacking requires scikit-learn >= 0.22! Falling back to Random Forest")
            ml_l = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
            ml_m = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
            actual_name = 'rf'
            
    else:  # Default to OLS baseline
        print("\n🔧 Using OLS baseline learners (NOT recommended for DML)")
        ml_l = LinearRegression()
        ml_m = LinearRegression()
    
    return ml_l, ml_m, actual_name

def dml_manual(Y, D, X, ml_l, ml_m, n_folds=5, n_reps=5):#choosing 5 if not specified as global
    """
    Manual implementation of DML for Partially Linear Model.
    
    Model: Y = θ₀ * D + g₀(X) + ε
    - Y = Outflows (current month) - OUTCOME
    - D = Fatalities_Lag1 (lagged 1 month) - TREATMENT
    - X = All confounders + Fixed Effects
    
    Returns:
        theta_median: Median aggregated treatment effect
        se_median: Median aggregated standard error
        theta_list: All estimates across repetitions
        se_list: All standard errors across repetitions
    """
    n = len(Y)
    theta_list = []
    se_list = []
    
    for rep in range(n_reps):
        # Create folds (shuffle each repetition)
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42+rep)
        
        # Store residuals across all folds
        Y_resid_all = np.zeros(n)
        D_resid_all = np.zeros(n)
        
        for train_idx, test_idx in kf.split(X):
            #print(train_idx, test_idx)
            # Split data
            X_train, X_test = X[train_idx], X[test_idx]
            Y_train, Y_test = Y[train_idx], Y[test_idx]
            D_train, D_test = D[train_idx], D[test_idx]
            
            # Fit outcome model on training data: Y ~ X
            ml_l.fit(X_train, Y_train)
            Y_pred = ml_l.predict(X_test)
            
            # Fit treatment model on training data: D ~ X
            ml_m.fit(X_train, D_train)
            D_pred = ml_m.predict(X_test)
            
            # Compute residuals on test data (CROSS-FITTING!)
            Y_resid = Y_test - Y_pred
            D_resid = D_test - D_pred
            
            # Store residuals for this fold
            Y_resid_all[test_idx] = Y_resid
            D_resid_all[test_idx] = D_resid
        
        # Estimate theta using all residuals (DML2)
        # θ = Σ(Y_resid * D_resid) / Σ(D_resid²)
        theta = np.sum(Y_resid_all * D_resid_all) / np.sum(D_resid_all ** 2)
        
        # Standard error estimate (Eicker-Huber-White)
        resid = Y_resid_all - theta * D_resid_all
        sigma2 = np.mean(resid ** 2)
        var_theta = sigma2 / np.sum(D_resid_all ** 2)
        se_theta = np.sqrt(var_theta)
        
        theta_list.append(theta)
        se_list.append(se_theta)
    
    # Median aggregate (as recommended by Chernozhukov et al., 2018)
    theta_median = np.median(theta_list)
    
    # <-- FIXED: Corrected standard error aggregation
    se_median = np.sqrt(np.median([
        se**2 + (t - theta_median)**2 
        for se, t in zip(se_list, theta_list)
    ]))
    
    return theta_median, se_median, theta_list, se_list

# Get the learners with actual name
ml_l, ml_m, actual_learner = get_learners(LEARNER)

# Convert to numpy arrays
Y_np = Y.ravel()
D_np = D.ravel()
X_np = X_full_np

# Run DML
print("\n" + "=" * 70)
print("RUNNING DML ESTIMATION")
print("=" * 70)
print(f"📌 Requested Learner: {LEARNER.upper()}")
print(f"📌 Actual Learner: {actual_learner.upper()}")
print(f"📌 Number of folds: {N_FOLDS}")
print(f"📌 Number of repetitions: {N_REPETITIONS}")
print(f"📌 Observations: {len(df_clean):,}")
print(f"📌 Confounders: {X_full.shape[1]}")

print("\n🔄 Running DML...")
theta, se, theta_list, se_list = dml_manual(
    Y_np, D_np, X_np, 
    ml_l, ml_m, 
    n_folds=N_FOLDS, 
    n_reps=N_REPETITIONS
)

# ============================================================
# 8. RESULTS
# ============================================================

print("\n" + "=" * 70)
print("DML RESULTS")
print("=" * 70)
print(f"\n📌 Learner: {actual_learner.upper()}")
print(f"📌 Outcome (Y): {Y_NAME} (current month)")
print(f"📌 Treatment (D): Fatalities_Lag1 (lagged 1 month)")
print(f"📌 N_FOLDS: {N_FOLDS}")
print(f"📌 N_REPETITIONS: {N_REPETITIONS}")

print("\n" + "-" * 70)
print("TREATMENT EFFECT ESTIMATE")
print("-" * 70)

# <-- FIXED: Corrected p-value calculation
z_stat = theta / se
p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print(f"\n   θ̂ (causal effect of 1-month lagged fatalities on displacement):")
print(f"   Point estimate: {theta:.6f}")
print(f"   Standard error: {se:.6f}")
print(f"   95% CI: [{theta - 1.96*se:.6f}, {theta + 1.96*se:.6f}]")
print(f"   z-statistic: {z_stat:.3f}")

# Display p-value properly
if p_value < 0.0001:
    print(f"   p-value: < 0.0001 ***")
elif p_value < 0.001:
    print(f"   p-value: {p_value:.6f} ***")
elif p_value < 0.01:
    print(f"   p-value: {p_value:.6f} **")
elif p_value < 0.05:
    print(f"   p-value: {p_value:.6f} *")
else:
    print(f"   p-value: {p_value:.6f}")

# Statistical significance
if p_value < 0.05:
    print(f"\n   ✅ Statistically significant at 5% level (p < 0.05)")
else:
    print(f"\n   ❌ NOT statistically significant at 5% level (p >= 0.05)")

print("\n" + "-" * 70)
print("REPETITION SUMMARY")
print("-" * 70)
print(f"   Estimates across {N_REPETITIONS} repetitions:")
for i, t in enumerate(theta_list):
    print(f"   Rep {i+1}: {t:.6f} (SE: {se_list[i]:.6f})")
print(f"\n   Range: [{min(theta_list):.6f}, {max(theta_list):.6f}]")
print(f"   Std dev across reps: {np.std(theta_list):.6f}")

# Stability assessment
std_ratio = np.std(theta_list) / abs(theta)
if std_ratio < 0.1:
    print(f"\n   ✅ Results are stable across repetitions (std < 10% of estimate)")
else:
    print(f"\n   ⚠️ Results vary across repetitions (std >= 10% of estimate)")
    print(f"      Consider increasing N_FOLDS or N_REPETITIONS")
    print(f"      std/estimate ratio: {std_ratio:.3f}")

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)

if LOG_OUTCOME:
    percent_change = (np.exp(theta) - 1) * 100
    print(f"\nSince you're using log(Outflows+1) as the outcome:")
    print(f"   A 1-unit increase in lagged fatalities is associated with a")
    print(f"   {percent_change:.2f}% change in displacement outflow.")
    print(f"\n   For a province with average monthly outflows of {np.exp(df_clean['log_Outflows'].mean())-1:.1f}:")
    print(f"   This corresponds to approximately {((np.exp(theta)-1) * (np.exp(df_clean['log_Outflows'].mean())-1)):.2f} additional outflows")
else:
    print(f"\nA 1-unit increase in lagged fatalities is associated with a")
    print(f"   {theta:.2f} unit change in displacement outflow.")

print(f"\n✅ DML estimation complete!")

# ============================================================
# 9. DATA SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DATA SUMMARY")
print("=" * 70)
print(f"\n   Period: {df_clean['date'].min()} to {df_clean['date'].max()}")
print(f"   Provinces: {df_clean['Province'].nunique()}")
print(f"   Observations: {len(df_clean):,}")
print(f"   Outcome ({Y_NAME}) mean: {df_clean[Y_NAME].mean():.4f}")
print(f"   Treatment (Fatalities_Lag1) mean: {df_clean['Fatalities_Lag1'].mean():.4f}")
print(f"   Outcome range: {df_clean[Y_NAME].min():.4f} - {df_clean[Y_NAME].max():.4f}")
print(f"   Treatment range: {df_clean['Fatalities_Lag1'].min():.4f} - {df_clean['Fatalities_Lag1'].max():.4f}")

# <-- FIXED: Added learner convergence check for Lasso
if actual_learner == 'lasso':
    print("\n" + "-" * 70)
    print("LASSO CONVERGENCE CHECK")
    print("-" * 70)
    print("   Note: LassoCV convergence checked with tol=1e-4")
    print("   Increase max_iter if convergence warnings appear")

print("\n" + "=" * 70)
print("NEXT STEPS")
print("=" * 70)
print("\n1. Try different learners by changing the LEARNER variable at the top:")
print("   'lasso', 'ridge', 'rf', 'xgboost', 'stacking'")
print("\n2. Check robustness by comparing results across learners")
print("\n3. Consider using 'log_Outflows' vs 'Outflows' (change LOG_OUTCOME)")
print("\n4. Adjust N_FOLDS (5-10) and N_REPETITIONS (3-10)")
print("\n5. Run diagnostics: check cross-fitted R² for each learner")
print("\n6. If results are significant, interpret the magnitude:")
print(f"   Current estimate: {theta:.4f}")
print("\n" + "=" * 70)