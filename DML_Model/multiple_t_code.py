import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

# OPTIONS FOR LEARNER:
# 'lasso'      - Lasso regression (good for sparse features, fast)
# 'ridge'      - Ridge regression (good when many features matter)
# 'rf'         - Random Forest (good for non-linear relationships)
# 'xgboost'    - XGBoost (powerful, often best performance)
# 'stacking'   - Stacking (combines multiple learners, most robust)

LEARNER = 'xgboost'

# Number of cross-fitting folds and repetitions
N_FOLDS = 5
N_REPETITIONS = 5
LOG_OUTCOME = True

# ============================================================
# 1. LOAD AND CLEAN DATA
# ============================================================

df = pd.read_excel('EditedVersion_with_Lags_1_2_AND_NEW_COLUMNS.xlsx', sheet_name='Sheet1')

# Fill missing values
df['Outflows'] = df['Outflows'].fillna(0)
df['Fatalities'] = df['Fatalities'].fillna(0)
df['Fatalities_Lag1'] = df['Fatalities_Lag1'].fillna(0)
df['Fatalities_Lag2'] = df['Fatalities_Lag2'].fillna(0)
df['Outflows_Lag1'] = df['Outflows_Lag1'].fillna(0)
df['Outflows_Lag2'] = df['Outflows_Lag2'].fillna(0)

# Filter to 2018 onwards
df['date'] = pd.to_datetime(df['YearMonth'])
df_clean = df[df['date'] >= '2018-07-01'].copy()

# ============================================================
# 2. CREATE FEATURES
# ============================================================

if LOG_OUTCOME:
    df_clean['log_Outflows'] = np.log1p(df_clean['Outflows'])
    Y_NAME = 'log_Outflows'
    print(f"✅ Using log(Outflows + 1) as outcome")
else:
    Y_NAME = 'Outflows'
    print(f"✅ Using Outflows as outcome (raw)")

df_clean['month'] = df_clean['date'].dt.month
df_clean['year'] = df_clean['date'].dt.year

# ============================================================
# 3. DEFINE VARIABLES FOR MULTI-TREATMENT DML
# ============================================================

# Outcome (Y) = CURRENT MONTH OUTFLOWS
Y = df_clean[Y_NAME].values

# ============================================================
# MULTIPLE TREATMENTS (D) - We'll use both Fatalities and Fatalities_Lag1
# ============================================================

treatment_names = ['Fatalities', 'Fatalities_Lag1']
D = df_clean[treatment_names].values  # Shape: (n_samples, 2)

print(f"\n📋 Multiple Treatments (D): {len(treatment_names)} treatments")
for i, name in enumerate(treatment_names):
    print(f"   Treatment {i+1}: {name}")

# Confounders (X)
confounders = [
    'Population',
    'incident_count',
    'Fatalities_Lag2',
    'fatalities_per_capita',
    'Outflows_Lag1',
    'Outflows_Lag2',
    'outflow_per_capita',
]

print(f"\n📋 Confounders: {len(confounders)} variables")
for c in confounders:
    print(f"   - {c}")

X = df_clean[confounders].copy().fillna(0)

# ============================================================
# 4. ADD FIXED EFFECTS
# ============================================================

print("\n📋 Adding fixed effects...")

province_dummies = pd.get_dummies(df_clean['Province'], prefix='prov', drop_first=True)
month_dummies = pd.get_dummies(df_clean['month'], prefix='month', drop_first=True)

print(f"   - Added {province_dummies.shape[1]} province dummies")
print(f"   - Added {month_dummies.shape[1]} month dummies")

X_full = pd.concat([X, province_dummies, month_dummies], axis=1)
X_full_np = X_full.values

print(f"\n✅ Total confounders (X): {X_full.shape[1]}")
print(f"   - Original: {X.shape[1]}")
print(f"   - Province dummies: {province_dummies.shape[1]}")
print(f"   - Month dummies: {month_dummies.shape[1]}")
print(f"\n📊 Final dataset shape: {len(df_clean)} rows")

# ============================================================
# 5. CONVERT TO NUMPY ARRAYS (FIXED - Added this section)
# ============================================================

print("\n📊 Converting to numpy arrays...")
Y_np = Y.ravel()  # Shape: (n_samples,)
D_np = D          # Shape: (n_samples, n_treatments)
X_np = X_full_np  # Shape: (n_samples, n_confounders)

print(f"   Y shape: {Y_np.shape}")
print(f"   D shape: {D_np.shape}")
print(f"   X shape: {X_np.shape}")

# ============================================================
# 6. SET UP LEARNERS
# ============================================================

from sklearn.linear_model import LassoCV, RidgeCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from scipy import stats

def get_learners(learner_type, n_treatments=2):# originally meant for 2 treatments
    """
    Returns learners for MULTI-TREATMENT DML.
    We need separate learners for each treatment's nuisance function.
    """
    actual_name = learner_type
    
    def create_learner():
        if learner_type == 'lasso':
            return LassoCV(cv=5, max_iter=10000, random_state=42, tol=1e-4)
        elif learner_type == 'ridge':
            return RidgeCV(cv=5, alphas=np.logspace(-3, 3, 10))
        elif learner_type == 'rf':
            return RandomForestRegressor(
                n_estimators=500, max_depth=10, 
                min_samples_leaf=20, random_state=42, n_jobs=-1
            )
        elif learner_type == 'xgboost':
            try:
                from xgboost import XGBRegressor
                return XGBRegressor(
                    n_estimators=500, learning_rate=0.1, max_depth=5,
                    subsample=0.8, random_state=42, verbosity=0
                )
            except ImportError:
                print("    XGBoost not installed! Falling back to Random Forest")
                return RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
        elif learner_type == 'stacking':
            try:
                from sklearn.ensemble import StackingRegressor
                base_learners = [
                    ('lasso', LassoCV(cv=3, max_iter=10000, random_state=42, tol=1e-4)),
                    ('ridge', RidgeCV(cv=3, alphas=np.logspace(-3, 3, 5))),
                    ('rf', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
                ]
                return StackingRegressor(estimators=base_learners, final_estimator=LinearRegression(), cv=3)
            except ImportError:
                print("    Stacking failed! Falling back to Random Forest")
                return RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
        else:
            return LinearRegression()
    
    # For each treatment, we need a model to predict Y and a model to predict D_j
    ml_l = create_learner()
    ml_m = [create_learner() for _ in range(n_treatments)]
    
    return ml_l, ml_m, actual_name

# ============================================================
# 7. MULTI-TREATMENT DML IMPLEMENTATION
# ============================================================

def dml_multi_treatment(Y, D, X, ml_l, ml_m, n_folds=5, n_reps=5):
    """
    DML for multiple treatments.
    
    Model: Y = Σ θ_j * D_j + g₀(X) + ε
    
    Returns:
        theta_median: Median treatment effects for each treatment
        se_median: Median standard errors for each treatment
        theta_list: All estimates across repetitions
    """
    n = len(Y)
    n_treatments = D.shape[1]
    
    # Store results for each treatment
    theta_lists = [[] for _ in range(n_treatments)]#both of the features will have seperate theta
    se_lists = [[] for _ in range(n_treatments)]
    
    for rep in range(n_reps):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42+rep)
        
        # Residuals for all observations
        Y_resid_all = np.zeros(n)
        D_resid_all = np.zeros((n, n_treatments))
        
        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            Y_train, Y_test = Y[train_idx], Y[test_idx]
            D_train, D_test = D[train_idx], D[test_idx]
            
            # 1. Fit outcome model: Y ~ X
            ml_l.fit(X_train, Y_train)
            Y_pred = ml_l.predict(X_test)
            Y_resid = Y_test - Y_pred
            
            # 2. Fit treatment models: D_j ~ X for each treatment
            D_pred = np.zeros((len(test_idx), n_treatments))
            for j in range(n_treatments):
                ml_m[j].fit(X_train, D_train[:, j])
                D_pred[:, j] = ml_m[j].predict(X_test)
            
            D_resid = D_test - D_pred
            
            # Store residuals
            Y_resid_all[test_idx] = Y_resid
            D_resid_all[test_idx] = D_resid
        
        # Estimate theta using all residuals (DML2)
        # θ = (D_resid^T * D_resid)^{-1} * (D_resid^T * Y_resid)
        DTD = D_resid_all.T @ D_resid_all  # (n_treatments x n_treatments)
        DTY = D_resid_all.T @ Y_resid_all   # (n_treatments,)
        
        try:
            theta = np.linalg.solve(DTD, DTY)
        except np.linalg.LinAlgError:
            # If singular, use pseudo-inverse
            theta = np.linalg.pinv(DTD) @ DTY
        
        # Standard errors (Eicker-Huber-White)
        resid = Y_resid_all - D_resid_all @ theta
        sigma2 = np.mean(resid ** 2)
        var_theta = sigma2 * np.linalg.pinv(DTD)
        se_theta = np.sqrt(np.diag(var_theta))
        
        # Store
        for j in range(n_treatments):
            theta_lists[j].append(theta[j])
            se_lists[j].append(se_theta[j])
    
    # Median aggregation
    theta_median = np.array([np.median(theta_lists[j]) for j in range(n_treatments)])
    se_median = np.array([
        np.sqrt(np.median([se**2 + (t - theta_median[j])**2 
                          for se, t in zip(se_lists[j], theta_lists[j])]))
        for j in range(n_treatments)
    ])
    
    return theta_median, se_median, theta_lists, se_lists

# ============================================================
# 8. RUN DML
# ============================================================

print("\n" + "=" * 70)
print("RUNNING MULTI-TREATMENT DML ESTIMATION")
print("=" * 70)

# Get learners
ml_l, ml_m, actual_learner = get_learners(LEARNER, n_treatments=len(treatment_names))

print(f"📌 Learner: {actual_learner.upper()}")
print(f"📌 Number of treatments: {len(treatment_names)}")
for i, name in enumerate(treatment_names):
    print(f"   Treatment {i+1}: {name}")
print(f"📌 Number of folds: {N_FOLDS}")
print(f"📌 Number of repetitions: {N_REPETITIONS}")
print(f"📌 Observations: {len(df_clean):,}")
print(f"📌 Confounders: {X_full.shape[1]}")

print("\n🔄 Running multi-treatment DML...")
theta, se, theta_lists, se_lists = dml_multi_treatment(
    Y_np, D_np, X_np,  # <-- FIXED: Now using defined variables
    ml_l, ml_m,
    n_folds=N_FOLDS,
    n_reps=N_REPETITIONS
)

# ============================================================
# 9. RESULTS
# ============================================================

print("\n" + "=" * 70)
print("MULTI-TREATMENT DML RESULTS")
print("=" * 70)
print(f"\n📌 Learner: {actual_learner.upper()}")
print(f"📌 Outcome (Y): {Y_NAME}")
print(f"📌 Number of Treatments: {len(treatment_names)}")
print(f"📌 N_FOLDS: {N_FOLDS}")
print(f"📌 N_REPETITIONS: {N_REPETITIONS}")

print("\n" + "-" * 70)
print("TREATMENT EFFECT ESTIMATES")
print("-" * 70)

for j, name in enumerate(treatment_names):
    print(f"\n📊 TREATMENT {j+1}: {name}")
    print(f"   Point estimate: {theta[j]:.6f}")
    print(f"   Standard error: {se[j]:.6f}")
    print(f"   95% CI: [{theta[j] - 1.96*se[j]:.6f}, {theta[j] + 1.96*se[j]:.6f}]")
    
    z_stat = theta[j] / se[j]
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    print(f"   z-statistic: {z_stat:.3f}")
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
    
    if p_value < 0.05:
        print(f"   ✅ Statistically significant at 5% level")
    else:
        print(f"   ❌ NOT statistically significant at 5% level")
    
    # Stability check
    std_rep = np.std(theta_lists[j])
    if std_rep < abs(theta[j]) * 0.1:
        print(f"   ✅ Stable across repetitions (std: {std_rep:.6f})")
    else:
        print(f"   ⚠️ Varies across repetitions (std: {std_rep:.6f})")

print("\n" + "-" * 70)
print("REPETITION SUMMARY")
print("-" * 70)

for j, name in enumerate(treatment_names):
    print(f"\n   {name} across {N_REPETITIONS} repetitions:")
    for i, t in enumerate(theta_lists[j]):
        print(f"   Rep {i+1}: {t:.6f}")
    print(f"   Range: [{min(theta_lists[j]):.6f}, {max(theta_lists[j]):.6f}]")
    print(f"   Std dev: {np.std(theta_lists[j]):.6f}")

# ============================================================
# 10. INTERPRETATION
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)

if LOG_OUTCOME:
    print(f"\nSince you're using log(Outflows+1) as the outcome:")
    for j, name in enumerate(treatment_names):
        percent_change = (np.exp(theta[j]) - 1) * 100
        print(f"\n   {name}: A 1-unit increase is associated with a")
        print(f"   {percent_change:.2f}% change in displacement outflow")
        print(f"   (Controlling for all other treatments and confounders)")
else:
    for j, name in enumerate(treatment_names):
        print(f"\n   {name}: {theta[j]:.2f} unit change in displacement outflow")

print("\n" + "=" * 70)
print("KEY INSIGHTS")
print("=" * 70)

# Compare the two treatments
print("\n📊 Comparing the two treatments:")
if len(treatment_names) >= 2:
    print(f"   Fatalities (current): {theta[0]:.6f}")
    print(f"   Fatalities_Lag1: {theta[1]:.6f}")
    
    # Check if they have opposite signs
    if theta[0] * theta[1] < 0:
        print("   ⚠️ Treatments have opposite signs!")
        print("   This suggests displacement responds differently to current vs lagged fatalities")
    
    # Check if one is larger
    if abs(theta[0]) > abs(theta[1]):
        print(f"   Current fatalities effect is {abs(theta[0]/theta[1]):.1f}x larger than lagged effect")
    else:
        print(f"   Lagged fatalities effect is {abs(theta[1]/theta[0]):.1f}x larger than current effect")

print("\n" + "=" * 70)
print("DATA SUMMARY")
print("=" * 70)
print(f"\n   Period: {df_clean['date'].min()} to {df_clean['date'].max()}")
print(f"   Provinces: {df_clean['Province'].nunique()}")
print(f"   Observations: {len(df_clean):,}")
print(f"   Outcome mean: {df_clean[Y_NAME].mean():.4f}")

print("\n" + "=" * 70)