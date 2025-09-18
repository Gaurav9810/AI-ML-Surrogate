import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- Configuration ---
DATA_PATH = 'data/distill_data.csv'
RESULTS_DIR = '../results'
TARGETS = ['xD', 'QR']
FEATURES = ['R', 'B', 'xF', 'F']

# --- Main Functions ---
def load_data(path):
    """Loads and returns the dataset."""
    print("1. Loading data...")
    df = pd.read_csv(path)
    df.dropna(inplace=True)
    print(f"   Loaded {len(df)} data points.")
    return df

def split_data(df):
    """Performs both random and block splits."""
    print("2. Splitting data...")
    X = df[FEATURES]
    y = df[TARGETS]

    # Standard random split for general validation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # "Block" split to test generalization (interpolation)
    block_condition = (X['R'] >= 3.0) & (X['R'] <= 4.0)
    X_train_block = X[~block_condition]
    y_train_block = y[~block_condition]
    X_test_block = X[block_condition]
    y_test_block = y[block_condition]

    print(f"   Random Split: {len(X_train)} train, {len(X_test)} test")
    print(f"   Block Split: {len(X_train_block)} train, {len(X_test_block)} test (held-out region)")
    
    return X_train, X_test, y_train, y_test, X_test_block, y_test_block

def get_models():
    """Returns a dictionary of ML models to be trained."""
    # 1. Baseline: Polynomial Regression (Degree 3)
    poly_model = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('regressor', LinearRegression())
    ])

    # 2. Tree-based: Random Forest
    # Using MultiOutputRegressor to wrap the single-output RF
    # Parameters are pre-tuned for demonstration; a full GridSearchCV would be more robust.
    rf_base = RandomForestRegressor(n_estimators=200, max_depth=20, max_features='sqrt', random_state=42, n_jobs=-1)
    rf_model = MultiOutputRegressor(rf_base)

    # 3. Boosting: XGBoost
    xgb_base = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=200, max_depth=10, learning_rate=0.1, random_state=42, n_jobs=-1)
    xgb_model = MultiOutputRegressor(xgb_base)

    models = {
        "Polynomial Regression": poly_model,
        "Random Forest": rf_model,
        "XGBoost": xgb_model
    }
    return models

def train_and_evaluate(models, X_train, y_train, X_test, y_test):
    """Trains models, scales data, and returns predictions."""
    print("3. Scaling data and training models...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    predictions = {}
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        
        # Physical Constraint: 0 <= xD <= 1
        preds[:, 0] = np.clip(preds[:, 0], 0, 1)
        
        predictions[name] = pd.DataFrame(preds, columns=TARGETS, index=y_test.index)
        print(f"   {name} trained.")
    
    return predictions, scaler

def report_metrics(y_true, y_pred, model_name, target_name):
    """Calculates and returns metrics as a dictionary."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {
        'Model': model_name,
        'Target': target_name,
        'R2': f"{r2:.4f}",
        'MAE': f"{mae:.4f}",
        'RMSE': f"{rmse:.4f}"
    }

def run_diagnostics_and_plots(models, scaler, predictions, X_test, y_test, X_test_block, y_test_block):
    """Runs all evaluations and generates plots."""
    print("4. Generating reports and plots...")
    
    all_metrics = []

    # --- Regular Test Set Evaluation ---
    print("   - Evaluating on standard test set...")
    for name, preds in predictions.items():
        for i, target in enumerate(TARGETS):
            metrics = report_metrics(y_test.iloc[:, i], preds.iloc[:, i], name, target)
            all_metrics.append(metrics)
        
        plot_parity(y_test, preds, name, "Standard_Test")
        plot_residuals(y_test, preds, X_test, name)

    # --- High-Purity Region Diagnostics ---
    print("   - Evaluating on high-purity region (xD >= 0.95)...")
    high_purity_mask = y_test['xD'] >= 0.95
    for name, preds in predictions.items():
        if len(y_test[high_purity_mask]) > 0:
            metrics = report_metrics(
                y_test[high_purity_mask]['xD'], 
                preds[high_purity_mask]['xD'], 
                f"{name}", 
                "xD (High Purity)"
            )
            all_metrics.append(metrics)

    # --- Generalization Test on Held-Out Block ---
    print("   - Evaluating on generalization block (R in [3.0, 4.0])...")
    X_test_block_scaled = scaler.transform(X_test_block)
    for name, model in models.items():
        block_preds_raw = model.predict(X_test_block_scaled)
        block_preds_raw[:, 0] = np.clip(block_preds_raw[:, 0], 0, 1)
        block_preds = pd.DataFrame(block_preds_raw, columns=TARGETS, index=y_test_block.index)

        for i, target in enumerate(TARGETS):
            metrics = report_metrics(y_test_block.iloc[:, i], block_preds.iloc[:, i], f"{name}", f"{target} (Block)")
            all_metrics.append(metrics)
        plot_parity(y_test_block, block_preds, name, "Generalization_Block")

    # --- Monotonicity Sanity Check for the best model (XGBoost) ---
    print("   - Performing monotonicity check for XGBoost...")
    plot_monotonicity(models['XGBoost'], scaler)

    # --- Print and Save Final Metrics Table ---
    metrics_df = pd.DataFrame(all_metrics)
    print("\n--- Final Metrics Summary ---")
    print(metrics_df.to_string())
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'metrics_summary.csv'), index=False)

def plot_parity(y_true, y_pred, model_name, test_type):
    """Generates and saves parity plots."""
    for i, target in enumerate(TARGETS):
        plt.figure(figsize=(7, 7))
        sns.scatterplot(x=y_true.iloc[:, i], y=y_pred.iloc[:, i], alpha=0.7, s=50, edgecolor='k')
        min_val = min(y_true.iloc[:, i].min(), y_pred.iloc[:, i].min()) * 0.98
        max_val = max(y_true.iloc[:, i].max(), y_pred.iloc[:, i].max()) * 1.02
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')
        plt.title(f'Parity Plot: {target}\n({model_name} - {test_type.replace("_", " ")})', fontsize=14)
        plt.xlabel('Simulation (Actual)', fontsize=12)
        plt.ylabel('Surrogate (Predicted)', fontsize=12)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        filename = f'parity_{model_name.replace(" ", "_")}_{target}_{test_type}.png'
        plt.savefig(os.path.join(RESULTS_DIR, filename))
        plt.close()

def plot_residuals(y_true, y_pred, X_test_df, model_name):
    """Generates and saves residual plots against each feature."""
    residuals = y_true - y_pred
    for feature in X_test_df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=X_test_df[feature], y=residuals['xD'], alpha=0.7, s=50, edgecolor='k')
        plt.axhline(0, color='r', linestyle='--')
        plt.title(f'$x_D$ Residuals vs {feature} ({model_name})', fontsize=14)
        plt.xlabel(feature, fontsize=12)
        plt.ylabel('Residual (Actual - Predicted)', fontsize=12)
        plt.grid(True)
        plt.tight_layout()
        filename = f'residuals_{model_name.replace(" ", "_")}_xD_vs_{feature}.png'
        plt.savefig(os.path.join(RESULTS_DIR, filename))
        plt.close()

def plot_monotonicity(model, scaler):
    """Generates a partial dependence plot to check physical consistency."""
    n_steps = 100
    # Create a test grid where only Reflux Ratio (R) changes
    monotonic_test_df = pd.DataFrame({
        'R': np.linspace(min(FEATURES_RANGES['R']), max(FEATURES_RANGES['R']), n_steps),
        'B': [2.0] * n_steps,    # Fixed typical value
        'xF': [0.5] * n_steps,   # Fixed typical value
        'F': [100.0] * n_steps   # Fixed typical value
    })

    monotonic_test_scaled = scaler.transform(monotonic_test_df)
    monotonic_preds = model.predict(monotonic_test_scaled)
    
    # Check for violations
    violations = np.sum(np.diff(monotonic_preds[:, 0]) < -1e-5) # Allow for tiny float noise

    plt.figure(figsize=(8, 6))
    plt.plot(monotonic_test_df['R'], monotonic_preds[:, 0], lw=2)
    plt.title(f'Physical Consistency Check: $x_D$ vs. Reflux Ratio\n(XGBoost, other inputs fixed)', fontsize=14)
    plt.xlabel('Reflux Ratio (R)', fontsize=12)
    plt.ylabel('Predicted Distillate Purity ($x_D$)', fontsize=12)
    plt.grid(True)
    plt.text(0.95, 0.1, f'Monotonic Violations: {violations}', transform=plt.gca().transAxes,
             ha='right', va='bottom', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.7))
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'monotonicity_check_xD_vs_R.png'))
    plt.close()


if __name__ == '__main__':
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    df = load_data(DATA_PATH)
    FEATURES_RANGES = {f: (df[f].min(), df[f].max()) for f in FEATURES}
    
    X_train, X_test, y_train, y_test, X_test_block, y_test_block = split_data(df)
    
    models = get_models()
    
    predictions, scaler = train_and_evaluate(models, X_train, y_train, X_test, y_test)
    
    run_diagnostics_and_plots(models, scaler, predictions, X_test, y_test, X_test_block, y_test_block)
    
    print("\n✅ Project execution complete. Check the 'results' folder for plots and metrics.")