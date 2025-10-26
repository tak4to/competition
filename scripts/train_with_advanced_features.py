"""
Training script using advanced feature engineering.

This script demonstrates how to use the advanced feature engineering module
to improve model performance.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
import optuna
from src.feature_engineering import create_advanced_features, AdvancedFeatureEngineer


def load_data(data_dir: str = './data'):
    """Load train and test data."""
    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    return train_df, test_df


def objective(trial, X_train, y_train, X_valid, y_valid):
    """Optuna objective function for hyperparameter tuning."""
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 200),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "n_estimators": 1000,
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
        "random_state": 42,
    }

    model = lgb.LGBMRegressor(**params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    preds = model.predict(X_valid)
    rmse = mean_squared_error(y_valid, preds, squared=False)
    return rmse


def train_model(X_train, y_train, X_valid, y_valid, n_trials: int = 50):
    """Train model with hyperparameter optimization."""
    print(f"\nStarting hyperparameter optimization ({n_trials} trials)...")

    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_valid, y_valid),
        n_trials=n_trials,
        show_progress_bar=True
    )

    print(f"\nBest RMSE: {study.best_value:.6f}")
    print(f"Best params: {study.best_params}")

    # Train final model with best params
    best_params = study.best_params.copy()
    best_params.update({
        "n_estimators": 1000,
        "objective": "regression",
        "metric": "rmse",
        "random_state": 42,
    })

    final_model = lgb.LGBMRegressor(**best_params)
    final_model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    return final_model, study


def analyze_features(model, feature_names, top_n: int = 20):
    """Analyze feature importance."""
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\nTop {top_n} Important Features:")
    print(importance_df.head(top_n))

    return importance_df


def main():
    """Main training pipeline."""
    print("="*80)
    print("Training with Advanced Feature Engineering")
    print("="*80)

    # Load data
    print("\nLoading data...")
    train_df, test_df = load_data()
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")

    # Create advanced features
    print("\n" + "="*80)
    print("Creating Advanced Features")
    print("="*80)

    X_train, y_train, X_test = create_advanced_features(
        train_df,
        test_df,
        target_col='market_forward_excess_returns'
    )

    print(f"\nFeature engineering complete!")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"Number of features created: {X_train.shape[1]}")

    # Split train/validation
    print("\nSplitting train/validation sets...")
    X_train_split, X_valid, y_train_split, y_valid = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    print(f"Train set: {X_train_split.shape}")
    print(f"Valid set: {X_valid.shape}")

    # Train model
    print("\n" + "="*80)
    print("Model Training")
    print("="*80)

    model, study = train_model(X_train_split, y_train_split, X_valid, y_valid, n_trials=50)

    # Validate
    preds = model.predict(X_valid)
    rmse = mean_squared_error(y_valid, preds, squared=False)
    print(f"\nFinal Validation RMSE: {rmse:.6f}")

    # Feature importance analysis
    print("\n" + "="*80)
    print("Feature Importance Analysis")
    print("="*80)

    importance_df = analyze_features(model, X_train.columns, top_n=30)

    # Save feature importance
    importance_df.to_csv('./feature_importance.csv', index=False)
    print("\nFeature importance saved to: feature_importance.csv")

    # Generate predictions on test set
    print("\n" + "="*80)
    print("Generating Test Predictions")
    print("="*80)

    test_preds = model.predict(X_test)
    print(f"Test predictions generated: {len(test_preds)} samples")
    print(f"Prediction stats: mean={test_preds.mean():.6f}, std={test_preds.std():.6f}")

    # Save predictions
    submission_df = pd.DataFrame({
        'date_id': test_df['date_id'],
        'prediction': test_preds
    })
    submission_df.to_csv('./predictions.csv', index=False)
    print("Predictions saved to: predictions.csv")

    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)

    return model, importance_df


if __name__ == "__main__":
    model, importance_df = main()
