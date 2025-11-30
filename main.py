import os
import joblib
from data_load import load_data
from features import build_features_from_raw
from model_mlp import get_feature_columns, build_pipeline, time_series_grid_search, evaluate_model, train_baselines
from evaluate import save_series_plot, save_residuals_plot, print_metrics

def temporal_train_test_split(df, train_frac=0.7, val_frac=0.15):
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = df.iloc[:n_train].reset_index(drop=True)
    val = df.iloc[n_train:n_train+n_val].reset_index(drop=True)
    test = df.iloc[n_train+n_val:].reset_index(drop=True)
    return train, val, test

def main():
    print("Loading data...")
    df = load_data()
    df_feats = build_features_from_raw(df)
    print(f"Features built: {df_feats.shape[0]} rows, {df_feats.shape[1]} columns")

    train_df, val_df, test_df = temporal_train_test_split(df_feats)
    print(f"Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")

    # Features
    num_cols, cat_cols = get_feature_columns(train_df)
    feature_cols = num_cols + cat_cols
    X_train, y_train = train_df[feature_cols], train_df['target']
    X_test, y_test = test_df[feature_cols], test_df['target']

    # Baselines
    print("Evaluating baselines...")
    baselines = train_baselines(train_df, test_df)
    for name, metrics in baselines.items():
        print(f"Baseline {name}: MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}")

    # Model training
    print("Starting grid search...")
    gs = time_series_grid_search(X_train, y_train, num_cols, cat_cols)
    print("Best params:", gs.best_params_)
    best_model = gs.best_estimator_

    best_model.fit(X_train, y_train)

    # Evaluate
    eval_res = evaluate_model(best_model, X_test, y_test)
    print("Test metrics (MLP):")
    print(f"MAE={eval_res['MAE']:.3f}, RMSE={eval_res['RMSE']:.3f}, R2={eval_res['R2']:.3f}")

    # Ensure directories exist
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    # Save model
    joblib.dump(best_model, 'data/processed/best_mlp.joblib')
    print("Saved model to data/processed/best_mlp.joblib")

    # Save plots
    dates_test = test_df['date'].values
    preds = eval_res['preds']
    save_series_plot(dates_test, y_test.values, preds, out_path='figures/pred_vs_actual.png')
    save_residuals_plot(preds, y_test.values, out_path='figures/residuals_hist.png')

    # Print detailed metrics
    print("Detailed test metrics:")
    print_metrics(y_test, preds)

if __name__ == '__main__':
    main()
