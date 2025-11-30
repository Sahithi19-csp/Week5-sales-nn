import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.impute import SimpleImputer

# -----------------------------
# Helper: compute RMSE
# -----------------------------
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# -----------------------------
# Feature column helper
# -----------------------------
def get_feature_columns(df, target="target"):
    feature_cols = df.drop(columns=[target]).columns
    num_cols = df[feature_cols].select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns
    return list(num_cols), list(cat_cols)

# -----------------------------
# Build pipeline
# -----------------------------
def build_pipeline(num_cols, cat_cols, model):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]), num_cols),

            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), cat_cols)
        ]
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    return pipeline

# -----------------------------
# Time-series aware grid search
# -----------------------------
def time_series_grid_search(X_train, y_train, num_cols, cat_cols):
    base_model = MLPRegressor(random_state=42, max_iter=500, early_stopping=True)

    pipe = build_pipeline(num_cols, cat_cols, base_model)

    param_grid = {
        "model__hidden_layer_sizes": [(32,), (64,), (64, 32)],
        "model__alpha": [0.0001, 0.001, 0.01],
        "model__learning_rate_init": [0.001, 0.01]
    }

    tscv = TimeSeriesSplit(n_splits=3)

    grid = GridSearchCV(pipe, param_grid, cv=tscv, scoring="neg_mean_squared_error", n_jobs=-1)
    grid.fit(X_train, y_train)

    return grid

# -----------------------------
# Model evaluation
# -----------------------------
def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": rmse(y_test, preds),
        "R2": r2_score(y_test, preds),
        "preds": preds
    }

# -----------------------------
# Baseline models
# -----------------------------
def train_baselines(train_df, test_df):
    target = "target"
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Naive baseline: predict last observed value
    naive_pred = np.full(len(y_test), y_train.iloc[-1])

    # Ridge baseline
    num_cols, cat_cols = get_feature_columns(train_df)
    ridge = Ridge(alpha=1.0)
    ridge_pipe = build_pipeline(num_cols, cat_cols, ridge)
    ridge_pipe.fit(X_train, y_train)
    ridge_pred = ridge_pipe.predict(X_test)

    baselines = {
        "naive": {"MAE": mean_absolute_error(y_test, naive_pred), "RMSE": rmse(y_test, naive_pred)},
        "ridge": {"MAE": mean_absolute_error(y_test, ridge_pred), "RMSE": rmse(y_test, ridge_pred)}
    }

    return baselines
