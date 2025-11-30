import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def save_series_plot(dates, y_true, y_pred, out_path="figures/pred_vs_actual.png"):
    plt.figure(figsize=(12,5))
    plt.plot(dates, y_true, label="Actual")
    plt.plot(dates, y_pred, label="Predicted")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.title("Predicted vs Actual Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def save_residuals_plot(y_pred, y_true, out_path="figures/residuals_hist.png"):
    residuals = y_true - y_pred
    plt.figure(figsize=(6,4))
    plt.hist(residuals, bins=20)
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def print_metrics(y_true, y_pred):
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R2:", r2_score(y_true, y_pred))
