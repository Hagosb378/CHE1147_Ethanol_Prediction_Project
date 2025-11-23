import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


#   MODEL EVALUATION


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model using RMSE, MAE, and R2 metrics.
    Assumes the model has already been fitted.
    Returns a dictionary with metric names and values.
    """
    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }


#   PLOTTING UTILITIES

def plot_predicted_vs_actual(y_test, y_pred, title="Predicted vs Actual", save_path=None):
    """
    Plot predicted vs actual values for regression models.
    """
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             'r--', linewidth=2)

    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_residuals(y_test, y_pred, title="Residual Plot", save_path=None):
    """
    Plot residuals (actual - predicted) to assess model fit.
    """
    residuals = y_test - y_pred

    plt.figure(figsize=(7, 5))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, color='red', linestyle='--')

    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title(title)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()



#   FIGURE SAVING UTILITY

def save_figure(path):
    """
    Convenience wrapper to save the current Matplotlib figure.
    """
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {path}")


#   OPTIONAL SHAP PLOTS


def plot_shap_summary(shap_values, features, save_path=None):
    """
    Create a SHAP summary plot for feature importance.
    """
    import shap  # Imported here to avoid dependency issues

    shap.summary_plot(shap_values, features, show=False)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
