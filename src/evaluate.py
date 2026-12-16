import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
def score_model (y_true, y_pred):
    """Return RMSE, MAE and R² as a dictionary."""
    return{
        "RMSE" : round(float(np.sqrt(mean_squared_error(y_true, y_pred))),3),
        "MAE" : round(float(mean_absolute_error(y_true, y_pred)), 3),
        "R2" : round(float(r2_score(y_true, y_pred)),3),
    }
def print_scores(name, y_true, y_pred):
    """Print the three scores neatly and also return them."""
    s = score_model(y_true, y_pred)
    print(name)
    print(" RMSE: ", s["RMSE"])
    print(" MAE: ", s["MAE"])
    print(" R²: ", s["R2"])
    return s

def plot_actual_vs_predicted(y_true, y_pred, save_path = None, show = False):
    """Scatter plot of real vs predicted values. A perfect model puts every dot on the dashed line."""
    plt.figure(figsize = (6,6))
    plt.scatter(y_true, y_pred, alpha = 0.4, s = 12)
    limits = [0, 100]
    plt.plot(limits, limits, linestyle = "--")
    plt.xlim(limits)
    plt.ylim(limits)
    plt.xlabel("Actual AI Growth Index")
    plt.ylabel("Predicted AI Growth Index")
    plt.title("Actual vs Predicted (test years)")
    if save_path is not None:
        plt.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    plt.close()