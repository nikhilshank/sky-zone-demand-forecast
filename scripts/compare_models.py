"""Replay the year with other models on holidays and breaks. Takes a few minutes."""

import warnings

import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from skyzone.evaluate import backtest, improvement
from skyzone.model import MODEL_SETTINGS

boosting = HistGradientBoostingRegressor(**MODEL_SETTINGS)
forest = RandomForestRegressor(200, min_samples_leaf=3, random_state=42, n_jobs=-1)
ridge = make_pipeline(StandardScaler(), RidgeCV([1, 10, 100]))
kernel = ConstantKernel(1.0) * RBF(3.0) + WhiteKernel(1.0)

MODELS = {
    "Gradient boosting (used here)": boosting,
    "Ridge regression": ridge,
    "Random forest": forest,
    "Extra trees": ExtraTreesRegressor(200, min_samples_leaf=3, random_state=42, n_jobs=-1),
    "Neural network": make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42),
    ),
    "Gaussian process": make_pipeline(
        StandardScaler(), GaussianProcessRegressor(kernel, normalize_y=True)
    ),
    "Ensemble of three": VotingRegressor(
        [("boosting", boosting), ("forest", forest), ("ridge", ridge)]
    ),
}

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    history = pd.read_csv("data/daily_attendance.csv", parse_dates=["date"])
    for name, model in MODELS.items():
        print(f"{name:32}{improvement(backtest(history, regressor=model)):5.1f}%", flush=True)
