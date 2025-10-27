import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

def pca_whiten(X, n_components=None, eps=1e-10):
    """
    Perform PCA whitening on input data X.
    
    Parameters:
        X (ndarray): shape (n_samples, n_features)
        n_components (int): number of components to keep (default: all)
        eps (float): small constant to prevent division by zero
        
    Returns:
        X_white (ndarray): whitened data, shape (n_samples, n_components)
        components (ndarray): principal directions (columns), shape (n_features, n_components)
        explained_variance (ndarray): eigenvalues of kept components
    """
    # Center the data
    X_centered = X - np.mean(X, axis=0)
    
    # Covariance matrix
    cov = np.cov(X_centered, rowvar=False)

    # Eigen-decomposition (covariance is symmetric)
    eigvals, eigvecs = np.linalg.eigh(cov)

    # Sort by descending eigenvalue
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Select number of components
    if n_components is not None:
        eigvals = eigvals[:n_components]
        eigvecs = eigvecs[:, :n_components]

    # Whitening
    D_inv_sqrt = np.diag(1.0 / np.sqrt(eigvals + eps))
    X_white = X_centered @ eigvecs @ D_inv_sqrt

    return X_white, eigvecs, eigvals


def fill_nans_linear(x):
    """
    Linearly interpolate NaNs in a 1D NumPy array using nearest non-NaN values.
    """
    x = np.array(x, dtype=float)  # Ensure float type for NaN support
    nans = np.isnan(x)
    not_nans = ~nans

    if np.all(not_nans):
        return x  # No NaNs to fill

    indices = np.arange(len(x))
    return np.interp(indices, indices[not_nans], x[not_nans])

def keep_first_true_only(mask):
    """
    Given a boolean array, keep only the first True in each consecutive block.
    """
    mask = np.asarray(mask, dtype=bool)
    result = np.zeros_like(mask)
    result[1:] = mask[1:] & ~mask[:-1]  # keep only where it switches from False to True
    result[0] = mask[0]  # preserve first element if True
    return result

##Zscore
def detect_anomalies_zscore_np(series, window=7, threshold=3):
    series = np.array(series, dtype=float)
    mask = np.zeros(len(series), dtype=bool)

    for i in range(window, len(series)):
        window_values = series[i - window: i]
        
        # Calculate mean and std by hand
        mu = np.mean(window_values)
        variance = np.mean((window_values - mu) ** 2) 
        sigma = variance ** 0.5

        if sigma > 0:
            z = (series[i] - mu) / sigma
            if abs(z) > threshold:
                mask[i] = True
    
    return keep_first_true_only(mask)


##Forest
from sklearn.ensemble import IsolationForest
def detect_anomalies_isoforest_np(series, contamination=0.1):
    series = np.array(series).reshape(-1, 1)
    model = IsolationForest(contamination=contamination, random_state=0)
    return model.fit_predict(series) == -1


##Prophet
from prophet import Prophet
def detect_anomalies_prophet(dates, values, threshold=3.0):
    df = pd.DataFrame({'ds': pd.to_datetime(dates), 'y': values})
    m = Prophet()
    m.fit(df)
    future = m.make_future_dataframe(periods=0)
    forecast = m.predict(future)
    residuals = df['y'] - forecast['yhat']
    return (np.abs(residuals) > threshold * residuals.std()).to_numpy()
detect_anomalies_prophet_use = lambda series: detect_anomalies_prophet(mean_day,series)

def detect_anomalies_linreg_np(series, window=7, threshold=3.0, leverage_adjust=True, min_points=3):
    """
    Rolling OLS on the previous `window` points to predict the next point.
    Flags an anomaly when |actual - predicted| > threshold * sigma_pred,
    where sigma_pred uses residual std from the window and (optionally) a leverage adjustment.

    Parameters
    ----------
    series : array-like
        1D sequence of values.
    window : int
        Number of past points to fit on.
    threshold : float
        Number of stds for the anomaly cutoff.
    leverage_adjust : bool
        If True, uses sigma * sqrt(1 + h_next) where h_next is leverage of the next x.
    min_points : int
        Minimum points required to fit (>= 2 needed for slope+intercept).

    Returns
    -------
    mask : np.ndarray of bool
        True where an anomaly is detected (only the first in a cluster kept if you wrap with keep_first_true_only).
    """
    y = np.asarray(series, dtype=float)
    n = len(y)
    mask = np.zeros(n, dtype=bool)

    # Pre-build the time regressor for speed (t = 0..window-1 each step)
    t_full = np.arange(window, dtype=float)
    X_base = np.column_stack([np.ones(window), t_full])  # [1, t]

    for i in range(window, n):
        w = y[i - window:i]

        # Handle NaNs: keep only finite points
        finite = np.isfinite(w)
        if finite.sum() < max(min_points, 2):
            continue

        yi = w[finite]
        ti = t_full[finite]
        Xi = np.column_stack([np.ones(len(ti)), ti])

        # OLS fit: beta = (X^T X)^(-1) X^T y  (use lstsq for stability)
        beta, _, _, _ = np.linalg.lstsq(Xi, yi, rcond=None)

        # In-sample residuals to estimate noise
        y_hat_in = Xi @ beta
        resid = yi - y_hat_in
        dof = max(len(yi) - 2, 1)  # intercept + slope => 2 params
        sigma = np.sqrt((resid @ resid) / dof)

        # Predict the next point (t_next = window)
        x0 = np.array([1.0, float(window)])

        # Optional leverage-adjusted predictive std: sigma * sqrt(1 + x0^T (X^T X)^(-1) x0)
        if leverage_adjust and len(yi) >= 2:
            XtX = Xi.T @ Xi
            try:
                XtX_inv = np.linalg.inv(XtX)
            except np.linalg.LinAlgError:
                # Fallback if nearly singular: use pseudo-inverse
                XtX_inv = np.linalg.pinv(XtX)
            h_next = float(x0 @ XtX_inv @ x0)
            sigma_pred = sigma * np.sqrt(1.0 + h_next)
        else:
            sigma_pred = sigma

        # If sigma_pred is effectively zero, skip flagging to avoid false spikes
        if not np.isfinite(sigma_pred) or sigma_pred <= 1e-12:
            continue

        y_pred = float(x0 @ beta)
        err = y[i] - y_pred

        if np.isfinite(y[i]) and abs(err) > threshold * sigma_pred:
            mask[i] = True

    return keep_first_true_only(mask)


#plotting
def plot_anomalies(series, method, ylabel, mean_day, ref_date = pd.Timestamp('2020-01-01'), ax=plt,*args,**kwargs):
    anomalies = method(series,*args,**kwargs)
    dates = ref_date + pd.to_timedelta(mean_day, unit='D')
    ax.plot(dates,series)
    ax.scatter(dates[anomalies],series[anomalies],color='r')
    ax.set_ylabel(ylabel)
    ax.set_xlabel('Day')
    
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
