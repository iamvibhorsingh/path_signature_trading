import numpy as np

def levy_area(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute signed Lévy area between two price paths.
    Nonzero area means the paths trace a loop — one asset leads the other.
    """
    dx = np.diff(x)
    dy = np.diff(y)
    return 0.5 * np.sum(x[:-1] * dy - y[:-1] * dx)


def rolling_levy_area(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """Compute Lévy area on rolling windows. Returns array aligned to end of window."""
    n = len(x)
    areas = np.full(n, np.nan)
    for i in range(window, n + 1):
        # Normalize paths to [0,1] within window to make areas comparable
        x_win = x[i - window:i]
        y_win = y[i - window:i]
        x_norm = (x_win - x_win[0]) / (x_win.std() + 1e-12)
        y_norm = (y_win - y_win[0]) / (y_win.std() + 1e-12)
        areas[i - 1] = levy_area(x_norm, y_norm)
    return areas
