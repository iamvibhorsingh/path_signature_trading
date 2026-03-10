import numpy as np
from typing import Tuple

def levy_density_stieltjes(areas: np.ndarray, grid_points: int = 200,
                            max_moment_order: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Recover Lévy area density nonparametrically via Cauchy-Stieltjes inversion.
    Truncation order is capped based on sample size to avoid moment estimation noise.
    """
    areas = areas[~np.isnan(areas)]
    n_obs = len(areas)

    # Truncation heuristic: sqrt(n_obs) or max_moment_order, whichever is smaller
    safe_order = min(max_moment_order, int(np.sqrt(n_obs)))

    # Compute moments
    moments = np.array([np.mean(areas ** k) for k in range(safe_order + 1)])

    # Grid for density recovery
    a_min, a_max = np.percentile(areas, 1), np.percentile(areas, 99)
    grid = np.linspace(a_min, a_max, grid_points)
    epsilon = (a_max - a_min) / grid_points  # smoothing bandwidth

    density = np.zeros(grid_points)
    for i, c in enumerate(grid):
        z = complex(c, epsilon)
        G = sum(moments[k] / z ** (k + 1) for k in range(safe_order + 1))
        density[i] = -G.imag / np.pi

    # Clip numerical artifacts and normalize
    density = np.maximum(density, 0)
    if density.sum() > 0:
        density /= np.trapezoid(density, grid)

    return grid, density
