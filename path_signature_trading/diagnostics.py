import numpy as np
from .levy import rolling_levy_area

def shuffle_test(x: np.ndarray, y: np.ndarray, window: int,
                 n_shuffles: int = 500) -> dict:
    """
    Test whether rolling Lévy areas on real data differ from shuffled paths.

    What matters is directional consistency. Real lead-lag produces persistently
    signed areas, while shuffled areas average to zero.

    We test |mean(area)| (directional signal) not mean(|area|) (magnitude).
    """
    real_areas = rolling_levy_area(x, y, window)
    real_areas_clean = real_areas[~np.isnan(real_areas)]
    real_mean_signed = np.abs(np.mean(real_areas_clean))  # directional consistency
    real_autocorr = np.corrcoef(real_areas_clean[:-1], real_areas_clean[1:])[0, 1]

    shuffle_means = []
    shuffle_autocorrs = []
    for _ in range(n_shuffles):
        rx = np.diff(x)
        ry = np.diff(y)
        np.random.shuffle(rx)
        np.random.shuffle(ry)
        x_shuf = np.concatenate([[x[0]], x[0] + np.cumsum(rx)])
        y_shuf = np.concatenate([[y[0]], y[0] + np.cumsum(ry)])
        shuf_areas = rolling_levy_area(x_shuf, y_shuf, window)
        shuf_clean = shuf_areas[~np.isnan(shuf_areas)]
        shuffle_means.append(np.abs(np.mean(shuf_clean)))
        if len(shuf_clean) > 1:
            shuffle_autocorrs.append(np.corrcoef(shuf_clean[:-1], shuf_clean[1:])[0, 1])

    shuffle_means = np.array(shuffle_means)
    p_value_direction = np.mean(shuffle_means >= real_mean_signed)
    p_value_autocorr = np.mean(np.array(shuffle_autocorrs) >= real_autocorr) if shuffle_autocorrs else 1.0

    return {
        "real_mean_signed_area": real_mean_signed,
        "real_autocorr": real_autocorr,
        "shuffle_mean_signed_area": np.mean(shuffle_means),
        "p_value_direction": p_value_direction,
        "p_value_autocorr": p_value_autocorr,
        "significant": p_value_direction < 0.05 or p_value_autocorr < 0.05,
    }
