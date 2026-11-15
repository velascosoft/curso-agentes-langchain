import numpy as np

def exponential_moving_average(
    values,
    alpha=0.3
):
    values = np.asarray(values, dtype=np.float64)

    smoothed = np.empty_like(values)

    smoothed[0] = values[0]

    for i in range(1, len(values)):
        smoothed[i] = (
            alpha * values[i]
            + (1 - alpha) * smoothed[i - 1]
        )

    return smoothed