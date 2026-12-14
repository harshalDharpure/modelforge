"""Evaluation of a scalar linear model."""

def mean_squared_error(points, weight, bias):
    if not points:
        raise ValueError('At least one data point is required')
    return sum((weight * x + bias - y) ** 2 for x, y in points) / len(points)
