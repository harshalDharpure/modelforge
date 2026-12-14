"""Batch gradient descent for a one-feature linear model."""

def train(points, *, steps=500, learning_rate=0.05):
    if not points:
        raise ValueError('At least one data point is required')
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError('steps must be a non-negative integer')
    if not 0 < learning_rate <= 1:
        raise ValueError('learning_rate must be greater than zero and at most one')
    weight, bias = 0.0, 0.0
    for _ in range(steps):
        dw = sum(2 * (weight * x + bias - y) * x for x, y in points) / len(points)
        db = sum(2 * (weight * x + bias - y) for x, y in points) / len(points)
        weight -= learning_rate * dw
        bias -= learning_rate * db
    return weight, bias
