from training.dataset import sample_points
from training.linear import train
from training.metrics import mean_squared_error

def run(choice):
    if choice not in ("baseline", "trained"): raise ValueError("Unknown scenario")
    data = sample_points()
    w, b = 0.0, 0.0
    if choice == "trained":
        w, b = train(data)
    mse = mean_squared_error(data, w, b)
    return {"dataset": "four synthetic points; training error only", "weight": round(w,4), "bias": round(b,4), "training_mse": round(mse,6), "prediction_at_4": round(w*4+b,4)}
