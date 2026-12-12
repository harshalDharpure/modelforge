def run(choice):
    if choice not in ("baseline", "trained"): raise ValueError("Unknown scenario")
    data = [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0), (3.0, 7.0)]
    w, b = 0.0, 0.0
    if choice == "trained":
        for _ in range(500):
            dw = sum(2 * (w*x+b-y)*x for x,y in data)/len(data)
            db = sum(2 * (w*x+b-y) for x,y in data)/len(data)
            w -= 0.05*dw; b -= 0.05*db
    mse = sum((w*x+b-y)**2 for x,y in data)/len(data)
    return {"dataset": "four synthetic points; training error only", "weight": round(w,4), "bias": round(b,4), "training_mse": round(mse,6), "prediction_at_4": round(w*4+b,4)}
