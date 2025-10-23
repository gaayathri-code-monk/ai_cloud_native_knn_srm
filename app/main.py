from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.responses import JSONResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from joblib import load
import numpy as np
from .schemas import IrisRequest, IrisResponse, DiabetesRequest, DiabetesResponse

app = FastAPI(title="Cloud-Native KNN Service", version="1.1.0")

# Static and templates
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

def _safe_load(path):
    try:
        return load(path)
    except Exception:
        return None

IRIS_MODEL = _safe_load('app/models/iris_knn.joblib')
DIABETES_MODEL = _safe_load('app/models/diabetes_knn.joblib')
IRIS_TARGET_NAMES = ['setosa', 'versicolor', 'virginica']

@app.get("/", tags=["meta"])
def root():
    return {
        "service": "Cloud-Native KNN",
        "endpoints": ["/predict/iris (POST)", "/predict/diabetes (POST)", "/metrics (GET)", "/ui (GET)", "/docs"]
    }

@app.get("/ui", response_class=HTMLResponse, tags=["ui"])
def ui(request: Request):
    return templates.TemplateResponse("ui.html", {"request": request})

@app.post("/ui/iris", response_class=HTMLResponse, tags=["ui"])
def ui_iris(request: Request,
            sepal_length: float = Form(...),
            sepal_width: float = Form(...),
            petal_length: float = Form(...),
            petal_width: float = Form(...)):
    if IRIS_MODEL is None:
        raise HTTPException(status_code=503, detail="Iris model not found. Run training first.")
    x = np.array([sepal_length, sepal_width, petal_length, petal_width], dtype=float)
    proba = IRIS_MODEL.predict_proba([x])[0].tolist()
    pred = int(np.argmax(proba))
    payload = {
        "predicted_class": pred,
        "class_name": IRIS_TARGET_NAMES[pred],
        "probabilities": proba
    }
    return templates.TemplateResponse("ui.html", {"request": request, "iris_result": payload})

@app.post("/ui/diabetes", response_class=HTMLResponse, tags=["ui"])
def ui_diabetes(request: Request,
                f0: float = Form(...), f1: float = Form(...), f2: float = Form(...), f3: float = Form(...),
                f4: float = Form(...), f5: float = Form(...), f6: float = Form(...), f7: float = Form(...),
                f8: float = Form(...), f9: float = Form(...)):
    if DIABETES_MODEL is None:
        raise HTTPException(status_code=503, detail="Diabetes model not found. Run training first.")
    x = np.array([f0,f1,f2,f3,f4,f5,f6,f7,f8,f9], dtype=float)
    yhat = float(DIABETES_MODEL.predict([x])[0])
    return templates.TemplateResponse("ui.html", {"request": request, "diabetes_result": yhat})

@app.post("/predict/iris", response_model=IrisResponse, tags=["inference"])
def predict_iris(req: IrisRequest):
    if IRIS_MODEL is None:
        raise HTTPException(status_code=503, detail="Iris model not found. Run training first.")
    x = np.asarray(req.features, dtype=float)
    if x.shape != (4,):
        raise HTTPException(status_code=400, detail="Iris expects 4 features: sepal_length, sepal_width, petal_length, petal_width")
    proba = IRIS_MODEL.predict_proba([x])[0].tolist()
    pred = int(np.argmax(proba))
    return IrisResponse(predicted_class=pred, class_name=IRIS_TARGET_NAMES[pred], probabilities=proba)

@app.post("/predict/diabetes", response_model=DiabetesResponse, tags=["inference"])
def predict_diabetes(req: DiabetesRequest):
    if DIABETES_MODEL is None:
        raise HTTPException(status_code=503, detail="Diabetes model not found. Run training first.")
    x = np.asarray(req.features, dtype=float)
    if x.shape != (10,):
        raise HTTPException(status_code=400, detail="Diabetes expects 10 numeric features as in sklearn.datasets.load_diabetes() (standardized).")
    yhat = float(DIABETES_MODEL.predict([x])[0])
    return DiabetesResponse(prediction=yhat)

@app.get("/metrics", tags=["metrics"])
def metrics():
    import json, os
    metrics_path = os.path.join("training", "metrics.json")
    if not os.path.exists(metrics_path):
        return JSONResponse({"detail": "metrics.json not found. Run `make evaluate` first."}, status_code=404)
    with open(metrics_path, "r") as f:
        data = json.load(f)
    return data
