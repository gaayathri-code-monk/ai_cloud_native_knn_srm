# Cloud-Native KNN (FastAPI)

A clean, production-ready, cloud‑native AI project using **K‑Nearest Neighbors (KNN)** for both classification and regression.
It includes training, hyperparameter tuning, evaluation, and a FastAPI microservice to serve predictions.

## Quickstart

```bash
cd cloud-native-knn
make install
make train
make evaluate
make run   # http://localhost:8000  (docs at /docs)
```

### Docker
```bash
docker build -t cloud-native-knn:latest .
docker run -it --rm -p 8000:8000 cloud-native-knn:latest
# or
docker-compose up --build
```

### Endpoints
- `POST /predict/iris` → 4 features (Iris). Returns class + probabilities.
- `POST /predict/diabetes` → 10 features (Diabetes). Returns numeric prediction.
- `GET /metrics` → returns Accuracy/Precision/Recall/F1 for Iris and MSE/MAE/R² for Diabetes.

### Notes
- Models are trained offline via `training/*.py` and saved into `app/models/*.joblib`.
- Both datasets are from scikit‑learn and work **offline**.


---

## 🖥️ Built-in Demo UI

Start the server and open **http://localhost:8000/ui** for a simple HTML form to try predictions in the browser.

---

## ⚙️ CI (GitHub Actions)

A workflow under `.github/workflows/ci.yml` runs on push/PR:
- installs deps
- runs tests
- builds the Docker image (no push)

Add credentials to push to GHCR or Docker Hub if desired.

