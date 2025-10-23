# 🧠 Cloud-Native KNN AI Service Documentation

A cloud-native AI project built with **FastAPI** and **Scikit-Learn**, featuring **K-Nearest Neighbors (KNN)** for both classification and regression tasks.  
This system demonstrates model training, evaluation, deployment, and real-time inference in a cloud environment.

---

## 🚀 Project Overview

This project builds and deploys two KNN-based models:

- **Iris Flower Classification**: Predicts the flower species (Setosa, Versicolor, Virginica)
- **Diabetes Progression Regression**: Predicts the numerical progression of diabetes based on patient data

**Features:**

- Trained and optimized via **GridSearchCV**
- Served using a **FastAPI REST API**
- Exposed via API endpoints and a **Web UI**

---

## 🧩 Architecture

```text
+-----------------------+
|   Client / UI (HTML)  |
+----------+------------+
           |
           v
+----------------------------+
| FastAPI Inference Service  |
|   • /predict/iris          |
|   • /predict/diabetes      |
|   • /metrics               |
|   • /ui                    |
+----------+-----------------+
           |
           v
+----------------------------+
|  Trained Models (Joblib)   |
|   - KNeighborsClassifier   |
|   - KNeighborsRegressor    |
+----------------------------+
           |
           v
+----------------------------+
|   Scikit-learn Training    |
|   - GridSearchCV tuning    |
|   - Evaluation metrics     |
+----------------------------+
           |
           v
+----------------------------+
| Cloud Hosting (Docker, CI) |
+----------------------------+
```

---

## 🧠 Algorithm: K-Nearest Neighbors (KNN)

**Definition:**  
KNN is a non-parametric, lazy-learning algorithm that stores all training data and predicts outputs based on the k nearest examples in feature space.

**How It Works:**

1. Take the input feature vector `x`.
2. Compute distance between `x` and every training sample (Euclidean or Manhattan).
3. Select the k nearest data points.
   - **Classification:** Output the most common class among neighbors.
   - **Regression:** Output the average of the neighbors’ target values.

**Distance Metrics:**

- **Euclidean (p=2):**  
  \( d(x, y) = \sqrt{\sum_i (x_i - y_i)^2} \)
- **Manhattan (p=1):**  
  \( d(x, y) = \sum_i |x_i - y_i| \)

---

## 🧮 Implementation Details

### Iris Classifier (`training/train_iris.py`)

- **Model:** KNeighborsClassifier
- **Pipeline:** StandardScaler → KNN
- **Hyperparameter Tuning:** GridSearchCV over:
  - `n_neighbors = [3, 5, 7, 9]`
  - `weights = ["uniform", "distance"]`
  - `p = [1, 2]`
- **Evaluation Metrics:**
  - Accuracy
  - Precision (macro)
  - Recall (macro)
  - F1-score
  - Confusion Matrix

### Diabetes Regressor (`training/train_diabetes.py`)

- **Model:** KNeighborsRegressor
- **Pipeline:** StandardScaler → KNN
- **Hyperparameter Tuning:** GridSearchCV over:
  - `n_neighbors = [3, 5, 7, 9, 11]`
  - `weights = ["uniform", "distance"]`
  - `p = [1, 2]`
- **Evaluation Metrics:**
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)
  - R² (Coefficient of Determination)

---

## ⚙️ System Workflow

**Training Phase**

- Models trained locally or during Docker build.
- Artifacts saved as `.joblib` files in `app/models/`.

**Evaluation Phase**

- Metrics generated and stored in `training/metrics.json`.

**Inference Phase**

- FastAPI loads models at startup.
- Exposes endpoints:
  - `/predict/iris` – Classification
  - `/predict/diabetes` – Regression
  - `/metrics` – Model performance
  - `/ui` – User-friendly form

---

## 🎨 Enhanced Web UI

The web UI provides an interactive and visually appealing experience for users:

- **Metrics Dashboard:**  
  - Key performance metrics (Accuracy, Precision, Recall, F1, MSE, MAE, R²) are displayed with color-coded cards and icons.
  - Interactive charts (bar, pie, or line) visualize model performance and confusion matrices using [Chart.js](https://www.chartjs.org/) or [Plotly](https://plotly.com/javascript/).
  - Tooltips and legends help interpret results.

- **Prediction Panel:**  
  - Input forms for Iris and Diabetes models with validation and helpful hints.
  - Predictions are shown in styled cards with icons and color highlights.
  - For classification, the predicted class is displayed with its name and a confidence score (if available).
  - For regression, the predicted value is shown with a gauge or progress bar.

- **Responsive Design:**  
  - The UI adapts to desktop and mobile devices.
  - Uses modern CSS frameworks (e.g., Bootstrap or Tailwind) for layout and styling.

**Example UI Features:**
- Metrics cards with animated numbers.
- Confusion matrix heatmap for Iris classification.
- Bar chart comparing actual vs. predicted values for Diabetes regression.
- Downloadable metrics and prediction results.
- Real-time feedback on input changes.

---

## 📊 Example Metrics

**Iris Classification**
| Metric | Value |
|---------------------|--------|
| Accuracy | <span style="color:green;font-weight:bold;">0.973</span> |
| Precision (Macro) | <span style="color:blue;">0.975</span> |
| Recall (Macro) | <span style="color:orange;">0.971</span> |
| F1 (Macro) | <span style="color:purple;">0.973</span> |

**Diabetes Regression**
| Metric | Value |
|--------|---------|
| MSE | <span style="color:red;">2750.3</span> |
| MAE | <span style="color:teal;">41.8</span> |
| R² | <span style="color:green;">0.51</span> |

*Metrics are visualized in the UI with charts and color-coded highlights for quick interpretation.*

---

## 🧪 Example Predictions

**Iris**

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

**Output (UI Card):**

| 🌸 Predicted Class | setosa |
|-------------------|--------|
| Confidence        | 98%    |

**Diabetes**

```json
{
  "features": [
    0.038075906, 0.050680118, 0.061696207, 0.021872355, -0.044223498,
    -0.03482076, -0.043400846, -0.0025922629, 0.01990749, -0.017646125
  ]
}
```

**Output (UI Gauge):**

| 🩺 Predicted Progression | <span style="font-size:1.2em;color:blue;">200.5</span> |

*Predictions are displayed with enhanced visuals, including icons, colors, and charts for better user experience.*

---

## 🌐 Cloud Deployment

**Cloud-Native Features:**

- `Dockerfile`: Containerized model service
- `docker-compose.yml`: Local orchestration
- `Render.yaml`: One-click cloud deployment

**Deploy Steps (Render.com):**

1. Push to GitHub.
2. Create a Web Service on Render.
3. Choose Docker environment.
4. Set health check path: `/`
5. Wait for build to complete.
6. Visit: `https://<your-app-name>.onrender.com/ui`

---

## 💻 Local Testing

**Run Locally:**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make train
make evaluate
make run
```

**Test via Swagger:**  
Open: [http://localhost:8000/docs](http://localhost:8000/docs)

**Test via UI:**  
Open: [http://localhost:8000/ui](http://localhost:8000/ui)

---

## 🧰 Libraries Used

| Library      | Purpose                              | Docs                              |
| ------------ | ------------------------------------ | --------------------------------- |
| FastAPI      | Web framework for serving ML models  | https://fastapi.tiangolo.com      |
| Scikit-learn | ML algorithms & evaluation           | https://scikit-learn.org/stable/  |
| Uvicorn      | ASGI server for FastAPI apps         | https://www.uvicorn.org           |
| Joblib       | Model persistence (save/load models) | https://joblib.readthedocs.io     |
| Jinja2       | HTML templating for the web UI       | https://jinja.palletsprojects.com |

---

## 💼 Use Cases

| Domain        | Example Application                             |
| ------------- | ----------------------------------------------- |
| 🌸 Botany     | Automated plant/flower classification           |
| 🩺 Healthcare | Predicting diabetes progression                 |
| 🏢 Enterprise | Deployable cloud-native inference microservices |
| 🧪 Education  | ML algorithm visualization & experimentation    |
| ☁️ MLOps      | Model training + deployment pipelines for POCs  |

---
