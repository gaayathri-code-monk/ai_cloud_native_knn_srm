from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from joblib import dump
from pathlib import Path
import json

RANDOM_STATE = 42

def main():
    data = load_diabetes()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )

    pipe = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsRegressor())])
    param_grid = {
        'knn__n_neighbors': [3,5,7,9,11],
        'knn__weights': ['uniform','distance'],
        'knn__p': [1,2]
    }
    search = GridSearchCV(pipe, param_grid, cv=5, n_jobs=-1, scoring='neg_mean_squared_error')
    search.fit(X_train, y_train)
    best = search.best_estimator_
    y_pred = best.predict(X_test)

    metrics = {
        'task': 'regression',
        'dataset': 'diabetes',
        'best_params': search.best_params_,
        'mse': float(mean_squared_error(y_test, y_pred)),
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred))
    }

    Path('app/models').mkdir(parents=True, exist_ok=True)
    dump(best, 'app/models/diabetes_knn.joblib')
    Path('training/diabetes_metrics.json').write_text(json.dumps(metrics, indent=2))
    print('Saved model: app/models/diabetes_knn.joblib')
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
