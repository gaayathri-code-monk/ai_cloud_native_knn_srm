from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from joblib import dump
from pathlib import Path
import json

RANDOM_STATE = 42

def main():
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    pipe = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])
    param_grid = {
        'knn__n_neighbors': [3,5,7,9],
        'knn__weights': ['uniform','distance'],
        'knn__p': [1,2]
    }
    search = GridSearchCV(pipe, param_grid, cv=5, n_jobs=-1, scoring='accuracy')
    search.fit(X_train, y_train)
    best = search.best_estimator_
    y_pred = best.predict(X_test)

    metrics = {
        'task': 'classification',
        'dataset': 'iris',
        'best_params': search.best_params_,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision_macro': float(precision_score(y_test, y_pred, average='macro')),
        'recall_macro': float(recall_score(y_test, y_pred, average='macro')),
        'f1_macro': float(f1_score(y_test, y_pred, average='macro')),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }

    Path('app/models').mkdir(parents=True, exist_ok=True)
    dump(best, 'app/models/iris_knn.joblib')

    Path('training').mkdir(exist_ok=True)
    Path('training/iris_metrics.json').write_text(json.dumps(metrics, indent=2))
    print('Saved model: app/models/iris_knn.joblib')
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
