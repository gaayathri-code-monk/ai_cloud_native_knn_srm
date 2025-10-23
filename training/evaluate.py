import json
from pathlib import Path

def main():
    iris = {}
    diabetes = {}
    if Path('training/iris_metrics.json').exists():
        iris = json.loads(Path('training/iris_metrics.json').read_text())
    if Path('training/diabetes_metrics.json').exists():
        diabetes = json.loads(Path('training/diabetes_metrics.json').read_text())
    metrics = {'iris': iris, 'diabetes': diabetes}
    Path('training/metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
