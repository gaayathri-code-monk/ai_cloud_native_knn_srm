.PHONY: install train evaluate run api docker-build docker-run test

install:
	python -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

train:
	python training/train_iris.py && python training/train_diabetes.py

evaluate:
	python training/evaluate.py

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

api: run

docker-build:
	docker build -t cloud-native-knn:latest .

docker-run:
	docker run -it --rm -p 8000:8000 cloud-native-knn:latest

test:
	pytest -q
