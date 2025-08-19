.PHONY: setup data features train predict submit

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

data:
	python scripts/download_data.py

features:
	python scripts/generate_features.py

train:
	python scripts/train_ranker.py

predict:
	python scripts/create_submission.py

submit:
	python scripts/submit_kaggle.py
