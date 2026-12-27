.PHONY: install data train serve dashboard test docker clean

install:
	pip install -r requirements.txt

data:
	python scripts/01_download_data.py
	bash scripts/02_build_database.sh

train:
	bash scripts/03_train_all.sh
	bash scripts/04_build_serving_layer.sh

serve:
	uvicorn backend.main:app --reload --port 8000

dashboard:
	streamlit run frontend/app.py

test:
	pytest tests -q

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache **/__pycache__ data/supplychain.db
