PYTHONPATH := src
export PYTHONPATH

.PHONY: demo eval api dashboard test lint

demo:
	python3 -m vggrasp.demo

eval:
	python3 -m vggrasp.benchmark

api:
	python3 -m uvicorn vggrasp.api:app --host 0.0.0.0 --port 8000

dashboard:
	python3 -m streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501

test:
	python3 -m pytest -q

lint:
	python3 -m ruff check src tests app.py dashboard
