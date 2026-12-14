.PHONY: setup-base setup-ml test test-base api ui integration qa

setup-base:
	pip install -r requirements-base.txt

setup-ml:
	pip install -r requirements.txt

test:
	pytest

test-base:
	pytest -m "not ml"

api:
	uvicorn src.api.main:app --reload --port 8000

ui:
	cd dashboard/frontend && npm run dev

integration:
	F12_OFFLINE=1 pytest -m "not ml"

qa:
	OMP_NUM_THREADS=1 PYTHONPATH=. pytest -m "not ml" tests/contracts/ tests/api/ tests/e2e/
	cd dashboard/frontend && npm run build

audit:
	F12_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/track_b/audit_artifacts.py
