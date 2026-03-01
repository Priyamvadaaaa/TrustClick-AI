dev-install:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt

install:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

test:
	.venv/bin/pytest tests/ -v

test-phase1:
	.venv/bin/pytest tests/test_transform.py -v

test-phase2:
	.venv/bin/pytest tests/test_hgnn_model.py -v

run:
	.venv/bin/python -m src.hypergraph_transform data/sample_clicks.csv

demo:
	.venv/bin/python demo_load_hypergraph.py

demo-phase2:
	.venv/bin/python -m src.hgnn_model

webapp:
	.venv/bin/streamlit run webapp.py

clean:
	rm -rf .venv __pycache__ build dist *.egg-info outputs/

