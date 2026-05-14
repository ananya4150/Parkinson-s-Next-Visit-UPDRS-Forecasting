PYTHON ?= python3

.PHONY: app build-corpus test

app:
	streamlit run app.py

build-corpus:
	$(PYTHON) scripts/build_corpus.py

test:
	$(PYTHON) -m pytest
