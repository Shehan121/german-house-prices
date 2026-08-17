.PHONY: all data train figures test clean notebooks

PY := python3

all: data train figures

## Download the public sources and build the tidy tables
data:
	$(PY) -m src.download_data
	$(PY) -m src.preprocess

## Fit both model families
train:
	$(PY) -m src.train
	$(PY) -m src.forecast

## Regenerate every figure and the interpretation tables
figures:
	$(PY) -m src.plots
	$(PY) -m src.diagnostics

## Re-execute both notebooks in place, storing their outputs
notebooks:
	cd notebooks && $(PY) -m nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=900 \
		01_eda_german_house_prices.ipynb 02_regression_modelling.ipynb

test:
	pytest -q

## Remove generated artefacts (raw downloads are kept - they are checksummed)
clean:
	rm -rf data/processed/*.csv reports/figures/*.png reports/*.csv reports/*.json models/*.joblib
	find . -name __pycache__ -type d -exec rm -rf {} +
