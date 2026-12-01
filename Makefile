.PHONY: install dev serve test train features evaluate
install:
	python -m pip install -e .
dev:
	python -m pip install -e '.[dev]'
serve:
	beyondwords --reload
test:
	python -m pytest -q
features:
	python -m beyondwords.ml.features --manifest data/manifest.csv --output cache/features.npz
train:
	python -m beyondwords.ml.train --manifest data/manifest.csv --features cache/features.npz --output artifacts
evaluate:
	python -m beyondwords.ml.evaluate --manifest data/manifest.csv --features cache/features.npz --artifacts artifacts --output reports
