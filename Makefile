.PHONY: setup test demo
setup:
	python -m pip install -r requirements.txt
test:
	python -m pytest -q
demo:
	python train.py --out runs/latest
	python -m src.report --path runs/latest
