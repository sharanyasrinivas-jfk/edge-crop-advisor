.PHONY: install train test run docker embedded
install:
	pip install -r requirements.txt
train:
	python train.py
test:
	pytest -q
run:
	python app.py
docker:
	docker build -t crop-advisor . && docker run -p 8000:8000 crop-advisor
embedded:
	python export_c.py && python embedded/evaluate.py
