.PHONY: install run clean docker-build docker-run

install:
	poetry install

run:
	poetry run python src/main.py --video data/sample.mp4 --output data/result.mp4

app:
	poetry run streamlit run src/app.py

run-median:
	poetry run python src/main.py --video data/sample.mp4 --output data/result_median.mp4 --method median

clean:
	rm -rf data/*.mp4 data/*.png
	find . -type d -name "__pycache__" -exec rm -rf {} +

docker-build:
	docker build -t anti-flicker .

docker-run:
	docker run -v $$(pwd)/data:/app/data anti-flicker
