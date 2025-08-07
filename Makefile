init:
	uv sync

run: init clean
	cd src && uv run python main.py

index: init download
	uv run python src/reindex.py

download: init
	@echo "Downloading FastText model..."
	@mkdir -p models
	@curl -o models/cc.en.300.bin https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin

check: init
	uv run ruff check --fix src/

test: init clean
	cd src && uv run python test_agent.py

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
