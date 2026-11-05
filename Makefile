.PHONY: install web test lint ui info preview render compare

install:
	uv sync
	bun install --cwd web
	bun run --cwd web build

web:
	bun run --cwd web build

test:
	uv run pytest -q

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

ui:
	uv run photolab ui inputs/DSC00095.JPG --port 8000

info:
	uv run photolab info inputs/DSC00095.JPG

preview:
	uv run photolab preview inputs/DSC00095.JPG -p presets/dsc00095-natural.json -o previews/natural.jpg

render:
	uv run photolab apply inputs/DSC00095.JPG -p presets/dsc00095-natural.json -o outputs/DSC00095_natural_full.jpg
	uv run photolab apply inputs/DSC00095.JPG -p presets/dsc00095-cinematic.json -o outputs/DSC00095_cinematic_full.jpg
	uv run photolab apply inputs/DSC00095.JPG -p presets/dsc00095-clean.json -o outputs/DSC00095_clean_full.jpg

compare:
	uv run photolab compare inputs/DSC00095.JPG outputs/DSC00095_natural_full.jpg -o outputs/DSC00095_natural_before_after.jpg
