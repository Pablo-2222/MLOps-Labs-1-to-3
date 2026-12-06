# MLOps-Labs-1-to-3

[![CI](https://github.com/Pablo-2222/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)](https://github.com/Pablo-2222/MLOps-Labs-1-to-3/actions/workflows/CICD.yml)

Incremental MLOps project for image classification (Oxford-IIIT Pet):

- `mylib/`: core image classification and preprocessing logic.
- `cli/`: Click command-line interface.
- `api/`: FastAPI REST service (`/` home, `/health`, `/predict`, `/resize`, `/brightness`).
- `tests/`: unit and integration tests with `pytest`.

## Usage

```bash
uv sync --locked
uv run python -m cli.cli predict path/to/image.jpg
uv run python -m api.api
```

Check format, lint, and tests:

```bash
make all
```

## Live Demo

- GUI (Gradio): https://pablomugicarra--image-classifier-gui-ui.us-east.modal.run/
