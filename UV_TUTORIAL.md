# Modern Python Project Setup with `uv`

This project uses `uv` for extremely fast package management and environment isolation.

## Quick Start

1.  **Sync Environment**: Ensure your environment matches the lockfile.
    ```bash
    uv sync
    ```

2.  **Run Jupyter Notebook**:
    ```bash
    uv run jupyter notebook
    ```

## Common Commands

### Adding Dependencies
To add a new library (e.g., `requests`):
```bash
uv add requests
```

To add PyTorch (works great on Mac with MPS):
```bash
uv add torch torchvision
```

To add a development tool (e.g., `pytest`):
```bash
uv add --dev pytest
```

### Running Scripts
Run any python script within the environment:
```bash
uv run python path/to/script.py
```

### Checking Status
See what's installed:
```bash
uv pip list
```

## Why `uv`?
- **Speed**: Replacing `pip` and `pip-compile` with a single, faster tool.
- **Reproducibility**: `uv.lock` ensures everyone uses the exact same versions.
- **Simplicity**: No need to manually activate virtual environments (`source venv/bin/activate` is optional, `uv run` handles it).
