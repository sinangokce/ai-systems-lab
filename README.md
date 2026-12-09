```bash
uv init
uv sync
uv add torch
uv add numpy

uv run ruff check .
uv run ruff format .
TORCH_DISABLE_NATIVE_JIT=1 uv run pytest -v -s
```
