```bash
uv init
uv sync
uv add torch
uv add numpy

uv run ruff check .
uv run ruff format .
TORCH_DISABLE_NATIVE_JIT=1 uv run pytest -v -s

# Train GPT
uv run python -m src.phase_01.week_02.exercise_09.train 

# Benchmark cached and uncached GPT
uv run python -m src.phase_01.week_03.exercise_10.benchmark_generation 
uv run python -m src.phase_01.week_03.exercise_10.benchmark_ttft_tpot
uv run python -m src.phase_01.week_03.exercise_10.benchmark_memory
uv run python -m src.phase_01.week_03.exercise_10.benchmark_cache
uv run python -m src.phase_01.week_03.exercise_10.benchmark_profiler

# Inspect GPU Properties
uv run python -m src.phase_01.week_04.exercise_11.gpu_properties
```
