# benchmark_generation.py

import time
from types import SimpleNamespace

import torch

from src.phase_01.week_02.exercise_09.generate import generate
from src.phase_01.week_03.exercise_10.cached_generate import generate_cached
from src.phase_01.week_03.exercise_10.cached_gpt import CachedGPTModule


@torch.inference_mode()
def benchmark(
    generation_fn,
    model,
    input_ids,
    max_new_tokens,
    config,
    num_warmup=5,
    num_iterations=20,
) -> tuple[float, float]:
    for _ in range(num_warmup):
        generation_fn(model, input_ids, max_new_tokens, config)

    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(num_iterations):
        generation_fn(model, input_ids, max_new_tokens, config)
    torch.cuda.synchronize()

    end = time.perf_counter()

    avg_latency = (end - start) / num_iterations

    B = input_ids.shape[0]
    throughput = B * (max_new_tokens) * num_iterations / (end - start)

    return avg_latency, throughput


model_config = SimpleNamespace(
    VOCAB_SIZE=256,
    MODEL_DIM=768,
    CONTEXT_LENGTH=128,
    TRANSFORMER_BLOCKS=12,
    ATTENTION_HEADS=12,
    FFN_EXP_FACTOR=4,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CachedGPTModule(model_config).to(device).eval()
max_new_tokens = 16

scenario_A = [1, 8]
scenario_B = [1, 32]
scenario_C = [8, 8]
scenario_D = [8, 32]
scenarios = {
    "Scenario A": scenario_A,
    "Scenario B": scenario_B,
    "Scenario C": scenario_C,
    "Scenario D": scenario_D,
}

for scenario, values in list(scenarios.items()):
    B, T = values
    input_ids = torch.randint(high=256, size=(B, T), device=device)

    assert torch.equal(
        generate(model, input_ids, max_new_tokens, model_config),
        generate_cached(model, input_ids, max_new_tokens, model_config),
    )

    uncached_avg_latency, uncached_throughput = benchmark(
        generate, model, input_ids, max_new_tokens, model_config
    )
    cached_avg_latency, cached_throughput = benchmark(
        generate_cached, model, input_ids, max_new_tokens, model_config
    )
    print(f"\n*** {scenario} ***")
    print(
        f"Uncached latency: {uncached_avg_latency} seconds\nUncached throughput:"
        f"{uncached_throughput} tokens/sec"
    )
    print(
        f"Cached latency: {cached_avg_latency} seconds\nCached throughput:"
        f"{cached_throughput} tokens/sec"
    )
    print(f"Speedup: {cached_throughput / uncached_throughput}")

# # Notice how KV caching helps the latency when token number increases between
# # scenario A and B.
# # Uncached latency increase = ~45%
# # Cached latency increase = 0.7% (Almost unchanged)i
# # We should not extrapolate this to long contexts

# # Speedup factors between cached and uncached are not as high as theoritical numbers.
#  Potential reasons include:
# - Memory bandwidth limitations.
# - Repeated access to model weights.
# - GPU kernel launch overhead.
# - Python execution overhead.
# - Lower GPU utilization during single-token decoding.
# - KV-cache management overhead.


# # Notice the effect of batching by comparing scenario A and C
# The cached workload (throughput) increases by ~700%,
# but cached latency increases by ~12%.
