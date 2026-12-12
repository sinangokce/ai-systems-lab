# benchmark_cache.py

import time

import torch

from src.phase_01.week_03.exercise_10.kv_cache import KVCache


# benchmark_cache measures cache-update performance
@torch.inference_mode()
def benchmark_cache(
    past_K, past_V, new_K, new_V, num_warmup, num_iterations, new_tokens, cache=None
):
    total_time = 0
    additional_peak_mem_alloc = 0

    for i in range(num_warmup + num_iterations):
        # Restore initial context
        if cache is None:
            K = past_K
            V = past_V
        else:
            cache.reset()
            cache.append(past_K, past_V)

        torch.cuda.synchronize()

        baseline_mem_alloc = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        start_time = time.perf_counter()
        for _ in range(new_tokens):
            if cache is None:
                K = torch.cat([K, new_K], dim=2)
                V = torch.cat([V, new_V], dim=2)
            else:
                cache.append(new_K, new_V)

        torch.cuda.synchronize()

        end_time = time.perf_counter()
        peak_mem_alloc = torch.cuda.max_memory_allocated()

        # We need to account for the entire memory allocated before the benchmark.
        # Otherwise, the append operation creates no additional memory (peak = 0).
        if cache is not None:
            cache_storage_bytes = (
                cache.K_storage.numel() * cache.K_storage.element_size()
                + cache.V_storage.numel() * cache.V_storage.element_size()
            )
            peak_mem_alloc += cache_storage_bytes

        if i >= num_warmup:
            total_time += end_time - start_time
            additional_peak_mem_alloc = max(
                additional_peak_mem_alloc, peak_mem_alloc - baseline_mem_alloc
            )

    if cache is not None:
        K, V = cache.get()
    return total_time / num_iterations, K, V, additional_peak_mem_alloc


H = 12
D_H = 64
dtype = torch.float32
device = "cuda" if torch.cuda.is_available() else "cpu"

# batch size(B), initial context (T or P), append operations (N)
scenario_A = [1, 32, 16]
scenario_B = [1, 512, 128]
scenario_C = [8, 512, 128]

scenarios = {
    "Scenario A": scenario_A,
    "Scenario B": scenario_B,
    "Scenario C": scenario_C,
}

for scenario, values in list(scenarios.items()):
    B, T = values[0:2]
    new_tokens = values[2]
    num_warmup = 5
    num_iterations = 20

    past_K = torch.rand(size=(B, H, T, D_H), device=device)
    past_V = torch.rand(size=(B, H, T, D_H), device=device)
    new_K = torch.rand(size=(B, H, 1, D_H), device=device)
    new_V = torch.rand(size=(B, H, 1, D_H), device=device)

    cache = KVCache(B, H, T + new_tokens, D_H, past_K.device, dtype)

    dynamic_cache_avg_latency, K_dynamic, V_dynamic, peak_mem_dynamic = benchmark_cache(
        past_K, past_V, new_K, new_V, num_warmup, num_iterations, new_tokens, cache=None
    )

    (
        preallocated_cache_avg_latency,
        K_preallocated,
        V_preallocated,
        peak_mem_preallocated,
    ) = benchmark_cache(
        past_K, past_V, new_K, new_V, num_warmup, num_iterations, new_tokens, cache
    )

    assert torch.equal(K_dynamic, K_preallocated)
    assert torch.equal(V_dynamic, V_preallocated)

    assert K_dynamic.shape == (B, H, T + new_tokens, D_H)
    assert V_dynamic.shape == (B, H, T + new_tokens, D_H)

    speedup = dynamic_cache_avg_latency / preallocated_cache_avg_latency
    peak_mem_reduction = peak_mem_dynamic / peak_mem_preallocated

    print(f"\n*** {scenario} ***")
    print(f"Dynamic latency: {dynamic_cache_avg_latency * 1000:.4f} ms")
    print(f"Preallocated latency: {preallocated_cache_avg_latency * 1000:.4f} ms")
    print(f"Speedup: {speedup:.2f}x")
    print(f"Peak memory reduction: {peak_mem_reduction:.2f}x")

# In theory (P is initial prompt length, N is the number of new tokens)
# - dynamic cache writes : 2 * B * H * D_H * PRECISION * (N*P + N*(N+1)/2)
# - preallocated cache writes : 2 * B * H * D_H * PRECISION * N
# So, the preallocated cache writes (P + (N+1)/2) times less data
# In Scenario C, it means 576.5 times less data which is huge.
# # In practice, speedup is nowhere near this write reduction in our tested scenarios.
# Understanding why requires knowledge of GPU architecture, kernel execution,
# memory bandwidth and arithmetic intensity.
