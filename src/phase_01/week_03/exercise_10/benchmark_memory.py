# benchmark_memory.py

from types import SimpleNamespace

import torch

from src.phase_01.week_02.exercise_09.generate import generate
from src.phase_01.week_03.exercise_10.cached_generate import generate_cached
from src.phase_01.week_03.exercise_10.cached_gpt import CachedGPTModule


@torch.inference_mode()
def benchmark_memory(
    generation_fn,
    model,
    input_ids,
    max_new_tokens,
    config,
    num_warmup=5,
) -> dict:

    for _ in range(num_warmup):
        generation_fn(model, input_ids, max_new_tokens, config)

    torch.cuda.synchronize()

    baseline_mem_allocated = torch.cuda.memory_allocated()
    baseline_mem_reserved = torch.cuda.memory_reserved()
    # Baseline memory contains model and input_ids memory

    torch.cuda.reset_peak_memory_stats()  # Reset peak mem stats to current level
    # The above reset doesn't free any GPU mem

    output = generation_fn(model, input_ids, max_new_tokens, config)

    torch.cuda.synchronize()

    # max_memory_allocated() is a high-water mark since the last reset.
    # Even if temporary tensors spike memory up to 6 GB halfway through generation
    # and get freed before generation returns, max_memory_allocated() remembers that
    # 6 GB peak.
    # Same for max_memory_reserved().

    peak_mem_allocated = (
        torch.cuda.max_memory_allocated()
    )  # Peak allocated memory since reset

    peak_mem_reserved = (
        torch.cuda.max_memory_reserved()
    )  # Peak reserved memory since reset

    additional_peak_mem_allocated = peak_mem_allocated - baseline_mem_allocated

    del output

    mem_allocated_after_generation = torch.cuda.memory_allocated()
    mem_reserved_after_generation = torch.cuda.memory_reserved()

    return {
        "baseline_allocated": baseline_mem_allocated / 1024**2,
        "baseline_reserved": baseline_mem_reserved / 1024**2,
        "peak_allocated": peak_mem_allocated / 1024**2,
        "peak_reserved": peak_mem_reserved / 1024**2,
        "additional_peak_allocated": additional_peak_mem_allocated / 1024**2,
        "allocated_after_generation": mem_allocated_after_generation / 1024**2,
        "reserved_after_generation": mem_reserved_after_generation / 1024**2,
    }


model_config = SimpleNamespace(
    VOCAB_SIZE=256,
    MODEL_DIM=768,
    CONTEXT_LENGTH=128,
    TRANSFORMER_BLOCKS=12,
    ATTENTION_HEADS=12,
    FFN_EXP_FACTOR=4,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CachedGPTModule(model_config).to(device).eval()  # Consumes GPU mem
max_new_tokens = 16

KV_cache_alloc_mems = []
peak_alloc_mems_cached = []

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
    input_ids = torch.randint(
        high=model_config.VOCAB_SIZE, size=(B, T), device=device
    )  # Consumes GPU mem

    uncached_result = benchmark_memory(
        generate, model, input_ids, max_new_tokens, model_config
    )
    cached_result = benchmark_memory(
        generate_cached, model, input_ids, max_new_tokens, model_config
    )
    print(f"\n*** {scenario} ***")
    print("*** Uncached Results:")
    print(uncached_result)
    print("*** Cached Results:")
    print(cached_result)

    # Allocated memories are the same before and after uncached generation.
    assert (
        uncached_result["allocated_after_generation"]
        == uncached_result["baseline_allocated"]
    )

    # Allocated memories are the same before and after cached generation.
    assert (
        cached_result["allocated_after_generation"]
        == cached_result["baseline_allocated"]
    )

    L = model_config.TRANSFORMER_BLOCKS
    H = model_config.ATTENTION_HEADS
    D_H = model_config.MODEL_DIM // H
    N = 2  # 1 cache for each K and V
    T_MAX = model_config.CONTEXT_LENGTH
    BYTES = 4  # FP32
    MB = 1 / 1024**2

    theoritical_KV_cache_alloc_mem = L * N * B * H * T_MAX * D_H * BYTES * MB

    KV_cache_alloc_mems.append(theoritical_KV_cache_alloc_mem)
    peak_alloc_mems_cached.append(cached_result["additional_peak_allocated"])

# Allocated memory for KV cache doesn't depend on the initial prompt length (T)
assert KV_cache_alloc_mems[1] == KV_cache_alloc_mems[0]
assert KV_cache_alloc_mems[3] == KV_cache_alloc_mems[2]

# Allocated memory for KV cache increases proportionally with batch size (B)
assert KV_cache_alloc_mems[2] == KV_cache_alloc_mems[0] * 8
assert KV_cache_alloc_mems[3] == KV_cache_alloc_mems[1] * 8


# Additional peak memory during cached generation consists of:
# 1. Persistent preallocated KV-cache storage.
# 2. Temporary tensors used during BOTH prefill and decoding such as
#    Attention Scores matrix (A), QKV projections, FFN intermediate outputs.
#
# For our tested short contexts (small B*T),
# KV-cache storage dominates the additional peak memory.
#
# In our tested scenarios, memory beyond KV-cache storage (temporary tensors)
# increases linearly with B*T.

alloc_mems_beyond_KV_cache = []
for peak_mem_alloc, KV_cache_alloc_mem in zip(
    peak_alloc_mems_cached, KV_cache_alloc_mems, strict=True
):
    alloc_mems_beyond_KV_cache.append(peak_mem_alloc - KV_cache_alloc_mem)

assert (alloc_mems_beyond_KV_cache[1] // alloc_mems_beyond_KV_cache[0]) == (1 * 32) // (
    1 * 8
)
assert (alloc_mems_beyond_KV_cache[2] // alloc_mems_beyond_KV_cache[0]) == (8 * 8) // (
    1 * 8
)
assert (alloc_mems_beyond_KV_cache[3] // alloc_mems_beyond_KV_cache[0]) == (8 * 32) // (
    1 * 8
)

# Memory beyond KV-cache storage grows proportionally with B*T # in our measurements,
# suggesting that linearly scaling tensors
# such as QKV projections and FFN activations dominate this portion.

# - Newly projected Q,K,V shape:
#       Prefill: (B,T,D)
#       Decoding: (B,1,D)
#
# - Valid cached K,V shape after head splitting
#       (B,H,T,D_H)
#
# - Attention scores (A) shape:
#       Prefill: (B,H,T,T)
#       Decoding: (B,H,1,T)
#
# - FFN intermediate activations shape:
#       Prefill: (B,T,F*D)
#       Decoding: (B,1,F*D)
#
# As T increases:
# - Prefill QKV projections and FFN activations grow linearly.
# - Cached decoding QKV projections and FFN activations remain constant.
# - Prefill attention scores grow quadratically.
# - Cached decoding attention scores grow linearly.
#
# Therefore, at longer prompt lengths, quadratic attention-score
# allocations may dominate temporary peak memory consumption.

scenario_A = [1, 8]
scenario_B = [1, 96]  # Larger T
scenarios = {
    "Scenario A": scenario_A,
    "Scenario B": scenario_B,
}
KV_cache_alloc_mems = []
peak_alloc_mems_cached = []
for scenario, values in list(scenarios.items()):
    B, T = values
    input_ids = torch.randint(high=256, size=(B, T), device=device)  # Consumes GPU mem

    cached_result = benchmark_memory(
        generate_cached, model, input_ids, max_new_tokens, model_config
    )

    L = model_config.TRANSFORMER_BLOCKS
    H = model_config.ATTENTION_HEADS
    D_H = model_config.MODEL_DIM // H
    N = 2  # 1 cache for each K and V
    T_MAX = model_config.CONTEXT_LENGTH
    BYTES = 4  # FP32
    MB = 1 / 1024**2

    theoritical_KV_cache_alloc_mem = L * N * B * H * T_MAX * D_H * BYTES * MB

    KV_cache_alloc_mems.append(theoritical_KV_cache_alloc_mem)
    peak_alloc_mems_cached.append(cached_result["additional_peak_allocated"])

alloc_mems_beyond_KV_cache = []
for peak_mem_alloc, KV_cache_alloc_mem in zip(
    peak_alloc_mems_cached, KV_cache_alloc_mems, strict=True
):
    alloc_mems_beyond_KV_cache.append(peak_mem_alloc - KV_cache_alloc_mem)

expected_ratio = (1 * 96) / (1 * 8)
measured_ratio = alloc_mems_beyond_KV_cache[1] / alloc_mems_beyond_KV_cache[0]
print()
print(f"Expected ratio if linear: {expected_ratio:.2f}x")
print(f"Measured ratio: {measured_ratio:.2f}x")

print(f"Temporary peak at T=8:  {alloc_mems_beyond_KV_cache[0]:.4f} MiB")
print(f"Temporary peak at T=96: {alloc_mems_beyond_KV_cache[1]:.4f} MiB")
