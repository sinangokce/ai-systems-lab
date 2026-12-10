# benchmark_ttft_tpot.py

import time
from types import SimpleNamespace

import torch

from src.phase_01.week_03.exercise_10.cached_gpt import CachedGPTModule
from src.phase_01.week_03.exercise_10.kv_cache import KVCache


@torch.inference_mode()
def generate_timed(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    config,
) -> tuple[torch.Tensor, float, float]:
    """
    Autoregressively generate tokens using greedy decoding.

    Args:
        model: GPT model
        input_ids: (B, T) initial token IDs
        max_new_tokens: Number of tokens to generate
        context_length: Model's maximum context window

    Returns:
        Token IDs of shape (B, T + max_new_tokens)
    """
    model.eval()

    context_length = config.CONTEXT_LENGTH

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    first_token_time = start_time
    for i in range(max_new_tokens):
        # Consider only last context_length tokens
        input_ids_cropped = input_ids[:, -context_length:]
        outputs = model(input_ids_cropped)
        last_token_logits = outputs[:, -1, :]

        next_token_ids = torch.argmax(
            last_token_logits, dim=-1, keepdim=True
        )  # greedy selection

        input_ids = torch.cat(
            [input_ids, next_token_ids],
            dim=1,
        )

        # Measure when the first token is ready
        if i == 0:
            torch.cuda.synchronize()
            first_token_time = time.perf_counter()

    torch.cuda.synchronize()
    end_time = time.perf_counter()

    ttft = first_token_time - start_time
    tpot = (end_time - first_token_time) / (max_new_tokens - 1)
    return input_ids, ttft, tpot


@torch.inference_mode()
def generate_cached_timed(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    config,
) -> tuple[torch.Tensor, float, float]:
    """
    Autoregressively generate tokens using greedy decoding.

    Args:
        model: GPT model
        input_ids: (B, T) initial token IDs
        max_new_tokens: Number of tokens to generate
        context_length: Model's maximum context window

    Returns:
        Token IDs of shape (B, T + max_new_tokens)
    """
    if input_ids.ndim != 2:
        raise ValueError("Input IDs must have shape (B,T).")

    B, T = input_ids.shape
    context_len = config.CONTEXT_LENGTH

    if not 1 <= T <= context_len:
        raise ValueError("Invalid prompt length.")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative.")

    # # We can't "simply" discard the first tokens in the cached approach.
    # Instead we stop generation at the context limit if max_new_tokens exceeds limit
    max_new_tokens = min(max_new_tokens, context_len - T)
    if max_new_tokens == 0:
        return input_ids, 0, 0

    H = config.ATTENTION_HEADS
    D = config.MODEL_DIM
    D_H = D // H

    param = next(model.parameters())

    model_input = input_ids
    model.eval()

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    first_token_time = start_time

    caches = [
        KVCache(B, H, context_len, D_H, param.device, param.dtype)
        for _ in range(config.TRANSFORMER_BLOCKS)
    ]
    for i in range(max_new_tokens):
        outputs = model(model_input, caches)

        last_token_logits = outputs[:, -1, :]

        predicted_token_id = torch.argmax(
            last_token_logits, dim=-1, keepdim=True
        )  # greedy selection

        # Accumulate the generated token IDs.
        input_ids = torch.cat(
            [input_ids, predicted_token_id],
            dim=1,
        )

        # Measure when the first token is ready
        if i == 0:
            torch.cuda.synchronize()
            first_token_time = time.perf_counter()

        model_input = predicted_token_id

    torch.cuda.synchronize()
    end_time = time.perf_counter()

    ttft = first_token_time - start_time
    tpot = (end_time - first_token_time) / (max_new_tokens - 1)

    return input_ids, ttft, tpot


@torch.inference_mode()
def benchmark_ttft_tpot(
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

    ttfts = []
    tpots = []
    for _ in range(num_iterations):
        _, ttft, tpot = generation_fn(model, input_ids, max_new_tokens, config)
        ttfts.append(ttft)
        tpots.append(tpot)

    avg_ttft = sum(ttfts) / num_iterations
    avg_tpot = sum(tpots) / num_iterations

    return avg_ttft, avg_tpot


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

    uncached_avg_ttft, uncached_avg_tpot = benchmark_ttft_tpot(
        generate_timed, model, input_ids, max_new_tokens, model_config
    )

    cached_avg_ttft, cached_avg_tpot = benchmark_ttft_tpot(
        generate_cached_timed, model, input_ids, max_new_tokens, model_config
    )

    print(f"\n*** {scenario} ***")
    print(
        f"Uncached TTFT: {uncached_avg_ttft} seconds\nUncached TPOT:"
        f"{uncached_avg_tpot} sec"
    )
    print(f"Cached TTFT: {cached_avg_ttft} seconds\nCached TPOT:{cached_avg_tpot} sec")

    print(f"TTFT speedup: {uncached_avg_ttft / cached_avg_ttft}")
    print(f"TPOT speedup: {uncached_avg_tpot / cached_avg_tpot}")


# # KV caching consistently improves TPOT for all the scenariosi
# # KV caching does not consistently improve TTFT.
