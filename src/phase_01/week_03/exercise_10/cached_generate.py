# cached_generate.py

import torch

from src.phase_01.week_03.exercise_10.kv_cache import KVCache


@torch.inference_mode()
def generate_cached(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    config,
) -> torch.Tensor:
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
        return input_ids

    H = config.ATTENTION_HEADS
    D = config.MODEL_DIM
    D_H = D // H

    param = next(model.parameters())
    caches = [
        KVCache(B, H, context_len, D_H, param.device, param.dtype)
        for _ in range(config.TRANSFORMER_BLOCKS)
    ]
    model_input = input_ids

    model.eval()
    for _ in range(max_new_tokens):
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

        model_input = predicted_token_id
    return input_ids
