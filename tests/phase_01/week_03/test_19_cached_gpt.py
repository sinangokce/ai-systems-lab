# test_19_cached_gpt.py

import pytest
import torch

from src.phase_01.week_02.exercise_09 import config
from src.phase_01.week_03.exercise_10.cached_gpt import CachedGPTModule
from src.phase_01.week_03.exercise_10.kv_cache import KVCache

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_gpt_variable_seq_length(device):
    B, T = 2, 12
    D, H = config.MODEL_DIM, config.ATTENTION_HEADS
    D_H = D // H
    max_seq_len = config.CONTEXT_LENGTH

    model = CachedGPTModule(config).to(device).eval()
    input_ids = torch.randint(high=config.VOCAB_SIZE, size=(B, T), device=device)
    output_uncached = model(input_ids, caches=None)

    # Uncached logits have shape (B,T,V).
    assert output_uncached.shape == torch.Size([B, T, config.VOCAB_SIZE])

    # Prefill
    caches = [
        KVCache(B, H, max_seq_len, D_H, device, dtype=torch.float32)
        for _ in range(config.TRANSFORMER_BLOCKS)
    ]
    prefill_len = 8
    output_prefill = model(input_ids[:, :prefill_len], caches=caches)
    current_cache_len = prefill_len

    # All layer caches have the correct synchronized lengths after each forward pass.
    for cache in caches:
        assert cache.cache_length == current_cache_len

    # Prefill logits match the corresponding uncached logits.
    torch.testing.assert_close(output_prefill, output_uncached[:, :prefill_len, :])

    for token in range(prefill_len, T):
        output_new = model(input_ids[:, token : token + 1], caches=caches)

        # Each new single-token decoding produces a tensor of shape B,1,V
        assert output_new.shape == torch.Size([B, 1, config.VOCAB_SIZE])

        # Every single-token cached decoding output matches
        # its corresponding uncached output.
        torch.testing.assert_close(output_new, output_uncached[:, token : token + 1])

        current_cache_len += 1
        # All layer caches have the correct synchronized lengths.
        for cache in caches:
            assert cache.cache_length == current_cache_len
