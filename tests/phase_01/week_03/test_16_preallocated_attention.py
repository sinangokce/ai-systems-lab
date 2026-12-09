# test_16_preallocated_attention.py

import pytest
import torch

from src.phase_01.week_03.exercise_10.kv_cache import KVCache
from src.phase_01.week_03.exercise_10.preallocated_attention import (
    PreallocatedAttention,
)

#
DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefill_len", [4, 8])
@torch.inference_mode()
def test_cached_attention(device, prefill_len):
    B, T, D, H = 2, 64, 768, 12
    D_H = D // H
    max_seq_length = 128
    model = PreallocatedAttention(D, H).to(device).eval()

    x = torch.randn(B, T, D, device=device)
    # Uncached reference
    y = model(x)

    cache = KVCache(B, H, max_seq_length, D_H, device, x.dtype)
    # Record original storage addresses
    k_ptr = cache.K_storage.data_ptr()
    v_ptr = cache.V_storage.data_ptr()

    # Prefill
    y_prefill = model(x[:, :prefill_len, :], cache)

    # Standard forward and prefill produce equivalent outputs
    torch.testing.assert_close(y[:, :prefill_len, :], y_prefill)

    # Cache length is the prefill length after prefill
    assert cache.cache_length == prefill_len

    # Decode
    for token in range(prefill_len, T):
        prev_cache_len = cache.cache_length
        y_last_token = model(
            x[:, token : token + 1, :], cache
        )  # # x[:, token, :] gives a 2D tensor instead of 3D!

        # Cached and uncached decoding numerical equivalence
        torch.testing.assert_close(y_last_token, y[:, token : token + 1, :])

        current_cache_len = cache.cache_length
        # Each decoding step increases the cache length by exactly one
        assert current_cache_len - prev_cache_len == 1

        # Storage addresses remain unchanged
        # # Underlying memory remains the same throughout get() and append() methods!
        assert cache.K_storage.data_ptr() == k_ptr
        assert cache.V_storage.data_ptr() == v_ptr

    # Reset without reallocating
    cache.reset()

    assert cache.cache_length == 0
    # Resetting doesn't reallocate
    assert cache.K_storage.data_ptr() == k_ptr
    assert cache.V_storage.data_ptr() == v_ptr
