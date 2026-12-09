# test_15_cached_attention.py

import pytest
import torch

from src.phase_01.week_03.exercise_10.cached_attention import CachedAttention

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
    model = CachedAttention(D, H).to(device).eval()

    x = torch.randn(B, T, D, device=device)
    y = model(x, past_kv=None, use_cache=False)

    y_prefill, k_cached, v_cached = model(
        x[:, :prefill_len, :], past_kv=None, use_cache=True
    )
    # Standard forward and prefill produce equivalent outputs
    torch.testing.assert_close(y[:, :prefill_len, :], y_prefill)

    # Prefill returns K and V caches with the expected shapes.
    assert k_cached is not None
    assert v_cached is not None
    assert k_cached.shape == torch.Size([B, H, prefill_len, D_H])
    assert v_cached.shape == torch.Size([B, H, prefill_len, D_H])

    # Decode
    for token in range(prefill_len, T):
        past_kv = (k_cached, v_cached)
        y_last_token, updated_k_cached, updated_v_cached = model(
            x[:, token : token + 1, :], past_kv=past_kv, use_cache=True
        )  # # x[:, token, :] gives a 2D tensor instead of 3D!

        # Cached and uncached decoding numerical equivalence
        torch.testing.assert_close(y_last_token, y[:, token : token + 1, :])

        k_cache_length_increase = updated_k_cached.shape[-2] - k_cached.shape[-2]
        v_cache_length_increase = updated_v_cached.shape[-2] - v_cached.shape[-2]

        # Each decoding step increases the cache length by exactly one
        assert k_cache_length_increase == 1
        assert v_cache_length_increase == 1
        k_cached, v_cached = updated_k_cached, updated_v_cached
