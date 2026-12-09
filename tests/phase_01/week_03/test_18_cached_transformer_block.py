# test_18_cached_transformer_block.py

import pytest
import torch

from src.phase_01.week_03.exercise_10.cached_transformer_block import (
    CachedTransformerBlock,
)
from src.phase_01.week_03.exercise_10.kv_cache import KVCache

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_cached_transformer_block(device):
    B, H, T, D = 2, 4, 64, 12
    D_H = D // H
    max_seq_len = 128

    x = torch.randn(B, T, D, device=device)
    cache = KVCache(B, H, max_seq_len, D_H, device, dtype=x.dtype)

    transformer_block = CachedTransformerBlock(D, H).to(device).eval()

    output_uncached: torch.Tensor = transformer_block(x, cache=None)

    # Uncached forward preserves the expected output shape
    assert output_uncached.shape == torch.Size([B, T, D])

    # Prefill
    prefill_len = 16
    output_prefill: torch.Tensor = transformer_block(x[:, :prefill_len, :], cache=cache)

    torch.testing.assert_close(output_prefill, output_uncached[:, :prefill_len, :])

    # Decoding
    for token in range(prefill_len, T):
        previous_cache_len = cache.cache_length

        output_new = transformer_block(x[:, token : token + 1, :], cache=cache)

        # Each new single-token decoding produces a tensor of shape B,1,D
        assert output_new.shape == torch.Size([B, 1, D])

        # Every single-token cached decoding output matches
        # its corresponding uncached output.
        torch.testing.assert_close(output_new, output_uncached[:, token : token + 1, :])

        current_cache_len = cache.cache_length
        # Cache length increases by 1
        assert current_cache_len - previous_cache_len == 1

        output_prefill = torch.cat([output_prefill, output_new], dim=1)

    torch.testing.assert_close(output_prefill, output_uncached)
