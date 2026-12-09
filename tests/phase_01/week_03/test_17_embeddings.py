# test_17_embeddings.py

import pytest
import torch

from src.phase_01.week_02.exercise_05.embeddings import TokenPositionEmbedding

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")


@pytest.mark.parametrize("device", DEVICES)
def test_embeddings_with_position_offset(device: str):
    B, T, V, context_len, D = 4, 32, 128, 64, 128
    positional_embeddings_layer = TokenPositionEmbedding(V, D, context_len).to(device)

    token_ids = torch.arange(B * T, device=device).view(B, T)

    # Invalid position ranges
    with pytest.raises(ValueError):
        positional_embeddings_layer(token_ids, position_offset=-1)

    with pytest.raises(ValueError):
        positional_embeddings_layer(token_ids, position_offset=context_len)

    embeddings_full = positional_embeddings_layer(token_ids)
    embeddings_full_with_pos_offset_0 = positional_embeddings_layer(
        token_ids, position_offset=0
    )

    # Default position_offset=0 preserves existing embedding behavior.
    torch.testing.assert_close(embeddings_full, embeddings_full_with_pos_offset_0)

    # Multi-token input with a nonzero offset
    torch.testing.assert_close(
        positional_embeddings_layer(token_ids[:, 10:15], position_offset=10),
        embeddings_full[:, 10:15, :],
    )

    # Prefill
    prefill_len = 6
    embeddings_prefill = positional_embeddings_layer(
        token_ids[:, :prefill_len], position_offset=0
    )

    # Decoding
    position_offset = prefill_len
    for token in range(prefill_len, T):
        embeddings_new = positional_embeddings_layer(
            token_ids[:, token : token + 1], position_offset=position_offset
        )

        # Each single-token embedding has shape B,1,D
        assert embeddings_new.shape == torch.Size([B, 1, D])

        embeddings_prefill = torch.cat([embeddings_prefill, embeddings_new], dim=1)
        position_offset += 1

    # Final constructed embeddings_prefill is equivalent to embeddings_full
    torch.testing.assert_close(embeddings_full, embeddings_prefill)
