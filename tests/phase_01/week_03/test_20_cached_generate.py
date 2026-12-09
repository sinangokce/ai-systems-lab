# test_20_cached_generate.py


import pytest
import torch

from src.phase_01.week_02.exercise_09 import config
from src.phase_01.week_03.exercise_10.cached_generate import generate_cached
from src.phase_01.week_03.exercise_10.cached_gpt import CachedGPTModule

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")


@pytest.mark.parametrize("device", DEVICES)
def test_cached_txt_generation(device):
    B, T, V = 2, 4, config.VOCAB_SIZE
    CONTEXT_LENGTH = config.CONTEXT_LENGTH

    model = CachedGPTModule(config).to(device).eval()
    input_ids = torch.randint(high=V, size=(B, T), device=device)

    max_new_tokens_allowed = int(CONTEXT_LENGTH - T)

    # Generation stops at the maximum context length.
    max_new_tokens = max_new_tokens_allowed + 1
    output = generate_cached(model, input_ids, max_new_tokens, config)
    assert output.shape == torch.Size([B, CONTEXT_LENGTH])

    max_new_tokens = max_new_tokens_allowed
    output = generate_cached(model, input_ids, max_new_tokens, config)

    # Returned sequence has the correct length and preserves the original prompt.
    assert output.shape == torch.Size([B, T + max_new_tokens])
    torch.testing.assert_close(output[:, :T], input_ids)

    # Requesting zero new tokens returns the original input
    max_new_tokens = 0
    output = generate_cached(model, input_ids, max_new_tokens, config)
    torch.testing.assert_close(output, input_ids)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_cached_uncached_generation_equivalence(device):
    B, T = 2, 4
    max_new_tokens = 10

    model = CachedGPTModule(config).to(device).eval()

    input_ids = torch.randint(
        high=config.VOCAB_SIZE,
        size=(B, T),
        device=device,
    )

    # Uncached generation
    output_uncached = input_ids.clone()

    for _ in range(max_new_tokens):
        logits = model(output_uncached)

        next_token = torch.argmax(
            logits[:, -1, :],
            dim=-1,
            keepdim=True,
        )

        output_uncached = torch.cat([output_uncached, next_token], dim=1)

    # Cached generation
    output_cached = generate_cached(model, input_ids, max_new_tokens, config)

    assert torch.equal(output_cached, output_uncached)
