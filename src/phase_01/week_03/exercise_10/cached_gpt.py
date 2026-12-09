# cached_gpt.py

import torch

from src.phase_01.week_02.exercise_05.embeddings import TokenPositionEmbedding
from src.phase_01.week_02.exercise_08.layer_norm import MyLayerNorm
from src.phase_01.week_03.exercise_10.cached_transformer_block import (
    CachedTransformerBlock,
    KVCache,
)


class CachedGPTModule(torch.nn.Module):
    def __init__(self, config) -> None:
        super().__init__()

        if config.MODEL_DIM % config.ATTENTION_HEADS != 0:
            raise ValueError(
                f"Model dimension ({config.MODEL_DIM}) "
                f"must be divisible by number of heads ({config.ATTENTION_HEADS})"
            )
        self.CONTEXT_LENGTH = config.CONTEXT_LENGTH

        self.token_embedder = TokenPositionEmbedding(
            config.VOCAB_SIZE, config.MODEL_DIM, config.CONTEXT_LENGTH
        )

        # Now each transformer block must additionally receive its cache
        # Therefore you must use ModuleList instead of Sequential !
        self.transformer_blocks = torch.nn.ModuleList(
            [
                CachedTransformerBlock(
                    config.MODEL_DIM,
                    config.ATTENTION_HEADS,
                    config.FFN_EXP_FACTOR,
                )
                for _ in range(config.TRANSFORMER_BLOCKS)
            ]
        )

        self.final_LN = MyLayerNorm(config.MODEL_DIM)
        self.output_projection = torch.nn.Linear(
            config.MODEL_DIM, config.VOCAB_SIZE, bias=False
        )

    def forward(
        self, input_ids: torch.Tensor, caches: list[KVCache] | None = None
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("Input IDs must have shape (B,T).")

        seq_length = input_ids.shape[1]

        if seq_length < 1:
            raise ValueError("Sequence must contain at least one token.")

        position_offset = 0

        if caches is not None:
            # Validate cache count
            if len(caches) != len(self.transformer_blocks):
                raise ValueError("Expected one cache per transformer block.")

            # Validate that every cache is an independent object
            if len({id(cache) for cache in caches}) != len(caches):
                raise ValueError("Layer caches must be independent")

            # Retrieve the common position offset
            position_offset = caches[0].cache_length

            # Validate all caches before modifying any of them
            for cache in caches:
                if cache.cache_length != position_offset:
                    raise ValueError("Layer caches are not synchronized.")

                if position_offset + seq_length > cache.max_seq_length:
                    raise ValueError("KV-cache capacity exceeded.")

            # Current implementation supports single-token decode
            if position_offset > 0 and seq_length != 1:
                raise ValueError("Cached decoding requires exactly one incoming token.")

        if not 1 <= seq_length + position_offset <= self.CONTEXT_LENGTH:
            raise ValueError(
                f"Sequence length must be between 1 and "
                f"{self.CONTEXT_LENGTH}, got {seq_length}"
            )

        x: torch.Tensor = self.token_embedder(
            input_ids, position_offset=position_offset
        )

        for block_idx, block in enumerate(self.transformer_blocks):
            kv_cache = caches[block_idx] if caches is not None else None
            x = block(x, cache=kv_cache)

        x = self.final_LN(x)
        logits = self.output_projection(x)

        return logits
