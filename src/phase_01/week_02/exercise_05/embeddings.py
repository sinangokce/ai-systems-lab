# embeddings.py

import torch


class TokenPositionEmbedding(torch.nn.Module):
    def __init__(
        self, vocab_size: int, embedding_dim: int, context_length: int
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.context_length = context_length

        self.token_embedder = torch.nn.Embedding(self.vocab_size, self.embedding_dim)

        self.position_embedder = torch.nn.Embedding(
            self.context_length, self.embedding_dim
        )

    def forward(
        self, token_ids: torch.Tensor, position_offset: int = 0
    ) -> torch.Tensor:
        # token_ids.shape == (B, T)

        if position_offset < 0:
            raise ValueError("Position offset must be non-negative.")

        _, seq_length = token_ids.shape
        # Context boundary must be respected
        if seq_length + position_offset > self.context_length:
            raise ValueError("Context length exceeded.")

        # token_embeddings.shape == (B, seq_length, embedding_dim)
        token_embeddings = self.token_embedder(token_ids)

        # Prefer device=token_ids.device to device=self.device
        # It's more robust when you first initialize the model on CPU or GPU and
        # you decide to move it to GPU or CPU.
        # With device=token_ids.device, it derives the device from the input
        position_indices = torch.arange(
            position_offset, position_offset + seq_length, device=token_ids.device
        )
        # position_embeddings.shape == (seq_length, embedding_dim)
        position_embeddings = self.position_embedder(position_indices)

        # token_embeddings and position_embeddings can be added thanks to broadcasting

        # Return shape: (B, T, embedding_dim)
        return token_embeddings + position_embeddings
