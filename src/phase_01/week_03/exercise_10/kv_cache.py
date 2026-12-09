# kv_cache.py

import torch


class KVCache:
    def __init__(
        self,
        B: int,
        H: int,
        max_seq_length: int,
        D_H: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.K_storage = torch.empty(
            B, H, max_seq_length, D_H, device=device, dtype=dtype
        )
        self.V_storage = torch.empty(
            B, H, max_seq_length, D_H, device=device, dtype=dtype
        )
        self.max_seq_length = max_seq_length
        self.cache_length = 0

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """
        k is the key tensor of shape (B,H,T_new,D_H)
        v is the key tensor of shape (B,H,T_new,D_H)
        """
        T_new = k.shape[2]
        new_cache_length = self.cache_length + T_new
        if new_cache_length > self.max_seq_length:
            raise ValueError(
                f"Allowed max_seq_length ({self.max_seq_length}) can't be exceeded"
            )

        # slice assignment (self.cache_length:new_cache_length)
        # writes the incoming elements directly into previously allocated storage
        # without copying previous elements
        self.K_storage[:, :, self.cache_length : new_cache_length, :] = k
        self.V_storage[:, :, self.cache_length : new_cache_length, :] = v

        self.cache_length = new_cache_length

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.K_storage[:, :, : self.cache_length, :], self.V_storage[
            :, :, : self.cache_length, :
        ]

    def reset(self) -> None:
        # self.K_storage = torch.empty_like(self.K_storage)
        # self.V_storage = torch.empty_like(self.V_storage)
        # # No need for the below lines because they allocate new tensor storage.
        self.cache_length = 0
        # # New entries overwrite old entries.
