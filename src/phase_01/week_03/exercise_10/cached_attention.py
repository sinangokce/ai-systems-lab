# cached_attention.py

import torch


class CachedAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Q,K,V projection matrices (weights)
        self.W_query = torch.nn.Linear(d_model, d_model)
        self.W_key = torch.nn.Linear(d_model, d_model)
        self.W_value = torch.nn.Linear(d_model, d_model)

        # Output projection
        # Not strictly necessary but commonly used in many LLM architectures
        # It allows the model to mix and transform information
        # from different heads after concatenation
        self.W_output = torch.nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
        B, T, D = x.shape
        if T < 1:
            raise ValueError("Sequence must contain at least 1 token.")

        device = x.device
        H = self.num_heads
        D_H = self.head_dim

        # Projected Q tensor
        Q: torch.Tensor = self.W_query(x)  # shape = (B,T,D)
        # Q = | q_00 q_01 q_02 q_03 q_04 q_05 |
        #     | q_10 q_11 q_12 q_13 q_14 q_15 |
        # Projected K tensor
        K: torch.Tensor = self.W_key(x)  # shape = (B,T,D)
        # K = | k_00 k_01 k_02 k_03 k_04 k_05 |
        #     | k_10 k_11 k_12 k_13 k_14 k_15 |
        # Projected V tensor
        V: torch.Tensor = self.W_value(x)  # shape = (B,T,D)
        # V = | v_00 v_01 v_02 v_03 v_04 v_05 |
        #     | v_10 v_11 v_12 v_13 v_14 v_15 |

        # Split into attention heads
        # Each head generates a projection matrix with D_H dimension

        # Insert the extra dimension for number of heads (H)
        # View operations NEVER allocate new storage
        Q = Q.view(B, T, H, D_H)
        K = K.view(B, T, H, D_H)
        V = V.view(B, T, H, D_H)
        # Ensure semantic meaning
        # Transpose operations NEVER allocate new storage
        Q = Q.transpose(1, 2)  # shape = (B,H,T,D_H)
        # Q_head0 = | q_00 q_01 |, Q_head1 = | q_02 q_03 |, Q_head2 = | q_04 q_05 |
        #           | q_10 q_11 |            | q_12 q_13 |            | q_14 q_15 |
        K = K.transpose(1, 2)  # shape = (B,H,T,D_H)
        # K_head0 = | k_00 k_01 |, K_head1 = | k_02 k_03 |, K_head2 = | k_04 k_05 |
        #           | k_10 k_11 |            | k_12 k_13 |            | k_14 k_15 |
        V = V.transpose(1, 2)  # shape = (B,H,T,D_H)
        # V_head0 = | v_00 v_01 |, V_head1 = | v_02 v_03 |, Q_head2 = | v_04 v_05 |
        #           | v_10 v_11 |            | v_12 v_13 |            | v_14 v_15 |

        if past_kv is not None:
            if T != 1:
                raise ValueError(
                    "Expected incoming sequence length T == 1 when past_kv is provided."
                )
            past_k, past_v = past_kv[0], past_kv[1]
            # Dynamic cache with torch.cat
            K = torch.cat(
                [past_k, K], dim=-2
            )  # # last key is appended over the token dim (-2)
            V = torch.cat(
                [past_v, V], dim=-2
            )  # # last value is appended over the token dim (-2)

        # Apply scaled dot-product causal attention
        # New memory allocation for Attention scores
        attn_scores: torch.Tensor = Q @ K.transpose(-2, -1)
        attn_scores = attn_scores / D_H**0.5

        # # Causality mask is not applied during single-token cached decoding.
        # # The last token attends to every other tokens and to itself.
        if T > 1:
            upper_mask = torch.triu(
                torch.ones(
                    T,
                    T,
                    dtype=torch.bool,  # masked_fill requires bool
                    device=device,
                ),
                diagonal=1,
            )
            attn_scores = attn_scores.masked_fill(upper_mask, -torch.inf)

        A: torch.Tensor = torch.softmax(
            attn_scores, dim=-1
        )  # shape = (B, H, T_q, T_kv)

        # Merge attention heads
        output: torch.Tensor = (
            A @ V
        )  # shape = (B,H,T,D_H), stride = (H*T*D_H, T*D_H, D_H, 1)
        # Ensure semantic meaning
        output = output.transpose(
            1, 2
        )  # shape = (B,T,H,D_H), stride = (H*T*D_H, D_H, T*D_H , 1)
        # Merge split outputs from each head
        # contiguous() allocates new memory for output
        # However, during single-token decoding (T=1),
        # transposing the head and token dimensions can preserve contiguity
        # because the token dimension has size 1
        output = output.contiguous().view(B, T, D)  # shape = (B,T,D)

        if use_cache:
            return self.W_output(output), K, V
        else:
            return self.W_output(output)
