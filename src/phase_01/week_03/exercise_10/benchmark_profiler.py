# benchmark_profiler.py

# Does PyTorch perform hidden memory copies when attention consumes
# non-contiguous KV-cache views?

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from src.phase_01.week_03.exercise_10.kv_cache import KVCache

B = 8
H = 12
D_H = 64
T = 512
T_MAX = 1024
dtype = torch.float32
device = "cuda" if torch.cuda.is_available() else "cpu"

initial_K = torch.rand(size=(B, H, T, D_H), dtype=dtype, device=device)
initial_V = torch.rand(size=(B, H, T, D_H), dtype=dtype, device=device)

cache = KVCache(B, H, T_MAX, D_H, initial_K.device, dtype)
cache.append(initial_K, initial_V)

K_view, V_view = cache.get()

K_contiguous = K_view.contiguous()
V_contiguous = V_view.contiguous()

print(K_view.shape)
# K_view is a slice of complete K cache (T_MAX = 1024),
# therefore it's stride is the same as the complete preallocated K cache
print(K_view.stride())  # (H * T_MAX * D_H, T_MAX * D_H, D_H, 1)
print(K_view.is_contiguous())

print(K_contiguous.shape)
print(K_contiguous.stride())
print(K_contiguous.is_contiguous())

Q_new = torch.randn(B, H, 1, D_H, device=device, dtype=dtype)


@torch.inference_mode()
def decode_attention(Q, K, V):
    scores = (Q @ K.transpose(-2, -1)) / (Q.shape[-1] ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return weights @ V


torch.testing.assert_close(
    decode_attention(Q_new, K_view, V_view),
    decode_attention(Q_new, K_contiguous, V_contiguous),
)

num_warmup = 20
for _ in range(num_warmup):
    decode_attention(Q_new, K_view, V_view)
    decode_attention(Q_new, K_contiguous, V_contiguous)

torch.cuda.synchronize()

print("\n*** Profiler output for non-contiguous KV-cache views ***\n")
with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with record_function("decode_attention"):
        output = decode_attention(Q_new, K_view, V_view)

    torch.cuda.synchronize()

print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=30,
    )
)

print("\n*** Profiler output for contiguous KV-cache views ***\n")
with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with record_function("decode_attention"):
        output = decode_attention(Q_new, K_contiguous, V_contiguous)

    torch.cuda.synchronize()

print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=30,
    )
)

# The profiler shows essentially the same operations for contiguous and non-contiguous
# KV-cache tensors in our tested configuration.
#
# There is no trace of
# - aten::contiguous
# - aten::clone
# - aten::copy_
#
# This suggests that PyTorch's matmul implementation can directly consume our strided
# KV-cache views without explicitly materializing contiguous copies.
#
# This observation is specific to our tensor shapes, strides, operations and execution
# backend. It is not a general guarantee for all non-contiguous tensors.
#
# # DO NOT ADD .contiguous() to KV-cache retrieval unnecessarily. It would introduce
# # an additional allocation and memory copy without demonstrated performance benefit.
#
# The important observation is that non-contiguous inputs do not appear to introduce
# a significant performance penalty in this experiment.
