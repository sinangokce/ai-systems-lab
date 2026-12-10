# simple_profile_example.py

import time

import torch

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

num_warmup = 20
num_iterations = 100

# Warm-up
for _ in range(num_warmup):
    c = a @ b

torch.cuda.synchronize()

# Benchmark A: CPU wall-clock timing

# time.perf_counter() measures elapsed time from the CPU's perspective.
start = time.perf_counter()

for _ in range(num_iterations):
    c = a @ b

torch.cuda.synchronize()
# Synchronizing inside the loop forces the CPU to wait after every submission.
# Synchronizing outside allows the CPU to submit subsequent operations while
# the GPU is still executing previous ones.

end = time.perf_counter()

cpu_time_ms = (end - start) * 1000 / num_iterations
# Averaging does not eliminate outliers.
# This is why rigorous benchmarks often report the median, percentiles and standard dev
# in addition to the mean.

# Benchmark B: CUDA event timing

# CUDA events instead record timestamps when the GPU reaches specific points in a CUDA
# stream.
start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

start_event.record()

for _ in range(num_iterations):
    c = a @ b

end_event.record()
torch.cuda.synchronize()

gpu_time_ms = start_event.elapsed_time(end_event) / num_iterations

print(f"CPU wall-clock: {cpu_time_ms:.4f} ms")
print(f"CUDA events:    {gpu_time_ms:.4f} ms")
