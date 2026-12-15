# gpu_properties.py

import torch


def inspect_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)

    print("=== Software environment ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA version: {torch.version.cuda}")

    print("\n=== GPU architecture ===")
    print(f"Device: {properties.name}")
    print(f"Compute capability: {properties.major}.{properties.minor}")
    print(f"Number of SMs: {properties.multi_processor_count}")
    print(f"Global memory: {properties.total_memory / 2**30:.2f} GiB")

    print("\n=== Additional hardware properties ===")

    attributes = [
        "warp_size",
        "max_threads_per_block",
        "max_threads_per_multi_processor",
        "max_blocks_per_multi_processor",
        "regs_per_block",
        "regs_per_multiprocessor",
        "shared_memory_per_block",
        "shared_memory_per_block_optin",
        "shared_memory_per_multiprocessor",
        "L2_cache_size",
    ]

    for attribute in attributes:
        value = getattr(properties, attribute, None)

        if value is not None:
            print(f"{attribute}: {value}")
        else:
            print(f"{attribute}: Not exposed by PyTorch")

    print("\n=== Raw device properties ===")
    print(properties)


if __name__ == "__main__":
    inspect_gpu()
