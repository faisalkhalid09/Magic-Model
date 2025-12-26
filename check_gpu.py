"""GPU and CUDA Environment Check for MAGIC Training"""
import torch
import sys

print("=" * 60)
print("GPU & CUDA ENVIRONMENT CHECK")
print("=" * 60)

# PyTorch version
print(f"\n✓ PyTorch version: {torch.__version__}")

# CUDA availability
cuda_available = torch.cuda.is_available()
print(f"\n{'✓' if cuda_available else '✗'} CUDA available: {cuda_available}")

if cuda_available:
    print(f"  - CUDA version: {torch.version.cuda}")
    print(f"  - cuDNN version: {torch.backends.cudnn.version()}")
    print(f"  - Device count: {torch.cuda.device_count()}")
    print(f"  - Current device: {torch.cuda.current_device()}")
    print(f"  - Device name: {torch.cuda.get_device_name(0)}")
    print(f"  - Device capability: {torch.cuda.get_device_capability(0)}")
    
    # Memory info
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  - Total GPU memory: {total_memory:.2f} GB")
    
    # Mixed precision support
    print(f"\n✓ Mixed Precision Support:")
    print(f"  - FP16 supported: Yes")
    
    # Check BF16 support
    if hasattr(torch.cuda, 'is_bf16_supported'):
        bf16_supported = torch.cuda.is_bf16_supported()
        print(f"  - BF16 supported: {bf16_supported}")
    else:
        # Manual check for Ampere or newer (compute capability >= 8.0)
        capability = torch.cuda.get_device_capability(0)
        bf16_supported = capability[0] >= 8
        print(f"  - BF16 supported: {bf16_supported} (based on compute capability {capability[0]}.{capability[1]})")
    
    # TensorFloat32
    print(f"  - TensorFloat32 (TF32) enabled: {torch.backends.cuda.matmul.allow_tf32}")
    
else:
    print("\n✗ CUDA is NOT available. Training will run on CPU (not recommended).")

# FlashAttention check
print(f"\n{'=' * 60}")
print("FLASHATTENTION CHECK")
print("=" * 60)
try:
    from flash_attn import flash_attn_func
    print("✓ FlashAttention is installed and available")
    import flash_attn
    print(f"  - FlashAttention version: {flash_attn.__version__}")
except ImportError as e:
    print("✗ FlashAttention is NOT installed")
    print(f"  - Error: {e}")
    print("  - Note: FlashAttention requires CUDA and compatible GPU")

# Transformer Performance settings
print(f"\n{'=' * 60}")
print("OPTIMIZATION SETTINGS")
print("=" * 60)
if cuda_available:
    print(f"✓ Recommended settings for RTX 4050:")
    print(f"  - Use mixed precision: FP16 or BF16")
    print(f"  - Enable TF32: torch.backends.cuda.matmul.allow_tf32 = True")
    print(f"  - Use gradient checkpointing for large models")
    print(f"  - Optimize batch size based on {total_memory:.2f} GB VRAM")

print("\n" + "=" * 60)
print("STATUS: Environment check complete")
print("=" * 60)
