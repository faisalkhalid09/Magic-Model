"""
RTX 4050 Laptop GPU Optimization Configuration
This module contains optimized settings for training MAGIC on RTX 4050
"""
import torch

class GPUOptimizer:
    """Optimization settings for RTX 4050 Laptop GPU (6GB VRAM, compute 8.9)"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_memory_gb = 6.0
        self.compute_capability = (8, 9)
        
    def configure_optimizations(self):
        """Apply optimal CUDA and PyTorch settings"""
        if not torch.cuda.is_available():
            print("⚠️ CUDA not available, running on CPU")
            return
        
        print("🔧 Configuring GPU optimizations for RTX 4050...")
        
        # Enable TensorFloat32 for faster computation on Ampere+ GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("✓ Enabled TensorFloat32 (TF32) for faster matmul")
        
        # Enable cuDNN benchmarking for optimal convolution algorithms
        torch.backends.cudnn.benchmark = True
        print("✓ Enabled cuDNN auto-tuner for optimal performance")
        
        # Deterministic mode OFF for better performance (enable for reproducibility)
        torch.backends.cudnn.deterministic = False
        
        # Set memory allocator settings for better memory management
        # Use expandable segments to reduce fragmentation
        try:
            torch.cuda.memory.set_per_process_memory_fraction(0.95, 0)
            print("✓ Set memory fraction to 95% for training")
        except:
            pass
        
        print("✓ GPU optimization complete")
        
    def get_recommended_settings(self):
        """Return recommended training settings based on GPU specs"""
        return {
            # Mixed precision settings
            "use_amp": True,  # Automatic Mixed Precision
            "dtype": "bfloat16",  # BF16 supported on compute 8.9
            
            # Memory optimization
            "gradient_checkpointing": True,  # Save memory at cost of recomputation
            "max_batch_size": 4,  # Conservative for 6GB VRAM
            "gradient_accumulation_steps": 4,  # Effective batch size = 16
            
            # Sequence length (adjust based on model size)
            "max_seq_length": 2048,  # Can be increased if memory allows
            
            # Optimization
            "optimizer": "adamw_torch_fused",  # Fused optimizer for speed
            "learning_rate": 5e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            
            # Scheduler
            "lr_scheduler_type": "cosine",
            
            # Checkpointing
            "save_strategy": "steps",
            "save_steps": 500,
            "save_total_limit": 3,
            
            # Logging
            "logging_steps": 50,
            "eval_steps": 500,
            
            # Training stability
            "max_grad_norm": 1.0,  # Gradient clipping
            "fp16": False,  # Use bf16 instead
            "bf16": True,
        }
    
    def estimate_memory_usage(self, model_params_millions, batch_size, seq_length):
        """Estimate GPU memory usage"""
        # Rough estimation formula
        # Memory ≈ Model params * 4 bytes + Activations + Gradients + Optimizer states
        
        model_memory_gb = (model_params_millions * 4) / 1024  # Model weights
        optimizer_memory_gb = model_memory_gb * 2  # Adam optimizer states
        
        # Activation memory (very rough estimate)
        activation_memory_gb = (batch_size * seq_length * 512 * 4) / (1024**3)
        
        total_gb = model_memory_gb + optimizer_memory_gb + activation_memory_gb
        
        print(f"\n📊 Memory Estimation:")
        print(f"  Model weights: {model_memory_gb:.2f} GB")
        print(f"  Optimizer states: {optimizer_memory_gb:.2f} GB")
        print(f"  Activations: {activation_memory_gb:.2f} GB")
        print(f"  Total estimated: {total_gb:.2f} GB")
        print(f"  Available VRAM: {self.gpu_memory_gb:.2f} GB")
        
        if total_gb > self.gpu_memory_gb:
            print(f"  ⚠️ WARNING: May exceed VRAM! Consider:")
            print(f"     - Reduce batch size")
            print(f"     - Enable gradient checkpointing")
            print(f"     - Reduce sequence length")
        else:
            print(f"  ✓ Should fit in VRAM with {self.gpu_memory_gb - total_gb:.2f} GB headroom")
        
        return total_gb

def apply_rtx4050_optimizations():
    """Main function to apply all RTX 4050 optimizations"""
    optimizer = GPUOptimizer()
    optimizer.configure_optimizations()
    
    print("\n" + "="*60)
    print("RECOMMENDED TRAINING SETTINGS")
    print("="*60)
    
    settings = optimizer.get_recommended_settings()
    for key, value in settings.items():
        print(f"  {key}: {value}")
    
    return optimizer, settings

if __name__ == "__main__":
    optimizer, settings = apply_rtx4050_optimizations()
    
    # Example memory estimation for a small MAGIC model
    print("\n" + "="*60)
    optimizer.estimate_memory_usage(
        model_params_millions=100,  # Adjust based on actual model
        batch_size=settings["max_batch_size"],
        seq_length=settings["max_seq_length"]
    )
    print("="*60)
