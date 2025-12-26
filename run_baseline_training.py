"""
Baseline Training Runner for MAGIC Model
Trains the model on Magic-Base-Data.json for 1 epoch without modifications
"""
import os
import sys
import json
import time
import subprocess
from datetime import datetime
from pathlib import Path

# Import GPU optimizer
from gpu_optimizer import apply_rtx4050_optimizations

def main():
    print("="*60)
    print("BASELINE TRAINING EXECUTION")
    print("="*60)
    
    # Apply GPU optimizations
    print("\n[1/5] Applying RTX 4050 optimizations...")
    optimizer, settings = apply_rtx4050_optimizations()
    
    # Verify config files exist
    print("\n[2/5] Verifying configuration files...")
    magic_cfg = "magic_config.yaml"
    run_cfg = "baseline_train_config.json"
    
    if not os.path.exists(magic_cfg):
        print(f"❌ Error: {magic_cfg} not found!")
        sys.exit(1)
    
    if not os.path.exists(run_cfg):
        print(f"❌ Error: {run_cfg} not found!")
        sys.exit(1)
    
    if not os.path.exists("Magic-Base-Data.json"):
        print("❌ Error: Magic-Base-Data.json not found!")
        sys.exit(1)
    
    print(f"✓ MagicConfig: {magic_cfg}")
    print(f"✓ Run Config: {run_cfg}")
    print(f"✓ Dataset: Magic-Base-Data.json (11,010 samples)")
    
    # Prepare logging
    print("\n[3/5] Setting up logging...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"baseline_training_{timestamp}.log"
    
    # Create baseline output directory
    baseline_dir = Path("baseline_outputs")
    baseline_dir.mkdir(exist_ok=True)
    
    print(f"✓ Log file: {log_file}")
    print(f"✓ Output directory: {baseline_dir}")
    
    # Run training
    print("\n[4/5] Starting baseline training...")
    print("="*60)
    print("TRAINING IN PROGRESS - This will take 2-4 hours")
    print("="*60)
    
    start_time = time.time()
    
    # Build command
    python = sys.executable or "python"
    cmd = [
        python,
        "magic_trainer.py",
        "--run-training",
        "--magic_cfg", magic_cfg,
        "--run_cfg", run_cfg
    ]
    
    print(f"\nCommand: {' '.join(cmd)}\n")
    
    # Run with output capture
    try:
        with open(log_file, 'w') as log:
            log.write(f"Baseline Training Started: {datetime.now()}\n")
            log.write(f"Command: {' '.join(cmd)}\n")
            log.write("="*60 + "\n\n")
            log.flush()
            
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            # Stream output to both console and log file
            for line in process.stdout:
                print(line, end='')
                log.write(line)
                log.flush()
            
            process.wait()
            
            if process.returncode != 0:
                print(f"\n❌ Training failed with exit code {process.returncode}")
                sys.exit(process.returncode)
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Training interrupted by user")
        process.terminate()
        sys.exit(1)
    
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    end_time = time.time()
    duration = end_time - start_time
    
    # Training complete
    print("\n" + "="*60)
    print("BASELINE TRAINING COMPLETE")
    print("="*60)
    print(f"Duration: {duration/3600:.2f} hours ({duration/60:.1f} minutes)")
    
    # Move/rename checkpoints with baseline_ prefix
    print("\n[5/5] Organizing baseline checkpoints...")
    
    checkpoint_mappings = {
        "MAGIC/model_ep1.pt": "baseline_magic_checkpoint.pt",
        "MAGIC/input_proj_ep1.pt": "baseline_input_proj.pt",
        "MAGIC/lm_head_ep1.pt": "baseline_lm_head.pt",
        "MAGIC/scaler.joblib": "baseline_scaler.joblib",
        "MAGIC/label_encoder.joblib": "baseline_label_encoder.joblib",
        "MAGIC/preprocessors.joblib": "baseline_preprocessors.joblib"
    }
    
    moved_files = []
    for src, dst in checkpoint_mappings.items():
        if os.path.exists(src):
            dst_path = baseline_dir / dst
            os.rename(src, str(dst_path))
            print(f"✓ Saved: {dst_path}")
            moved_files.append(str(dst_path))
        else:
            print(f"⚠️ Not found: {src}")
    
    # Save training summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "dataset": "Magic-Base-Data.json",
        "samples": 11010,
        "epochs": 1,
        "batch_size": 4,
        "device": "cuda",
        "duration_seconds": duration,
        "duration_hours": duration/3600,
        "log_file": log_file,
        "checkpoints": moved_files
    }
    
    summary_path = baseline_dir / "baseline_training_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Training summary: {summary_path}")
    
    # Save config snapshot
    import shutil
    shutil.copy(magic_cfg, baseline_dir / "baseline_config_snapshot.yaml")
    print(f"✓ Config snapshot: {baseline_dir / 'baseline_config_snapshot.yaml'}")
    
    print("\n" + "="*60)
    print("✓ BASELINE TRAINING ARTIFACTS READY")
    print("="*60)
    print(f"\nNext steps:")
    print(f"1. Test with: python test_baseline_chat.py")
    print(f"2. Review training log: {log_file}")
    print(f"3. Check outputs in: {baseline_dir}/")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
