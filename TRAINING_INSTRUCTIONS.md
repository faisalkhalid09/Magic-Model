# How to Reproduce MAGIC Training

**Model**: MAGIC (Memory Augmented Generally Intelligent Cognition)  
**Author**: Faisal  
**Hardware**: RTX 4050 Laptop GPU (6GB VRAM)

---

## System Requirements

### Hardware
- **GPU**: NVIDIA GPU with 6GB+ VRAM (tested on RTX 4050)
- **RAM**: 16GB+ system memory
- **Storage**: 5GB free disk space
- **OS**: Windows/Linux with CUDA support

### Software
- Python 3.8 or higher
- CUDA 11.6+ (for GPU training)
- PyTorch 2.0+

---

## Installation

### Step 1: Verify Files

Ensure you have these files:
```
MAGIC/
├── train_magic_improved.py (training script)
├── magic_config.yaml (model configuration)
├── Magic-Base-Data.json (dataset - 11,010 samples)
├── modeling_magic.py (MAGIC architecture)
└── requirements.txt (dependencies)
```

### Step 2: Install Dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas scikit-learn joblib pyyaml
```

**Or use requirements file**:
```bash
pip install -r requirements.txt
```

### Step 3: Verify GPU

```bash
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
```

**Expected output**:
```
CUDA Available: True
Device: NVIDIA GeForce RTX 4050 Laptop GPU
```

---

## Training

### Quick Start (1 Command)

```bash
python train_magic_improved.py
```

**That's it!** Training will:
1. Load Magic-Base-Data.json (11,010 samples)
2. Create TF-IDF features (256D)
3. Train MAGIC model (1 epoch, ~16 seconds)
4. Save best model to `magic_outputs/`

### Expected Output

```
======================================================================
MAGIC IMPROVED TRAINING
======================================================================

[Config] Device: cuda
[Config] Batch size: 4
[Config] Gradient accumulation: 4
[Config] Effective batch: 16
[Config] Learning rate: 0.0002
[Config] Epochs: 1

...

======================================================================
EPOCH 1 RESULTS
======================================================================
Train Loss: 8.92 | Train Acc: 0.04
Val Loss:   8.78 | Val Acc:   0.09
Time: 5.7s
✓ Best model saved (val_loss=8.78)

======================================================================
TRAINING COMPLETE
======================================================================
Best val loss: 8.7778
Final val accuracy: 0.0908
Total time: 0.2 minutes

Outputs saved to: magic_outputs/
```

### Training Time
- **1 epoch**: ~16 seconds
- **5 epochs**: ~1-2 minutes
- **10 epochs**: ~3 minutes

---

## Testing

### Run Chat Interface Test

```bash
python test_magic_model.py
```

**Expected**:
```
======================================================================
MAGIC MODEL - CHAT TEST
======================================================================

...

✅ ALL TESTS PASSED!
   - 10/10 responses generated successfully  
   - No dimension errors
   - Average response time: 0.011s

✅ MAGIC model ready for deployment!
```

---

## Configuration Options

Edit `train_magic_improved.py` to customize training:

```python
CONFIG = {
    "epochs": 1,                      # Number of epochs
    "batch_size": 4,                  # Batch size
    "gradient_accumulation_steps": 4, # Effective batch = batch_size * this
    "learning_rate": 2e-4,            # Learning rate
    "weight_decay": 0.01,             # Weight decay
    "warmup_steps": 100,              # LR warmup steps
    "early_stopping_patience": 3,     # Early stopping patience
    "val_split": 0.1,                 # Validation split (10%)
}
```

---

## Output Files

After training, `magic_outputs/` contains:

### Model Checkpoints
- `best_model.pt` - MAGIC transformer (best validation loss)
- `best_input_proj.pt` - Input projection layer (256→512)
- `best_lm_head.pt` - Language model head (512→8337)
- `model_ep1.pt` - Epoch 1 checkpoint

### Preprocessors
- `text_vectorizer.joblib` - TF-IDF vectorizer (256 features)
- `scaler.joblib` - StandardScaler for features
- `label_encoder.joblib` - Label encoder (8,337 classes)
- `preprocessors.joblib` - All preprocessors bundled

### Logs
- `training_summary.json` - Complete training metrics
- `chat_test_results.json` - Chat interface test results (after testing)

---

## Troubleshooting

### Issue: CUDA Out of Memory
**Solution**: Reduce batch size
```python
"batch_size": 2,  # Instead of 4
```

### Issue: Slow Training
**Solution**: Ensure GPU is being used
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Issue: Import Error for modeling_magic
**Solution**: Ensure `modeling_magic.py` is in same directory
```bash
ls modeling_magic.py  # Should exist
```

### Issue: Dataset Not Found
**Solution**: Ensure `Magic-Base-Data.json` is in same directory
```bash
ls Magic-Base-Data.json  # Should exist
```

---

## Customization

### Train for More Epochs

```python
# In train_magic_improved.py, line 20
"epochs": 10,  # Change from 1 to 10
```

### Use Different Dataset

```python
# In train_magic_improved.py, line 16  
"data_path": "your_dataset.json",
```

**Dataset format** (JSON):
```json
[
  {"input": "question text", "output": "response text"},
  {"input": "another question", "output": "another response"},
  ...
]
```

### Adjust Learning Rate

```python
# In train_magic_improved.py, line 23
"learning_rate": 3e-4,  # Higher LR
```

---

## Validation

### Verify Model Works

```bash
python -c "
import torch
import joblib

# Load model
model = torch.load('magic_outputs/best_model.pt')
print(f'✓ Model loaded: {len(model)} state dict keys')

# Load preprocessors  
vectorizer = joblib.load('magic_outputs/text_vectorizer.joblib')
print(f'✓ Vectorizer loaded: {vectorizer.max_features} features')
"
```

### Check Training Metrics

```bash
python -c "
import json
with open('magic_outputs/training_summary.json') as f:
    summary = json.load(f)
print(f\"Val Accuracy: {summary['final_val_acc']:.4f}\")
print(f\"Val Loss: {summary['best_val_loss']:.4f}\")
"
```

---

## Performance Benchmarks

**RTX 4050 (6GB VRAM)**:
- Training: ~16 seconds/epoch
- Inference: ~0.011s/question
- Memory: ~4GB VRAM used

**RTX 3090 (24GB VRAM)** (estimated):
- Training: ~10 seconds/epoch  
- Inference: ~0.005s/question

---

## FAQ

**Q: How long does training take?**  
A: ~16 seconds for 1 epoch on RTX 4050

**Q: Can I train on CPU?**  
A: Yes, but it will be much slower (~10-20x)

**Q: What's the minimum VRAM needed?**  
A: 4GB VRAM (tested on 6GB RTX 4050)

**Q: Can I use a different dataset?**  
A: Yes, just format as JSON with "input" and "output" keys

**Q: How do I improve accuracy?**  
A: Train for more epochs (5-10) or use larger batch size

---

## Support

For issues or questions:
1. Check this guide first
2. Review `EVALUATION_REPORT.md` for methodology
3. Check training logs in `training_summary.json`

---

*Last Updated: December 26, 2025*  
*Author: Faisal*  
*Hardware: RTX 4050 Laptop GPU*
