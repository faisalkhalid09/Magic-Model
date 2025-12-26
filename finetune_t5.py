"""
Fine-Tune T5-Small on Magic-Base-Data
Uses Hugging Face Transformers with optimizations for RTX 4050 (6GB VRAM)
"""
import os
import json
import torch
from datasets import Dataset
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)

print("="*60)
print("T5-SMALL FINE-TUNING")
print("="*60)

# Check GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n[1/6] Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")

# Load model and tokenizer
print("\n[2/6] Loading T5-small model...")
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"✓ Model loaded: {total_params/1e6:.1f}M parameters")

# Load datasets
print("\n[3/6] Loading T5 datasets...")
with open("t5_dataset/train.json", "r", encoding="utf-8") as f:
    train_data = json.load(f)
with open("t5_dataset/val.json", "r", encoding="utf-8") as f:
    val_data = json.load(f)

print(f"✓ Train: {len(train_data)} samples")
print(f"✓ Val: {len(val_data)} samples")

# Convert to Hugging Face Dataset
train_dataset = Dataset.from_list(train_data)
val_dataset = Dataset.from_list(val_data)

# Tokenization function
def preprocess_function(examples):
    # Tokenize inputs
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=512,
        truncation=True,
        padding=False
    )
    
    # Tokenize targets
    labels = tokenizer(
        examples["target_text"],
        max_length=256,
        truncation=True,
        padding=False
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("\n[4/6] Tokenizing datasets...")
tokenized_train = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=train_dataset.column_names
)
tokenized_val = val_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=val_dataset.column_names
)
print("✓ Tokenization complete")

# Data collator
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

# Training arguments (RTX 4050 optimized)
print("\n[5/6] Configuring training...")
training_args = TrainingArguments(
    output_dir="./t5_finetuned",
    num_train_epochs=5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,  # Effective batch 16
    learning_rate=3e-4,
    weight_decay=0.01,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_dir="./t5_logs",
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=3,
    bf16=True,  # Mixed precision
    gradient_checkpointing=True,  # Save VRAM
    report_to="none",  # Disable wandb
    remove_unused_columns=False,
)

print("✓ Training configuration:")
print(f"  - Epochs: 5")
print(f"  - Batch size: 4 (effective: 16 with grad accum)")
print(f"  - Learning rate: 3e-4")
print(f"  - Mixed precision: BF16")
print(f"  - Gradient checkpointing: Enabled")

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# Train
print("\n[6/6] Starting fine-tuning...")
print("="*60)
print("This will take 1-2 hours. Monitor GPU usage with nvidia-smi")
print("="*60)

try:
    train_result = trainer.train()
    
    print("\n" + "="*60)
    print("FINE-TUNING COMPLETE")
    print("="*60)
    
    # Save final model
    trainer.save_model("./t5_finetuned/best")
    tokenizer.save_pretrained("./t5_finetuned/best")
    
    # Print metrics
    print(f"\n✓ Training loss: {train_result.training_loss:.4f}")
    
    # Evaluate
    eval_results = trainer.evaluate()
    print(f"✓ Validation loss: {eval_results['eval_loss']:.4f}")
    
    # Save metrics
    metrics = {
        "train_loss": train_result.training_loss,
        "eval_loss": eval_results['eval_loss'],
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "epochs": 5,
        "model": "t5-small"
    }
    
    with open("./t5_finetuned/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✓ Model saved to: ./t5_finetuned/best")
    print(f"✓ Metrics saved to: ./t5_finetuned/metrics.json")
    
except Exception as e:
    print(f"\n❌ Training failed: {e}")
    import traceback
    traceback.print_exc()
    raise

print("\n" + "="*60)
print("READY FOR INFERENCE TESTING")
print("="*60)
