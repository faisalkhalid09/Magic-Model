"""
Run Improved MAGIC Training with Preprocessed Embeddings
Uses 384D sentence embeddings instead of 4D naive features
"""
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from datetime import datetime
import joblib

print("="*60)
print("IMPROVED MAGIC TRAINING - WITH TEXT EMBEDDINGS")
print("="*60)

# Import GPU optimizer
from gpu_optimizer import apply_rtx4050_optimizations

# Apply GPU optimizations
print("\n[1/6] Applying GPU optimizations...")
optimizer_config, settings = apply_rtx4050_optimizations()

# Import MAGIC model
print("\n[2/6] Loading MAGIC model...")
from modeling_magic import MAGIC, MagicConfig, apply_magic_config
import yaml

# Load improved config
with open("improved_config.yaml", "r") as f:
    config = yaml.safe_load(f)

magic_cfg = MagicConfig(**config)

# Create model
model = MAGIC(
    num_encoder_layers=config["model"]["num_encoder_layers"],
    num_decoder_layers=config["model"]["num_decoder_layers"],
    num_virtual_tokens=config["model"].get("num_virtual_tokens", 0),
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
)
model = apply_magic_config(magic_cfg, model)
print(f"✓ Model created: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

# Load preprocessed data
print("\n[3/6] Loading preprocessed embeddings...")
X = np.load("preprocessed_data/X_embeddings.npy")
y = np.load("preprocessed_data/y_labels.npy")
label_encoder = joblib.load("preprocessed_data/label_encoder.joblib")
print(f"✓ X shape: {X.shape}, y shape: {y.shape}")
print(f"✓ Classes: {len(label_encoder.classes_)}")

# Split train/val
train_size = int(0.9 * len(X))
X_train, X_val = X[:train_size], X[train_size:]
y_train, y_val = y[:train_size], y[train_size:]
print(f"✓ Train: {len(X_train)}, Val: {len(X_val)}")

# Create input projection and LM head
print("\n[4/6] Creating projection layers...")
d_model = config["model"]["d_model"]
input_dim = 384  # sentence embedding dimension
num_classes = len(label_encoder.classes_)

input_proj = nn.Linear(input_dim, d_model).cuda()
lm_head = nn.Linear(d_model, num_classes).cuda()
print(f"✓ Input projection: {input_dim} → {d_model}")
print(f"✓ LM head: {d_model} → {num_classes}")

# Create dataloaders
batch_size = config["meta"]["batch_size"]
train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.long)
)
val_dataset = TensorDataset(
    torch.tensor(X_val, dtype=torch.float32),
    torch.tensor(y_val, dtype=torch.long)
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Setup training
print("\n[5/6] Setting up training...")
learning_rate = config["meta"]["learning_rate"]
epochs = config["meta"]["epochs"]
grad_accum_steps = config["meta"]["gradient_accumulation_steps"]

# Combine parameters
all_params = list(model.parameters()) + list(input_proj.parameters()) + list(lm_head.parameters())
optimizer = optim.AdamW(all_params, lr=learning_rate, weight_decay=0.01)

# Learning rate scheduler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=500, T_mult=2)

criterion = nn.CrossEntropyLoss()

# Training loop
print("\n[6/6] Starting training...")
print("="*60)

os.makedirs("improved_outputs", exist_ok=True)
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(epochs):
    # Training
    model.train()
    input_proj.train()
    lm_head.train()
    
    train_loss = 0
    optimizer.zero_grad()
    
    for step, (batch_x, batch_y) in enumerate(train_loader):
        batch_x = batch_x.cuda()
        batch_y = batch_y.cuda()
        
        # Forward pass
        proj = input_proj(batch_x)
        logits = lm_head(proj)
        loss = criterion(logits, batch_y)
        
        # Scale loss for gradient accumulation
        loss = loss / grad_accum_steps
        loss.backward()
        
        # Gradient accumulation step
        if (step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        train_loss += loss.item() * grad_accum_steps
        
        if step % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Step {step}/{len(train_loader)}, Loss: {loss.item()*grad_accum_steps:.4f}")
    
    avg_train_loss = train_loss / len(train_loader)
    
    # Validation
    model.eval()
    input_proj.eval()
    lm_head.eval()
    
    val_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.cuda()
            batch_y = batch_y.cuda()
            
            proj = input_proj(batch_x)
            logits = lm_head(proj)
            loss = criterion(logits, batch_y)
            
            val_loss += loss.item()
            
            pred = logits.argmax(dim=1)
            correct += (pred == batch_y).sum().item()
            total += batch_y.size(0)
    
    avg_val_loss = val_loss / len(val_loader)
    val_acc = correct / total
    
    print(f"\nEpoch {epoch+1}/{epochs}")
    print(f"  Train Loss: {avg_train_loss:.4f}")
    print(f"  Val Loss: {avg_val_loss:.4f}")
    print(f"  Val Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    
    # Save checkpoint
    torch.save(model.state_dict(), f"improved_outputs/model_ep{epoch+1}.pt")
    torch.save(input_proj.state_dict(), f"improved_outputs/input_proj_ep{epoch+1}.pt")
    torch.save(lm_head.state_dict(), f"improved_outputs/lm_head_ep{epoch+1}.pt")
    
    # Early stopping check
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        # Save best model
        torch.save(model.state_dict(), "improved_outputs/best_model.pt")
        torch.save(input_proj.state_dict(), "improved_outputs/best_input_proj.pt")
        torch.save(lm_head.state_dict(), "improved_outputs/best_lm_head.pt")
        print("  ✓ New best model saved!")
    else:
        patience_counter += 1
    
    if patience_counter >= 3:
        print(f"\nEarly stopping at epoch {epoch+1}")
        break

# Save preprocessors
joblib.dump(label_encoder, "improved_outputs/label_encoder.joblib")

# Save metadata
metadata = {
    "embedding_model": "all-MiniLM-L6-v2",
    "embedding_dim": 384,
    "d_model": d_model,
    "num_classes": num_classes,
    "training_samples": len(X_train),
    "validation_samples": len(X_val),
    "best_val_loss": best_val_loss,
    "final_epoch": epoch + 1
}

with open("improved_outputs/training_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n" + "="*60)
print("IMPROVED TRAINING COMPLETE")
print("="*60)
print(f"✓ Best validation loss: {best_val_loss:.4f}")
print(f"✓ Final validation accuracy: {val_acc:.4f}")
print(f"✓ Checkpoints saved to improved_outputs/")
