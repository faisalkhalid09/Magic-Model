"""
Improved MAGIC Trainer with Text Embedding Support
Fixes dimension mismatch by using sentence-transformers for proper text encoding
"""
import os
import sys
import json
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

print("="*60)
print("IMPROVED MAGIC TRAINER - TEXT EMBEDDING FIX")
print("="*60)

# Load sentence transformer model
print("\n[1/5] Loading sentence transformer...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
print(f"✓ Model loaded: all-MiniLM-L6-v2 (384-dimensional embeddings)")

# Load combined dataset
print("\n[2/5] Loading combined training dataset...")
with open("combined_training_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)
print(f"✓ Loaded {len(data)} training samples")

# Extract texts and create embeddings
print("\n[3/5] Creating text embeddings...")
print("  (This may take a few minutes for 17K samples)")

inputs = [str(row.get("input", "")) for row in data]
outputs = [str(row.get("output", "")) for row in data]

# Create embeddings for inputs
print("  - Encoding inputs...")
X_embeddings = embed_model.encode(inputs, show_progress_bar=True, batch_size=32)
print(f"  ✓ Input embeddings shape: {X_embeddings.shape}")

# Encode outputs as labels
print("\n[4/5] Encoding output labels...")
from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(outputs)
print(f"  ✓ Unique labels: {len(label_encoder.classes_)}")
print(f"  ✓ Labels shape: {y_encoded.shape}")

# Save preprocessed data
print("\n[5/5] Saving preprocessed data...")
preprocessed_dir = "preprocessed_data"
os.makedirs(preprocessed_dir, exist_ok=True)

# Save embeddings and labels as numpy arrays
np.save(f"{preprocessed_dir}/X_embeddings.npy", X_embeddings)
np.save(f"{preprocessed_dir}/y_labels.npy", y_encoded)

# Save preprocessors
import joblib
joblib.dump(label_encoder, f"{preprocessed_dir}/label_encoder.joblib")

# Save embedding metadata
metadata = {
    "embed_model": "all-MiniLM-L6-v2",
    "embedding_dim": 384,
    "num_samples": len(data),
    "num_classes": len(label_encoder.classes_),
    "input_keys": ["input"],
    "output_keys": ["output"]
}

with open(f"{preprocessed_dir}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"✓ Preprocessed data saved to {preprocessed_dir}/")

print("\n" + "="*60)
print("TEXT EMBEDDING PREPROCESSING COMPLETE")
print("="*60)
print(f"\n✓ Input embeddings: {X_embeddings.shape}")
print(f"✓ Output labels: {y_encoded.shape}")
print(f"✓ Embedding dimension: 384D (sentence-transformers)")
print(f"\n✓ Ready for training with improved architecture!")

print("\n" + "="*60)
print("NEXT STEPS")
print("="*60)
print("1. Update magic_chat.py to use sentence embeddings")
print("2. Run improved training with preprocessed embeddings")
print("3. Validate with chat testing")
