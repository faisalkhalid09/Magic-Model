"""
Prepare Magic-Base-Data.json for T5 Fine-Tuning
Converts to seq2seq format: input_text -> target_text
"""
import json
import random
from pathlib import Path

print("="*60)
print("PREPARING T5 DATASET")
print("="*60)

# Load Magic-Base-Data
print("\n[1/4] Loading Magic-Base-Data.json...")
with open("Magic-Base-Data.json", "r", encoding="utf-8") as f:
    data = json.load(f)
print(f"✓ Loaded {len(data)} samples")

# Convert to T5 format
print("\n[2/4] Converting to T5 format...")
t5_data = []

for item in data:
    # T5 uses "question: " prefix for QA tasks
    input_text = f"question: {item['input']}"
    target_text = item['output']
    
    t5_data.append({
        "input_text": input_text,
        "target_text": target_text
    })

print(f"✓ Converted {len(t5_data)} samples")

# Shuffle and split
print("\n[3/4] Splitting train/validation...")
random.seed(42)
random.shuffle(t5_data)

split_idx = int(0.9 * len(t5_data))  # 90/10 split
train_data = t5_data[:split_idx]
val_data = t5_data[split_idx:]

print(f"✓ Train: {len(train_data)} samples")
print(f"✓ Val: {len(val_data)} samples")

# Save splits
print("\n[4/4] Saving datasets...")
output_dir = Path("t5_dataset")
output_dir.mkdir(exist_ok=True)

with open(output_dir / "train.json", "w", encoding="utf-8") as f:
    json.dump(train_data, f, indent=2, ensure_ascii=False)

with open(output_dir / "val.json", "w", encoding="utf-8") as f:
    json.dump(val_data, f, indent=2, ensure_ascii=False)

print(f"✓ Saved to {output_dir}/")

# Show examples
print("\n" + "="*60)
print("SAMPLE EXAMPLES")
print("="*60)
for i, example in enumerate(train_data[:3], 1):
    print(f"\n[Example {i}]")
    print(f"Input: {example['input_text'][:80]}...")
    print(f"Target: {example['target_text'][:80]}...")

print("\n" + "="*60)
print("DATASET PREPARATION COMPLETE")
print("="*60)
print(f"\n✓ Train samples: {len(train_data)}")
print(f"✓ Val samples: {len(val_data)}")
print(f"✓ Output directory: {output_dir}/")
print(f"\n✓ Ready for T5 fine-tuning!")
