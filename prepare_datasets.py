"""
Prepare Supplementary Datasets for MAGIC Training
Downloads and formats reasoning, dialogue, and QA datasets
Preserves Magic-Base-Data.json as mandatory core dataset
"""
import json
import os
from pathlib import Path

print("="*60)
print("SUPPLEMENTARY DATASET PREPARATION")
print("="*60)

try:
    from datasets import load_dataset
    print("✓ datasets library available")
except ImportError:
    print("❌ Installing datasets library...")
    import subprocess
    subprocess.check_call(["pip", "install", "datasets"])
    from datasets import load_dataset

def prepare_supplementary_datasets():
    """
    Download and format supplementary datasets
    Returns list of training samples
    """
    all_supplementary = []
    
    # 1. Reasoning Dataset (GSM8K - Math word problems)
    print("\n[1/3] Loading reasoning dataset (GSM8K)...")
    try:
        gsm8k = load_dataset("gsm8k", "main", split="train[:3000]")
        reasoning_data = []
        for row in gsm8k:
            reasoning_data.append({
                "input": row["question"],
                "output": row["answer"]
            })
        print(f"✓ Reasoning: {len(reasoning_data)} samples")
        all_supplementary.extend(reasoning_data)
    except Exception as e:
        print(f"⚠️ Could not load GSM8K: {e}")
        print("  Skipping reasoning dataset...")
    
    # 2. Dialogue Dataset (DailyDialog)
    print("\n[2/3] Loading dialogue dataset (DailyDialog)...")
    try:
        dailydialog = load_dataset("daily_dialog", split="train[:2000]")
        dialogue_data = []
        for row in dailydialog:
            dialog = row["dialog"]
            # Create input/output pairs from consecutive turns
            for i in range(len(dialog) - 1):
                dialogue_data.append({
                    "input": dialog[i],
                    "output": dialog[i+1]
                })
        print(f"✓ Dialogue: {len(dialogue_data)} samples")
        all_supplementary.extend(dialogue_data)
    except Exception as e:
        print(f"⚠️ Could not load DailyDialog: {e}")
        print("  Skipping dialogue dataset...")
    
    # 3. Analytical QA Dataset (SQuAD)
    print("\n[3/3] Loading QA dataset (SQuAD)...")
    try:
        squad = load_dataset("squad", split="train[:3000]")
        qa_data = []
        for row in squad:
            # Use first answer if available
            answer = row["answers"]["text"][0] if row["answers"]["text"] else "I don't know"
            qa_data.append({
                "input": row["question"],
                "output": answer
            })
        print(f"✓ QA: {len(qa_data)} samples")
        all_supplementary.extend(qa_data)
    except Exception as e:
        print(f"⚠️ Could not load SQuAD: {e}")
        print("  Skipping QA dataset...")
    
    return all_supplementary

def save_supplementary_datasets(data, output_path="supplementary_datasets.json"):
    """Save supplementary datasets to JSON"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Saved {len(data)} supplementary samples to {output_path}")

def verify_core_dataset(core_path="Magic-Base-Data.json"):
    """Verify core dataset exists and count samples"""
    if not os.path.exists(core_path):
        raise FileNotFoundError(f"❌ Core dataset not found: {core_path}")
    
    with open(core_path, 'r', encoding='utf-8') as f:
        core_data = json.load(f)
    
    print(f"\n✓ Core dataset verified: {len(core_data)} samples")
    return core_data

def create_combined_dataset(core_data, supp_data, output_path="combined_training_data.json"):
    """Combine core and supplementary datasets"""
    combined = core_data + supp_data
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Combined dataset saved: {output_path}")
    print(f"  - Core samples: {len(core_data)}")
    print(f"  - Supplementary samples: {len(supp_data)}")
    print(f"  - Total samples: {len(combined)}")
    
    return combined

def main():
    # Verify core dataset (MANDATORY)
    print("\n" + "="*60)
    print("VERIFYING CORE DATASET")
    print("="*60)
    core_data = verify_core_dataset()
    
    # Prepare supplementary datasets
    print("\n" + "="*60)
    print("DOWNLOADING SUPPLEMENTARY DATASETS")
    print("="*60)
    supp_data = prepare_supplementary_datasets()
    
    # Save supplementary separately
    if supp_data:
        save_supplementary_datasets(supp_data)
    else:
        print("\n⚠️ No supplementary datasets loaded")
        print("  Training will use ONLY core dataset")
    
    # Create combined dataset
    print("\n" + "="*60)
    print("CREATING COMBINED DATASET")
    print("="*60)
    combined = create_combined_dataset(core_data, supp_data)
    
    # Summary
    print("\n" + "="*60)
    print("DATASET PREPARATION COMPLETE")
    print("="*60)
    print(f"\n✓ Files created:")
    if supp_data:
        print(f"  - supplementary_datasets.json ({len(supp_data)} samples)")
    print(f"  - combined_training_data.json ({len(combined)} samples)")
    print(f"\n✓ Ready for improved training!")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
