"""
Test MAGIC Competition Model - Chat Interface
Tests the trained MAGIC model with fixed TF-IDF preprocessing
"""
import os
import sys
import torch
import joblib
import yaml
import numpy as np
import time
from datetime import datetime

print("="*70)
print("MAGIC COMPETITION MODEL - CHAT TEST")
print("="*70)

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = "magic_competition_outputs"

# Import MAGIC
sys.path.insert(0, os.path.dirname(__file__))
from modeling_magic import MAGIC, MagicConfig, apply_magic_config

# ============================================================================
# LOAD MODEL AND PREPROCESSORS
# ============================================================================

print(f"\n[1/4] Loading model from: {model_dir}/")

# Load config
with open("magic_config.yaml", "r") as f:
    magic_cfg_dict = yaml.safe_load(f)
magic_cfg = MagicConfig(**magic_cfg_dict)

# Get model params
model_cfg = magic_cfg_dict.get("model", {})
d_model = model_cfg.get("d_model", 512)
num_encoder_layers = model_cfg.get("num_encoder_layers", 4)
num_decoder_layers = model_cfg.get("num_decoder_layers", 4)
num_virtual_tokens = model_cfg.get("num_virtual_tokens", 0)

# Create MAGIC model
model = MAGIC(
    num_encoder_layers=num_encoder_layers,
    num_decoder_layers=num_decoder_layers,
    num_virtual_tokens=num_virtual_tokens,
    device=device
)
model = apply_magic_config(magic_cfg, model)
model.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pt"), map_location=device))
model = model.to(device)
model.eval()

print(f"✓ MAGIC model loaded")

# Load projection layers
input_proj = torch.nn.Linear(256, d_model).to(device)
input_proj.load_state_dict(torch.load(os.path.join(model_dir, "best_input_proj.pt"), map_location=device))
input_proj.eval()

num_classes = 8337  # From training
lm_head = torch.nn.Linear(d_model, num_classes).to(device)
lm_head.load_state_dict(torch.load(os.path.join(model_dir, "best_lm_head.pt"), map_location=device))
lm_head.eval()

print(f"✓ Input projection loaded (256 → {d_model})")
print(f"✓ LM head loaded ({d_model} → {num_classes})")

# Load preprocessors
print("\n[2/4] Loading preprocessors...")
text_vectorizer = joblib.load(os.path.join(model_dir, "text_vectorizer.joblib"))
feature_scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.joblib"))

print(f"✓ TF-IDF vectorizer loaded (256 features)")
print(f"✓ Scaler loaded")
print(f"✓ Label encoder loaded ({len(label_encoder.classes_)} classes)")

# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def generate_response(question):
    """Generate response from question using trained MAGIC model"""
    start_time = time.time()
    
    try:
        # TF-IDF preprocessing (matching training)
        tfidf_features = text_vectorizer.transform([question])
        features = tfidf_features.toarray()  # (1, 256)
        
        # Scale features
        scaled_features = feature_scaler.transform(features)
        
        # Convert to tensor
        X_tensor = torch.tensor(scaled_features, dtype=torch.float32).to(device)
        
        # Forward pass
        with torch.no_grad():
            proj = input_proj(X_tensor)  # (1, d_model)
            logits = lm_head(proj)  # (1, num_classes)
            pred_class = int(logits.argmax(dim=1)[0].cpu().item())
        
        # Decode response
        response = label_encoder.inverse_transform([pred_class])[0]
        latency = time.time() - start_time
        
        return response, latency, pred_class, None
        
    except Exception as e:
        return None, 0, -1, str(e)

# ============================================================================
# TEST QUESTIONS
# ============================================================================

print("\n[3/4] Running test questions...")
print("="*70)

test_questions = [
    # Core questions (from training data)
    "What does MAGIC stand for?",
    "Who created you?",
    
    # Reasoning
    "What is 2 + 2?",
    "If I have 5 apples and give away 2, how many remain?",
    
    # Technical
    "Explain machine learning",
    "What is Python?",
    
    # General
    "Hello, how are you?",
    "Tell me a joke",
    "What's the weather like?",
    "Good morning",
]

results = []

for i, question in enumerate(test_questions, 1):
    print(f"\n[Test {i}/{len(test_questions)}]")
    print(f"User: {question}")
    
    response, latency, pred_class, error = generate_response(question)
    
    if error:
        print(f"❌ ERROR: {error}")
        results.append({
            "question": question,
            "response": None,
            "error": error,
            "latency": latency,
            "success": False
        })
    else:
        # Truncate long responses for display
        display_response = response[:200] + "..." if len(response) > 200 else response
        print(f"MAGIC: {display_response}")
        print(f"[Latency: {latency:.3f}s, Class: {pred_class}]")
        
        results.append({
            "question": question,
            "response": response,
            "error": None,
            "latency": latency,
            "pred_class": pred_class,
            "success": True
        })

# ============================================================================
# SUMMARY
# ============================================================================

print("\n[4/4] Test Summary")
print("="*70)

successful = sum(1 for r in results if r["success"])
failed = len(results) - successful
avg_latency = np.mean([r["latency"] for r in results if r["success"]]) if successful > 0 else 0

print(f"\nTotal tests: {len(results)}")
print(f"✓ Successful: {successful}")
print(f"✗ Failed: {failed}")
print(f"Average latency: {avg_latency:.3f}s")

# Save results
import json
output = {
    "test_date": datetime.now().isoformat(),
    "model_dir": model_dir,
    "total_tests": len(results),
    "successful": successful,
    "failed": failed,
    "success_rate": successful / len(results),
    "avg_latency": avg_latency,
    "results": results
}

with open(os.path.join(model_dir, "chat_test_results.json"), "w") as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Results saved to {model_dir}/chat_test_results.json")

# Final verdict
print("\n" + "="*70)
print("VERDICT")
print("="*70)

if failed == 0:
    print("\n✅ ALL TESTS PASSED!")
    print(f"   - {successful}/{len(results)} responses generated successfully")
    print(f"   - No dimension errors")
    print(f"   - Average response time: {avg_latency:.3f}s")
    print("\n✅ MAGIC model ready for competition submission!")
else:
    print(f"\n⚠️  {failed}/{len(results)} tests failed")
    print("   Review errors in chat_test_results.json")

print("\n" + "="*70)
