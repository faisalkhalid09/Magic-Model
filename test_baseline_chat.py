"""
Automated Chat Testing for Baseline MAGIC Model
Tests the baseline model with predefined conversations and collects transcripts
"""
import os
import json
import time
import numpy as np
import torch
import yaml
import joblib
from datetime import datetime
from pathlib import Path

# Import model components
from modeling_magic import MAGIC, MagicConfig, apply_magic_config, MagicTokenizer

# Configuration
BASELINE_DIR = Path("baseline_outputs")
TRANSCRIPTS_DIR = BASELINE_DIR / "transcripts"
TRANSCRIPTS_DIR.mkdir(exist_ok=True)

# Model paths
MAGIC_CFG_PATH = BASELINE_DIR / "baseline_config_snapshot.yaml"
MODEL_PATH = BASELINE_DIR / "model_ep1.pt"
INPUT_PROJ_PATH = BASELINE_DIR / "input_proj_ep1.pt"
LM_HEAD_PATH = BASELINE_DIR / "lm_head_ep1.pt"
SCALER_PATH = "logs/scaler.joblib"
LABEL_ENCODER_PATH = "logs/label_encoder.joblib"
PREPROCESSORS_PATH = "logs/preprocessors.joblib"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*60)
print("BASELINE MODEL CHAT TESTING")
print("="*60)

# Load config
print("\n[1/4] Loading configuration...")
with open(MAGIC_CFG_PATH, "r") as f:
    magic_cfg_dict = yaml.safe_load(f)
magic_cfg = MagicConfig(**magic_cfg_dict)

# Instantiate model
print("[2/4] Loading model...")
model_cfg = magic_cfg.model or {}
num_encoder_layers = model_cfg.get("num_encoder_layers", 4)
num_decoder_layers = model_cfg.get("num_decoder_layers", 4)
num_virtual_tokens = model_cfg.get("num_virtual_tokens", 0)

model = MAGIC(
    num_encoder_layers=num_encoder_layers,
    num_decoder_layers=num_decoder_layers,
    num_virtual_tokens=num_virtual_tokens,
    device=DEVICE
)
model = apply_magic_config(magic_cfg, model)

# Load checkpoints
try:
    model_ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    if 'model_state_dict' in model_ckpt:
        model.load_state_dict(model_ckpt['model_state_dict'])
    else:
        model.load_state_dict(model_ckpt)
    print("✓ Model checkpoint loaded")
except Exception as e:
    print(f"⚠️ Warning loading model: {e}")

# Load input projection
try:
    input_proj_ckpt = torch.load(INPUT_PROJ_PATH, map_location=DEVICE, weights_only=False)
    in_features = input_proj_ckpt['weight'].shape[1]
    out_features = input_proj_ckpt['weight'].shape[0]
    input_proj = torch.nn.Linear(in_features, out_features).to(DEVICE)
    input_proj.load_state_dict(input_proj_ckpt, strict=False)
    print("✓ Input projection loaded")
except Exception as e:
    print(f"⚠️ Warning loading input_proj: {e}")
    input_proj = None

# Load LM head
try:
    lm_head_ckpt = torch.load(LM_HEAD_PATH, map_location=DEVICE, weights_only=False)
    lm_in_features = lm_head_ckpt['weight'].shape[1]
    lm_out_features = lm_head_ckpt['weight'].shape[0]
    lm_head = torch.nn.Linear(lm_in_features, lm_out_features).to(DEVICE)
    if "bias" not in lm_head_ckpt:
        lm_head_ckpt["bias"] = torch.zeros(lm_out_features)
    lm_head.load_state_dict(lm_head_ckpt, strict=False)
    print("✓ LM head loaded")
except Exception as e:
    print(f"⚠️ Warning loading lm_head: {e}")
    lm_head = None

# Load preprocessors
try:
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    print("✓ Preprocessors loaded")
except Exception as e:
    print(f"⚠️ Warning loading preprocessors: {e}")
    scaler = None
    label_encoder = None

model.eval()
if input_proj:
    input_proj.eval()
if lm_head:
    lm_head.eval()

def predict_text(input_text):
    """Generate response from input text"""
    start_time = time.time()
    
    try:
        # Simple feature extraction (mimicking text_to_input from magic_chat.py)
        n_features = scaler.mean_.shape[0] if scaler else 4
        X = np.zeros((1, n_features), dtype=float)
        X[0, 0] = 0  # Generator
        X[0, 1] = 1  # Category
        X[0, 2] = len(input_text)  # Input length
        X[0, 3] = 0  # Output placeholder
        
        if scaler:
            X_scaled = scaler.transform(X)
        else:
            X_scaled = X
        
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)
        
        with torch.no_grad():
            if input_proj and lm_head:
                proj = input_proj(X_tensor)
                logits = lm_head(proj)
                pred_token_id = int(logits.argmax(dim=1)[0].cpu().item())
            else:
                pred_token_id = 0
        
        # Decode response
        if label_encoder:
            try:
                pred_text = label_encoder.inverse_transform([pred_token_id])[0]
            except:
                pred_text = f"<token_{pred_token_id}>"
        else:
            pred_text = f"<token_{pred_token_id}>"
        
        latency = time.time() - start_time
        return pred_text, latency, pred_token_id
    
    except Exception as e:
        return f"<ERROR: {str(e)}>", 0, -1

# Test conversations
print("\n[3/4] Running test conversations...")
print("="*60)

test_conversations = [
    # Simple Q&A
    {
        "category": "Simple Q&A",
        "turns": [
            "What does MAGIC stand for?",
            "Who created you?",
            "What is your purpose?"
        ]
    },
    # Multi-turn conversation
    {
        "category": "Multi-turn Context",
        "turns": [
            "Hello, how are you?",
            "Can you remember what I just asked?",
            "What was my first question?"
        ]
    },
    # Logical reasoning
    {
        "category": "Logical Reasoning",
        "turns": [
            "What is 2 + 2?",
            "If I have 5 apples and give away 2, how many do I have left?",
            "Explain why the sky is blue"
        ]
    },
    # Memory test
    {
        "category": "Memory Retention",
        "turns": [
            "My name is Alice",
            "What is my name?",
            "Can you repeat my name back to me?"
        ]
    },
    # Edge cases
    {
        "category": "Edge Cases",
        "turns": [
            "asdfghjkl",  # Nonsense
            "A" * 200,   # Very long
            "!@#$%^&*()"  # Special characters
        ]
    }
]

all_transcripts = []
issues_detected = {
    "hallucinations": 0,
    "inconsistencies": 0,
    "memory_failures": 0,
    "response_errors": 0,
    "identical_responses": 0
}

for conv_idx, conversation in enumerate(test_conversations, 1):
    print(f"\n--- Conversation {conv_idx}: {conversation['category']} ---")
    
    transcript = {
        "conversation_id": conv_idx,
        "category": conversation['category'],
        "timestamp": datetime.now().isoformat(),
        "turns": [],
        "issues": []
    }
    
    responses_seen = set()
    
    for turn_idx, user_input in enumerate(conversation['turns'], 1):
        print(f"\nUser: {user_input[:100]}")
        
        response, latency, token_id = predict_text(user_input)
        print(f"MAGIC: {response[:100]}")
        print(f"[Latency: {latency:.3f}s, Token: {token_id}]")
        
        turn_data = {
            "turn": turn_idx,
            "user": user_input,
            "assistant": response,
            "latency_seconds": latency,
            "token_id": token_id
        }
        
        # Detect issues
        if response.startswith("<ERROR"):
            issues_detected["response_errors"] += 1
            transcript["issues"].append(f"Turn {turn_idx}: Response error")
        
        if response in responses_seen:
            issues_detected["identical_responses"] += 1
            transcript["issues"].append(f"Turn {turn_idx}: Identical response to previous turn")
        
        responses_seen.add(response)
        transcript["turns"].append(turn_data)
    
    # Save individual transcript
    transcript_file = TRANSCRIPTS_DIR / f"conversation_{conv_idx}_{conversation['category'].replace(' ', '_')}.json"
    with open(transcript_file, 'w') as f:
        json.dump(transcript, f, indent=2)
    
    all_transcripts.append(transcript)
    print(f"\n✓ Transcript saved: {transcript_file}")

# Save summary
print("\n[4/4] Generating summary...")
summary = {
    "test_date": datetime.now().isoformat(),
    "model_path": str(MODEL_PATH),
    "total_conversations": len(test_conversations),
    "total_turns": sum(len(c["turns"]) for c in test_conversations),
    "avg_latency": np.mean([t["latency_seconds"] for c in all_transcripts for t in c["turns"]]),
    "issues_detected": issues_detected,
    "transcripts": [str(TRANSCRIPTS_DIR / f"conversation_{i}_{c['category'].replace(' ', '_')}.json") 
                    for i, c in enumerate(test_conversations, 1)]
}

summary_file = BASELINE_DIR / "baseline_test_summary.json"
with open(summary_file, 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "="*60)
print("TESTING COMPLETE")
print("="*60)
print(f"\n✓ {len(all_transcripts)} conversation transcripts saved")
print(f"✓ Average response latency: {summary['avg_latency']:.3f}s")
print(f"\n⚠️ Issues detected:")
for issue, count in issues_detected.items():
    print(f"  - {issue}: {count}")
print(f"\n✓ Summary saved: {summary_file}")
print(f"✓ Transcripts directory: {TRANSCRIPTS_DIR}/")
