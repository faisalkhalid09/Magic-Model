# Test script to verify TF-IDF preprocessing fix
# This will test if we can load preprocessors and create proper features

import joblib
import numpy as np
import pandas as pd

print("="*60)
print("TESTING TF-IDF PREPROCESSING FIX")
print("="*60)

# Load saved preprocessors from baseline training
print("\n[1/3] Loading saved preprocessors...")
try:
    preprocessors = joblib.load("logs/checkpoints/preprocessors.joblib")
    scaler = joblib.load("logs/checkpoints/scaler.joblib")
    label_encoder = joblib.load("logs/checkpoints/label_encoder.joblib")
    print("✓ Loaded preprocessors successfully")
except Exception as e:
    print(f"❌ Failed to load preprocessors: {e}")
    exit(1)

# Inspect what we have
print("\n[2/3] Inspecting preprocessors...")
text_vectorizers = preprocessors.get("text_vectorizers", {})
print(f"Text vectorizers: {list(text_vectorizers.keys())}")

for col_name, vectorizer in text_vectorizers.items():
    if vectorizer == "length_feature":
        print(f"  - {col_name}: length_feature")
    elif isinstance(vectorizer, tuple):
        vec, svd = vectorizer
        print(f"  - {col_name}: TfidfVectorizer + SVD ({svd.n_components} components)")
    else:
        print(f"  - {col_name}: TfidfVectorizer ({vectorizer.max_features} max features)")

print(f"\nScaler feature count: {scaler.mean_.shape[0]}")
print(f"Label encoder classes: {len(label_encoder.classes_)}")

# Test preprocessing function
print("\n[3/3] Testing preprocessing function...")

def text_to_features(text):
    """Convert text to features using saved TF-IDF preprocessors"""
    feature_parts = []
    
    # Process "Input" column
    input_col_key = "Input"
    vectorizer = text_vectorizers.get(input_col_key)
    
    if vectorizer is None:
        print(f"Warning: No vectorizer for '{input_col_key}'")
        features = np.array([[len(text)]])
    elif vectorizer == "length_feature":
        features = np.array([[len(text)]])
    elif isinstance(vectorizer, tuple):
        vec, svd = vectorizer
        tfidf_matrix = vec.transform([text])
        features = svd.transform(tfidf_matrix)
    else:
        tfidf_matrix = vectorizer.transform([text])
        features = tfidf_matrix.toarray()
    
    feature_parts.append(features)
    
    # Concatenate
    X_combined = np.hstack(feature_parts) if len(feature_parts) > 1 else feature_parts[0]
    
    # Apply dense SVD if exists
    dense_svd = preprocessors.get("dense_svd", None)
    if dense_svd is not None:
        X_combined = dense_svd.transform(X_combined)
    
    # Reshape
    if X_combined.ndim == 1:
        X_combined = X_combined.reshape(1, -1)
    
    return X_combined

# Test with sample text
test_text = "What does MAGIC stand for?"
features = text_to_features(test_text)

print(f"\nTest input: '{test_text}'")
print(f"Features shape: {features.shape}")
print(f"Expected: (1, {scaler.mean_.shape[0]})")

if features.shape[1] == scaler.mean_.shape[0]:
    print("\n✅ SUCCESS: Dimensions match!")
    print(f"   Created {features.shape[1]}D features (matches training)")
else:
    print(f"\n❌ FAIL: Dimension mismatch!")
    print(f"   Got {features.shape[1]}D, expected {scaler.mean_.shape[0]}D")

# Test scaler
print("\n[Bonus] Testing scaler...")
try:
    scaled_features = scaler.transform(features)
    print(f"✓ Scaler works! Scaled shape: {scaled_features.shape}")
except Exception as e:
    print(f"❌ Scaler failed: {e}")

print("\n" + "="*60)
print("TEST COMPLETE")
print("="*60)
