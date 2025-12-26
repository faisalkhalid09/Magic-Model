"""
Quick fix: Replace the text_to_input function in magic_chat.py

FIND THIS (lines 266-276):
    def text_to_input(self, text):
        \"\"\"
        Converts user text to model input dict.
        Modify according to your MAGIC model's expected input features.
        \"\"\"
        return {
            \"Generator\": 0,
            \"Category\": 1,
            \"Input\": len(text),
            "Output": 0
        }

REPLACE WITH THIS:
------------------------------------------------------------------------
"""

FIXED_TEXT_TO_INPUT = '''    def text_to_input(self, text):
        """
        Converts user text to model input using SAME TF-IDF preprocessing as training.
        """
        import numpy as np
        import pandas as pd
        
        # Get text vectorizers from saved preprocessors
        text_vectorizers = preprocessors.get("text_vectorizers", {})
        
        feature_parts = []
        
        # Process "Input" column with saved TF-IDF vectorizer
        input_col_key = "Input"
        vectorizer = text_vectorizers.get(input_col_key)
        
        if vectorizer is None:
            print(f"Warning: No vectorizer for '{input_col_key}', using length fallback")
            features = np.array([[len(text)]])
        elif vectorizer == "length_feature":
            features = np.array([[len(text)]])
        elif isinstance(vectorizer, tuple):
            # TfidfVectorizer + TruncatedSVD
            vec, svd = vectorizer
            tfidf_matrix = vec.transform([text])
            features = svd.transform(tfidf_matrix)
        else:
            # Just TfidfVectorizer
            tfidf_matrix = vectorizer.transform([text])
            features = tfidf_matrix.toarray()
        
        feature_parts.append(features)
        
        # Concatenate features
        X_combined = np.hstack(feature_parts) if len(feature_parts) > 1 else feature_parts[0]
        
        # Apply final dense SVD if exists
        dense_svd = preprocessors.get("dense_svd", None)
        if dense_svd is not None:
            X_combined = dense_svd.transform(X_combined)
        
        # Reshape to 2D if needed
        if X_combined.ndim == 1:
            X_combined = X_combined.reshape(1, -1)
        
        # Convert to dict matching predict_text expectations
        # Return features as list (will be converted to numpy array)
        return {i: float(v) for i, v in enumerate(X_combined.flatten())}
'''

print(FIXED_TEXT_TO_INPUT)
print("\n" + "="*70)
print("SAVE THIS TO: magic_chat_fixed_text_to_input.txt")
print("="*70)

# Also create a version that can be copy-pasted
with open("magic_chat_fixed_text_to_input.txt", "w") as f:
    f.write(FIXED_TEXT_TO_INPUT)

print("\n✓ Saved to: magic_chat_fixed_text_to_input.txt")
print("\nTo apply this fix manually:")
print("1. Open magic_chat.py")
print("2. Find the text_to_input function (around line 266)")
print("3. Replace the entire function with content from magic_chat_fixed_text_to_input.txt")
print("4. Save the file")
