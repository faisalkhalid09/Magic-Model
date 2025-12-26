import json
import sys

try:
    with open('Magic-Base-Data.json', 'r') as f:
        data = json.load(f)
    
    print(f"Dataset size: {len(data)} samples")
    
    if len(data) > 0:
        print(f"\nFirst sample keys: {list(data[0].keys())}")
        print(f"\nFirst sample:")
        print(json.dumps(data[0], indent=2))
        
        if len(data) > 1:
            print(f"\nSecond sample:")
            print(json.dumps(data[1], indent=2))
    else:
        print("Dataset is empty")
        
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
