"""
Chat with Fine-Tuned T5-Small Model
Interactive chat interface for testing the fine-tuned conversational AI
"""
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

print("="*60)
print("T5-SMALL CHAT INTERFACE")
print("="*60)

# Load fine-tuned model
print("\n[1/2] Loading fine-tuned T5 model...")
model_path = "./t5_finetuned/best"
model = T5ForConditionalGeneration.from_pretrained(model_path)
tokenizer = T5Tokenizer.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()

print(f"✓ Model loaded on {device}")
print(f"✓ Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# Generation function
def generate_response(question, max_length=256, num_beams=4, temperature=0.7):
    """Generate response from question"""
    # Format input with "question: " prefix (same as training)
    input_text = f"question: {question}"
    
    # Tokenize
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True
    ).to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
            temperature=temperature,
            do_sample=True if temperature > 0 else False,
            top_p=0.9
        )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# Test with predefined questions
print("\n[2/2] Running test questions...")
print("="*60)

test_questions = [
    "What does MAGIC stand for?",
    "Who created you?",
    "What is 2 + 2?",
    "Explain machine learning",
    "Hello, how are you?"
]

for i, question in enumerate(test_questions, 1):
    print(f"\n[Test {i}/{len(test_questions)}]")
    print(f"User: {question}")
    response = generate_response(question)
    print(f"MAGIC: {response}")

print("\n" + "="*60)
print("INTERACTIVE CHAT MODE")
print("="*60)
print("Type 'exit' or 'quit' to end the conversation\n")

# Interactive loop
while True:
    try:
        user_input = input("You: ")
        
        if user_input.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break
        
        if not user_input.strip():
            continue
        
        response = generate_response(user_input)
        print(f"MAGIC: {response}\n")
        
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        break
    except Exception as e:
        print(f"Error: {e}")
        continue
