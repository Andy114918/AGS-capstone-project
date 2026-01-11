"""
List available Gemini models for the API key
"""

import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
print(f"API Key: {api_key[:20]}...{api_key[-5:] if api_key else 'NOT FOUND'}\n")

if not api_key:
    print("X API key not found!")
    exit(1)

# Configure the API
genai.configure(api_key=api_key)

print("Fetching available models...\n")
print("=" * 60)

try:
    # List all available models
    models = genai.list_models()
    
    # Filter for generation models
    generation_models = []
    for model in models:
        if 'generateContent' in model.supported_generation_methods:
            generation_models.append(model.name)
    
    print(f"Found {len(generation_models)} models that support generateContent:\n")
    
    for i, model_name in enumerate(generation_models, 1):
        # Extract just the model name (remove 'models/' prefix)
        clean_name = model_name.replace('models/', '')
        print(f"{i}. {clean_name}")
    
    print("\n" + "=" * 60)
    print("\nTesting models for compatibility...\n")
    
    # Test a few common models
    test_models = [
        "gemini-pro",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-2.0-flash-lite",
    ]
    
    working = []
    for model_name in test_models:
        if f"models/{model_name}" in generation_models:
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content("Say hello")
                print(f"OK {model_name} - WORKING")
                working.append(model_name)
            except Exception as e:
                print(f"X {model_name} - Error: {str(e)[:80]}")
        else:
            print(f"X {model_name} - Not in available models")
    
    if working:
        print(f"\nRECOMMENDED: Use '{working[0]}'")
    else:
        print("\nTry using one of the models listed above")
        
except Exception as e:
    print(f"Error listing models: {str(e)}")
    print("\nTrying direct API test...")
    
    # Try direct test with common models
    test_models = ["gemini-pro", "gemini-1.5-pro", "gemini-1.5-flash"]
    for model_name in test_models:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content("Hello")
            print(f"OK {model_name} - WORKING")
            break
        except Exception as e:
            print(f"X {model_name} - {str(e)[:80]}")
