"""
Test script to check which Gemini models work with the API key
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
print(f"Testing API Key: {api_key[:20]}...{api_key[-5:] if api_key else 'NOT FOUND'}\n")

if not api_key:
    print("❌ API key not found in environment!")
    exit(1)

# List of models to test
models_to_test = [
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.0-flash-lite",
    "gemini-pro",
    "gemini-1.0-pro",
    "gemini-1.5-flash-latest",
    "gemini-1.5-pro-latest",
]

print("Testing Gemini models...\n")
print("=" * 60)

working_models = []
failed_models = []

for model_name in models_to_test:
    try:
        print(f"\nTesting: {model_name}")
        print("-" * 60)
        
        # Try to initialize the model
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.3
        )
        
        # Try a simple query
        response = llm.invoke("Say 'Hello' in one word.")
        result = response.content if hasattr(response, 'content') else str(response)
        
        print(f"✅ {model_name} - WORKING!")
        print(f"   Response: {result[:50]}...")
        working_models.append(model_name)
        
    except Exception as e:
        error_msg = str(e)
        print(f"X {model_name} - FAILED")
        print(f"   Error: {error_msg[:100]}...")
        failed_models.append((model_name, error_msg))

print("\n" + "=" * 60)
print("\n📊 SUMMARY")
print("=" * 60)
print(f"\n✅ Working Models ({len(working_models)}):")
for model in working_models:
    print(f"   - {model}")

print(f"\nX Failed Models ({len(failed_models)}):")
for model, error in failed_models:
    print(f"   - {model}")
    print(f"     Error: {error[:80]}...")

if working_models:
    print(f"\n🎯 RECOMMENDED MODEL: {working_models[0]}")
    print(f"\nUpdate your code to use: model_name='{working_models[0]}'")
else:
    print("\n⚠️  No working models found. Please check your API key.")
