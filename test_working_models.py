"""
Test which models actually work with the API key
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Models that are available according to the API
available_models = [
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-flash-latest",
    "gemini-pro-latest",
]

print("Testing available models...\n")
print("=" * 60)

working_models = []

for model_name in available_models:
    try:
        print(f"\nTesting: {model_name}")
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.3
        )
        response = llm.invoke("Say hello in one word.")
        result = response.content if hasattr(response, 'content') else str(response)
        print(f"OK {model_name} - WORKING!")
        print(f"   Response: {result}")
        working_models.append(model_name)
    except Exception as e:
        error_msg = str(e)
        if "quota" in error_msg.lower() or "429" in error_msg:
            print(f"X {model_name} - QUOTA EXCEEDED (but model exists)")
        elif "404" in error_msg or "not found" in error_msg.lower():
            print(f"X {model_name} - NOT FOUND")
        else:
            print(f"X {model_name} - ERROR: {error_msg[:80]}")

print("\n" + "=" * 60)
print("\nSUMMARY")
print("=" * 60)

if working_models:
    print(f"\nOK Working Models ({len(working_models)}):")
    for model in working_models:
        print(f"   - {model}")
    print(f"\nRECOMMENDED: {working_models[0]}")
    print(f"\nUpdate your code to use: model_name='{working_models[0]}'")
else:
    print("\nX No working models found.")
    print("The API key might have quota limits or the models need different access.")
