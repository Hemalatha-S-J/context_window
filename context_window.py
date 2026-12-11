
import os
import getpass
from google.colab import userdata
from groq import Groq
import groq

# ==========================================
# 1. GET GROQ API KEY
# ==========================================

try:
    api_key = userdata.get("GROQ_API_KEY")
except Exception:
    print("GROQ_API_KEY secret not found in Colab Secrets.")
    api_key = getpass.getpass("Please paste your Groq API Key here: ")

if not api_key:
    raise ValueError("API Key is required to run the chatbot.")

api_key = api_key.strip()

# ==========================================
# 2. INITIALIZE GROQ CLIENT
# ==========================================

client = Groq(api_key=api_key)

# Updated active Groq model
MODEL = "openai/gpt-oss-120b"

# ==========================================
# 3. SYSTEM PROMPT
# ==========================================

system_prompt = {
    "role": "system",
    "content": "You are a helpful, friendly, intelligent, and concise AI assistant."
}

# Maintain conversation history
conversation_history = [system_prompt]

# ==========================================
# 4. CHATBOT FUNCTION
# ==========================================

def chat():

    print("\n=== Groq Terminal Chatbot Initialized ===")
    print(f"Model: {MODEL}")
    print("Type 'exit', 'quit', or 'q' to end the conversation.\n")

    while True:

        try:
            user_input = input("You: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat...")
            break

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        # Add user message
        conversation_history.append({
            "role": "user",
            "content": user_input
        })

        # Keep the last 10 conversation turns
        if len(conversation_history) > 21:
            conversation_history[:] = (
                [system_prompt] + conversation_history[-20:]
            )

        try:

            # Send request to Groq
            completion = client.chat.completions.create(
                model=MODEL,
                messages=conversation_history,
                temperature=0.7,
                max_completion_tokens=1024,
                top_p=1,
                stream=False
            )

            # Extract response
            assistant_response = completion.choices[0].message.content

            print(f"\nAI: {assistant_response}\n")

            # Save assistant response
            conversation_history.append({
                "role": "assistant",
                "content": assistant_response
            })

        except groq.APIStatusError as e:

            status_code = e.status_code

            print(f"\n[Groq API Error] HTTP Status: {status_code}")

            if status_code == 400:
                print("Error: Bad Request. Check model parameters or request format.")

            elif status_code == 401:
                print("Error: Unauthorized. Check your GROQ_API_KEY.")

            elif status_code == 403:
                print("Error: Forbidden. Your account may not have access to this model.")

            elif status_code == 404:
                print("Error: Model not found. Verify the model ID.")

            elif status_code == 429:
                print("Error: Rate limit exceeded. Please wait before retrying.")

            else:
                print(f"Details: {e.message}")

            print()

            # Remove failed user message
            conversation_history.pop()



        except groq.APIConnectionError as e:

            print(f"\n[Connection Error] Could not connect to Groq: {e}\n")

            conversation_history.pop()

        except Exception as e:

            print(f"\n[Unexpected Error] {e}\n")

            conversation_history.pop()


# ==========================================
# 5. START CHATBOT
# ==========================================

chat()
