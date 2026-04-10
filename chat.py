import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = "You are a helpful assistant."


def chat():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("\n── OpenAI Chat ──")
    print("Type your message and press Enter. Commands: /clear, /quit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit"):
            print("Bye!")
            break
        if user_input.lower() == "/clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("— conversation cleared —\n")
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            print("AI: ", end="", flush=True)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                stream=True,
            )

            full_reply = []
            for chunk in response:
                token = chunk.choices[0].delta.content
                if token:
                    print(token, end="", flush=True)
                    full_reply.append(token)

            print("\n")
            messages.append({"role": "assistant", "content": "".join(full_reply)})

        except Exception as e:
            print(f"\n[error] {e}\n")
            messages.pop()  # remove the failed user message


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("Set OPENAI_API_KEY in your .env file first.")
    chat()
