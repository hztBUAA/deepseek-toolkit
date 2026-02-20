"""
Simple chat example using the DeepSeek Toolkit API client.

Usage:
    export DEEPSEEK_API_KEY=your_key
    python examples/chat.py
"""

from deepseek_toolkit import DeepSeekClient


def main():
    # Initialize client
    client = DeepSeekClient(
        # api_key="your-key-here",  # or set DEEPSEEK_API_KEY env var
        model="deepseek-chat",
        temperature=0.7,
        max_tokens=2048,
    )

    # --- Example 1: Simple string chat ---
    print("=== Simple Chat ===")
    response = client.chat("What is the DeepSeek model architecture?")
    print(response)
    print()

    # --- Example 2: Multi-turn conversation ---
    print("=== Multi-turn Conversation ===")
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant specialized in machine learning."},
        {"role": "user", "content": "What is LoRA?"},
    ]

    response = client.chat(messages)
    print(f"Assistant: {response}")
    print()

    # Continue the conversation
    messages.append({"role": "assistant", "content": response})
    messages.append({"role": "user", "content": "How does it compare to full fine-tuning?"})

    response = client.chat(messages)
    print(f"Assistant: {response}")
    print()

    # --- Example 3: Streaming ---
    print("=== Streaming ===")
    for chunk in client.chat("Write a haiku about neural networks", stream=True):
        print(chunk, end="", flush=True)
    print("\n")

    # --- Example 4: With caching ---
    print("=== Caching ===")
    cached_client = DeepSeekClient(
        model="deepseek-chat",
        cache_dir=".cache/deepseek",
    )

    # First call: hits the API
    response1 = cached_client.chat("What is 2+2?")
    print(f"First call:  {response1}")

    # Second call: served from cache
    response2 = cached_client.chat("What is 2+2?")
    print(f"Cached call: {response2}")
    print()

    # --- Example 5: Using the reasoning model ---
    print("=== Reasoning Model ===")
    response = client.chat(
        "Solve this step by step: If a train travels 120 km in 2 hours, "
        "then stops for 30 minutes, then travels 90 km in 1.5 hours, "
        "what is the average speed for the entire journey?",
        model="deepseek-reasoner",
        temperature=0.0,
    )
    print(response)


if __name__ == "__main__":
    main()
