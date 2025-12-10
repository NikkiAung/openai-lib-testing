#!/usr/bin/env python3
"""
Test script to verify Gemini context caching works with correct token thresholds.

This script tests both:
1. Gemini 2.5 Flash (requires >= 1024 tokens)
2. Gemini 2.5 Pro (requires >= 4096 tokens)
"""

import sys
import time

from openai import OpenAI

# Replace with your Gemini API key
GEMINI_API_KEY = ""

if not GEMINI_API_KEY or GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
    print("❌ ERROR: Please set your Gemini API key!")
    print("   Get your key from: https://aistudio.google.com/app/apikey")
    sys.exit(1)

client = OpenAI(api_key=GEMINI_API_KEY, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")


def test_model(model_name: str, repetitions: int, min_tokens: int):
    """Test caching for a specific model."""

    print("=" * 80)
    print(f"Testing: {model_name}")
    print(f"Minimum tokens for caching: {min_tokens}")
    print("=" * 80)

    # Create large padding
    padding = (
        "A wooden boardwalk in a meadow, surrounded by grasses and wildflowers, "
        "with detailed sensory notes about light, wind, scent, texture, and wildlife. "
    ) * repetitions

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": "Describe a wooden boardwalk in a meadow with detail: " + padding,
        },
    ]

    # First request - builds cache
    print("\n🔵 FIRST REQUEST (building cache)...")
    try:
        response1 = client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=2000,
        )

        print(f"✓ Success!")
        print(f"  Prompt tokens: {response1.usage.prompt_tokens}")
        print(f"  Completion tokens: {response1.usage.completion_tokens}")

        # Check if content exists
        if response1.choices and len(response1.choices) > 0:
            content = response1.choices[0].message.content
            if content:
                print(f"  Response preview: {content[:100]}...")
                print(f"    {response1.model_dump()}")
            else:
                print(f"  ⚠️ Warning: content is None")
                print(f"  Full response dump:")
                print(f"    {response1.model_dump()}")

        if response1.usage.prompt_tokens_details:
            cached = response1.usage.prompt_tokens_details.cached_tokens
            audio = response1.usage.prompt_tokens_details.audio_tokens
            print(f"  prompt_tokens_details:")
            print(f"    - cached_tokens: {cached}")
            print(f"    - audio_tokens: {audio}")
        else:
            print(f"  prompt_tokens_details: None")

        if response1.usage.prompt_tokens < min_tokens:
            print(f"\n⚠️  WARNING: Only {response1.usage.prompt_tokens} tokens!")
            print(f"    This is below the {min_tokens} token minimum for caching.")
            print(f"    Increase repetitions or use a different model.")
            return False

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False

    # Small delay to ensure request completes
    time.sleep(2)

    # Second request - should use cache
    print("\n🟢 SECOND REQUEST (should use cache)...")
    try:
        response2 = client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=2000,
        )

        print(f"✓ Success!")
        print(f"  Prompt tokens: {response2.usage.prompt_tokens}")
        print(f"  Completion tokens: {response2.usage.completion_tokens}")

        # Check if content exists
        if response2.choices and len(response2.choices) > 0:
            content = response2.choices[0].message.content
            if content:
                print(f"  Response preview: {content[:100]}...")
                print(f"    {response2.model_dump()}")
            else:
                print(f"  ⚠️ Warning: content is None")

        if response2.usage.prompt_tokens_details:
            cached = response2.usage.prompt_tokens_details.cached_tokens
            audio = response2.usage.prompt_tokens_details.audio_tokens
            print(f"  prompt_tokens_details:")
            print(f"    - cached_tokens: {cached}")
            print(f"    - audio_tokens: {audio}")

            if cached and cached > 0:
                print(f"\n✅ SUCCESS! Caching is working!")
                print(f"   {cached} tokens were served from cache!")
                return True
            else:
                print(f"\n⚠️  No cached tokens detected on 2nd request")
                print(f"   Expected: cached_tokens > 0")
                print(f"   Got: cached_tokens = {cached}")
                print(f"   Note: First request builds cache, 2nd+ requests use it.")
                print(f"   Full usage dump:")
                print(f"   {response2.usage.model_dump()}")
                return False
        else:
            print(f"  prompt_tokens_details: None")
            print(f"\n❌ prompt_tokens_details is None on 2nd request")
            print(f"   Full usage dump:")
            print(f"   {response2.usage.model_dump()}")
            return False

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 80)
    print("GEMINI CONTEXT CACHING TEST WITH OPENAI LIBRARY")
    print("=" * 80)

    results = []

    # Test 1: Gemini 2.5 Flash (needs >= 1024 tokens)
    print("\n\nTest 1: Gemini 2.5 Flash")
    print("-" * 80)
    success_flash = test_model(
        model_name="gemini-2.5-flash",
        repetitions=50,  # ~1,300 tokens (exceeds 1024 minimum)
        min_tokens=1024,
    )
    results.append(("Gemini 2.5 Flash", success_flash))

    # Test 2: Gemini 2.5 Pro (needs >= 4096 tokens)
    print("\n\nTest 2: Gemini 2.5 Pro")
    print("-" * 80)
    success_pro = test_model(
        model_name="gemini-2.5-pro",
        repetitions=200,  # ~5,000 tokens (exceeds 4096 minimum)
        min_tokens=4096,
    )
    results.append(("Gemini 2.5 Pro", success_pro))

    # Summary
    print("\n\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for model, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {model}")

    print("\n" + "=" * 80)
    print("KEY FINDINGS:")
    print("=" * 80)
    print("""
1. Gemini 2.5 Flash requires >= 1,024 tokens for caching
2. Gemini 2.5 Pro requires >= 4,096 tokens for caching  
3. First request builds cache (cached_tokens = 0)
4. Second request uses cache (cached_tokens > 0)
5. The OpenAI Python library works correctly with Gemini!

If caching didn't work, check:
- Token count exceeds model's minimum threshold
- Both requests use identical messages
- Requests are made within cache TTL window
""")


if __name__ == "__main__":
    main()
