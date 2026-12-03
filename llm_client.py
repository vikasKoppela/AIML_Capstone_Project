import os
import time
import warnings
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

mode = os.getenv("LLM_MODE", "mock")

if mode.lower() == "live":
    live_mode = True
else:
    live_mode = False

if live_mode:
    url = os.getenv("LLM_API_URL")
    api_key = os.getenv("LLM_API_KEY")

    if not url or not api_key:
        raise ValueError(
            "Set LLM_API_URL and LLM_API_KEY for live mode."
        )

else:
    url = mock_llm.URL
    api_key = os.getenv("LLM_API_KEY", "mock-key")



def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send a chat completion request to the mock or live API.

    Retries HTTP 429 errors up to three times using exponential
    backoff. Returns the assistant response text on HTTP 200.
    """
    headers = {
        "Authorization": "Bearer API_KEY",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(MAX_RETRIES + 1):
        #response = requests.post(url, headers=headers, json=payload)
        response = mock_llm.post(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:

            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                print("finish reason: length. \nResponse truncated: max_tokens limit reached.")

            return choice["message"]["content"]

        elif response.status_code == 429:
            
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                print("429 - Rate limit exceeded. Attempting Retry...")
                continue

            raise RuntimeError(
                "Limit exceeded after 3 retries."
            )

        else:
            raise RuntimeError(
                f"LLM API error: HTTP {response.status_code}: "
                f"{response.text}"
            )

    raise RuntimeError(response.status_code,"- LLM request failed.")




# Test a: Missing Authorization header
mock_llm.reset()

response1 = mock_llm.post(
    mock_llm.URL,
    headers={},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("Task a :- \nMissing Authorization headers\n", response1.status_code, response1._body)

# Wrong URL
mock_llm.reset()

response2 = mock_llm.post(
    "https://wrong-url.com",
    headers={"Authorization": "Bearer mock-key"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("\nWrong URL\n", response2.status_code, response2._body)

# Test b: Token limit
mock_llm.reset()
print("\nTask b - Token limit=3")
response3 = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)

print("Truncated response:", response3)

# Test c: Model memory
mock_llm.reset()

answer1 = call_llm([
    {"role": "user", "content": "What is my name?"}
])

print("\nTask c Model memory:- \nWithout previous conversation:", answer1)

messages_memory = [{"role": "user", "content": "My name is Asha."}]
reply1 = call_llm(messages_memory)
messages_memory.append({"role":"assistant", "content": reply1})
messages_memory.append({"role":"user", "content": "What is my name?"})
answer2 = call_llm(messages_memory)

print("With previous conversation:", answer2)

# Test d: Rate-limit recovery
mock_llm.reset()
print("\nTask d - Rate-limit retry:-")
successful_calls = 0

for i in range(30):
    answer = call_llm([
        {"role": "user", "content": f"Hello {i}"}
    ])
    successful_calls += 1

print("Successful requests:", successful_calls)
print("Total mock API calls:", mock_llm._state["calls"])
print("Recovered rate limits:", mock_llm._state["calls"] - 30)
