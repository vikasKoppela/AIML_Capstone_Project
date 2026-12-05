import os
import time
import requests
import json
import mock_llm
import pandas as pd
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate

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

tickets_raw_df = pd.read_csv("data/raw/tickets.csv")

tickets_df = tickets_raw_df[tickets_raw_df["text"] != "..."]
print(tickets_df.shape)

def llm_prompt(prompt_value):
    """
    Convert LangChain messages into the API message format
    and return the response from the llm_client.
    """

    messages = prompt_value.to_messages()

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    api_messages = []

    for message in messages:

        api_messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(api_messages)

weak_system_prompt = ("TICKET CLASSIFIER. Classify the ticket.")

weak_prompt = ChatPromptTemplate.from_messages([
    ("system", weak_system_prompt),
    ("human", "{ticket}")
])
parser = StrOutputParser()
weak_chain = (weak_prompt | llm_prompt | parser)

# Strong Prompt

strong_system_prompt = """
TICKET CLASSIFIER
You are an expert customer support ticket classifier. Your task is to classify the customer's ticket into exactly one of the following four allowed labels:
billing
signal
plan_change
cancellation

Respond with only the label. Do not create new labels.
"""

zero_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", strong_system_prompt),
    ("human", "{ticket}")
])

zero_shot_chain = (zero_shot_prompt | llm_prompt | parser)

# Few Shot 

few_shot_df = pd.read_csv("data/raw/few_shot_examples.csv")
example_text = "\n".join(f"Ticket: {row.text}\nLabel: {row.label}" for row in few_shot_df.itertuples(index=False))

few_shot_system_prompt = (strong_system_prompt + "\n\nHere are examples of correctly classified tickets:\n" + example_text)

few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", few_shot_system_prompt),
    ("human", "{ticket}")
])

few_shot_chain = (few_shot_prompt | llm_prompt | parser)

def classify_tickets(chain, dataframe):
    """
    Classify all tickets using the supplied LangChain chain. Returns a list of predicted labels.
    """
    predictions = []

    for ticket in dataframe["text"]:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(prediction.strip())
    return predictions

VALID_LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]

def evaluate_predictions(name, predictions, actual):
    """
    Calculate valid label count, accuracy and recovered rate-limit count for a classification run.
    """

    valid_count = sum(prediction in VALID_LABELS for prediction in predictions)

    correct_count = sum(prediction == true_label for prediction, true_label in zip(predictions, actual))

    accuracy = correct_count / len(actual) * 100

    # Each ticket needs one successful API call.
    # Additional mock calls represent recovered HTTP 429 responses.
    total_api_calls = mock_llm._state["calls"]
    recovered_limits = total_api_calls - len(actual)

    print(f"\n{name}")
    print("-" * 40)
    print("Valid labels:", valid_count, "out of", len(actual))
    print("Correct predictions:", correct_count, "out of", len(actual))
    print(f"Accuracy: {accuracy:.2f}%")
    print("Total API calls:", total_api_calls)
    print("Recovered rate limits:", recovered_limits)

    return {
        "valid_labels": valid_count,
        "correct": correct_count,
        "accuracy": accuracy,
        "recovered_limits": recovered_limits
    }

# Running Weak Prompt
mock_llm.reset()

weak_predictions = classify_tickets(weak_chain, tickets_df)

weak_results = evaluate_predictions("WEAK PROMPT", weak_predictions, tickets_df["true_category"].tolist())

# Running Zero-shot Prompt
mock_llm.reset()
zero_shot_predictions = classify_tickets(zero_shot_chain, tickets_df)

zero_shot_results = evaluate_predictions("STRONG ZERO-SHOT PROMPT", zero_shot_predictions, tickets_df["true_category"].tolist())

# Running Few shot 
mock_llm.reset()
few_shot_predictions = classify_tickets(few_shot_chain, tickets_df)

few_shot_results = evaluate_predictions("FEW-SHOT PROMPT", few_shot_predictions,tickets_df["true_category"].tolist())

output_df = pd.DataFrame({
    "ticket_id": tickets_df["ticket_id"].values,
    "true_category": tickets_df["true_category"].values,
    "zero_shot": zero_shot_predictions,
    "few_shot": few_shot_predictions
})

os.makedirs("outputs", exist_ok=True)

output_df.to_csv("outputs/ticket_classification.csv", index=False)

print("\ticket_classification.csv saved successfully.")

# Wrong tickets..

wrong_predictions = output_df[output_df["few_shot"] != output_df["true_category"]]

print("\nIncorrectly classified few-shot tickets:")
print(wrong_predictions)

class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

# Example 1: String "3" should become integer 3
record = TicketRecord(
    subscriber_id="TP01234",
    category="billing",
    urgency="3",
    wants_refund=True
)

print("String urgency converted:", record.urgency)
print("Urgency data type:", type(record.urgency).__name__)

# Example 2: Urgency 9 is outside the allowed range
try:
    TicketRecord(
        subscriber_id="TP01234",
        category="billing",
        urgency=9,
        wants_refund=True
    )
except ValidationError as e:
    for error in e.errors():
        print("Validation error:", "field =", error["loc"], "| error type =", error["type"])

# Example 3: Invalid category
try:
    TicketRecord(
        subscriber_id="TP01234",
        category="refund",
        urgency=3,
        wants_refund=True
    )
except ValidationError as e:
    for error in e.errors():
        print("Validation error:", "field =", error["loc"], "| error type =", error["type"])


Pyparser = PydanticOutputParser(pydantic_object=TicketRecord)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the required fields from the ticket.\n"
        "Follow the output format instructions exactly.\n"
        "{format_instructions}"
    ),
    ("human", "{ticket}")
]).partial(format_instructions=Pyparser.get_format_instructions())

extraction_chain = prompt | call_llm | Pyparser


def extract_ticket(ticket_text, max_retries=2):
    """
    Extract and validate a ticket. Retry parsing failures up to max_retries times by sending the previous invalid response and validation error back to the model.
    """
    global logical_requests
    prompt_value = prompt.invoke({"ticket": ticket_text})
    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    first_failure_type = None
    first_failure_reply = None

    for attempt in range(1, max_retries + 2):

        # Count logical model requests separately from internal 429 retries
        
        logical_requests += 1

        reply = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )
        try:
            record = Pyparser.parse(reply)

            return {
                "status": "valid",
                "attempts": attempt,
                "record": record,
                "first_failure_type": first_failure_type,
                "first_failure_reply": first_failure_reply
            }

        except OutputParserException as exc:
            # Identify whether the first failure was invalid JSON
            # or valid JSON that failed Pydantic schema validation.
            if attempt == 1:
                first_failure_reply = reply
                try:
                    json.loads(reply)
                    first_failure_type = "valid_json_schema_error"
                except Exception as e:
                    first_failure_type = "invalid_json"

            # No more retries remaining
            if attempt == max_retries + 1:
                break

            # Append the invalid response and validation error
            messages.append({
                "role": "assistant",
                "content": reply
            })

            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {str(exc)}"
            })

    return {
        "status": "manual_review",
        "attempts": max_retries + 1,
        "record": None,
        "first_failure_type": first_failure_type,
        "first_failure_reply": first_failure_reply
    }
logical_requests = 0
mock_llm.reset()

results = []

for _, row in tickets_raw_df.iterrows():
    ticket_id = row["ticket_id"]
    ticket_text = str(row["text"])

    result = extract_ticket(ticket_text)

    output_record = {
        "ticket_id": ticket_id,
        "status": result["status"],
        "attempts": result["attempts"],
        "record": (json.loads(result["record"].model_dump_json()) if result["record"] is not None else None),
        "first_failure_type": result["first_failure_type"],
        "first_failure_reply": result["first_failure_reply"]
    }
    results.append(output_record)

os.makedirs("outputs", exist_ok=True)

output_path = "outputs/ticket_extractions.jsonl"

with open(output_path, "w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result) + "\n")

results_df = pd.DataFrame(results)

print("\n--- Extraction outcome counts ---")
print(results_df["status"].value_counts())

print("\n--- Attempt counts ---")
print(results_df["attempts"].value_counts().sort_index())

first_failures = []

recovered_rate_limits = mock_llm._state["calls"] - logical_requests
failure_counts = {
    "invalid_json": 0,
    "valid_json_schema_error": 0
}

result = extract_ticket(ticket_text)

if result["first_failure_type"] is not None:
    failure_counts[result["first_failure_type"]] += 1

# Count successful and manual-review records
status_counts = pd.Series(
    [r["status"] for r in results]
).value_counts()

# Count valid records
valid_records = [
    r["record"] for r in results
    if r["record"] is not None
]

# Count refund requests
refund_count = sum(
    record["wants_refund"] is True
    for record in valid_records
)

# Count null subscriber IDs
null_subscriber_count = sum(
    record["subscriber_id"] is None
    for record in valid_records
)

# Count recovered rate limits
recovered_rate_limits = (
    mock_llm._state["calls"] - logical_requests
)

# Print results
print("\n--- Task 3 Summary ---")

print("Total tickets:", len(results))
print("Valid records:", len(valid_records))
print("Manual review:", status_counts.get("manual_review", 0))

print("\nFirst-attempt failure types:")
print("Invalid JSON:", status_counts.get("invalid_json", 0))
print("Valid JSON but schema error:",
      failure_counts["valid_json_schema_error"])

print("\nRate limits recovered:", recovered_rate_limits)

print("\nValid record statistics:")
print("Wants refund = True:", refund_count)
print("Null subscriber ID:", null_subscriber_count)

for r in results:
    if r["first_failure_type"] == "invalid_json":
        print(r["first_failure_reply"])
        print(r["first_failure_type"])