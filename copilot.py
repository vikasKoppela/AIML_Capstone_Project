import sqlite3
import pandas as pd
from features import build_features, get_features
import joblib
from chromadb.utils import embedding_functions
from rag_policy_assistant import collection
from llm_client import call_llm
import json
from typing import Literal
from pydantic import BaseModel, ValidationError

retention_priority_df = pd.read_csv("outputs/retention_priority.csv")
subscribers_df = pd.read_csv("data/clean/subscribers.csv")
segments_df = pd.read_csv("outputs/segments.csv")

conn = sqlite3.connect("data/tataplay.db")


query1 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, count(*) AS n_success_6m FROM recharges where status='success' GROUP BY subscriber_id HAVING Latest_date<'2026-03-31'", conn)
n_success_6m = query1[["subscriber_id", "n_success_6m"]]

query2 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, count(*) AS n_failed_6m FROM recharges where status='failed' GROUP BY subscriber_id HAVING Latest_date<'2026-03-31'", conn)
n_failed_6m=query2[["subscriber_id","n_failed_6m"]]

query3 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, cast(julianday('2026-03-31') - julianday(max(recharge_date)) as integer) AS recency_days FROM recharges where status='success' GROUP BY subscriber_id ", conn)
recency_days = query3[["subscriber_id","recency_days"]]


retention_df = retention_priority_df.merge(
    n_success_6m,
    on='subscriber_id',
    how='left'
).merge(
    n_failed_6m,
    on='subscriber_id',
    how='left'
).merge(
    recency_days,
    on='subscriber_id',
    how='left'
)

merged_df = retention_df.merge(
    subscribers_df,
    on='subscriber_id',
    how='left'
)
print(merged_df.shape)

model_df = build_features(merged_df)
print(model_df.shape)

best_model = joblib.load("outputs/churn_model.joblib")

subscribers = retention_priority_df["subscriber_id"].to_list()

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High","Medium","Low"]
    recommended_action: str
    policy_source: str

valid_briefs = []


for sub in subscribers:
    sub_df = get_features(sub)
    tenure_months = sub_df["tenure_months"].iloc[0]
    n_failed = sub_df["n_failed_6m"].iloc[0]
    prob = best_model.predict_proba(sub_df)[0][1]
    prob = float(prob)
    churn_prob = merged_df.loc[merged_df["subscriber_id"] == sub,"churn_probability"].iloc[0]
    segment_name = segments_df.iloc[0]["segment_name"]
    assert round(prob, 4)== round(churn_prob, 4),(
        f"Probability mismatch for {sub}: "
        f"Prob={churn_prob:.6f}, "
        f"Model={prob:.6f}"
    )
    if churn_prob >= 0.40:
        risk_band = "High"

    elif churn_prob >= 0.20:
        risk_band = "Medium"

    else:
        risk_band = "Low"

    query = (f"retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges")
    results = collection.query(query_texts=[query],n_results=3)
    chunks = []
    for document, metadata in zip(results["documents"][0],results["metadatas"][0]):
        chunks.append({
            "text": document,
            "source": metadata["source"]
        })

    system_message = """
    RETENTION BRIEF
    You are a telecom customer retention assistant. Reply with one JSON object only. Do not include Markdown, explanations, or text outside the JSON object.
    Use only the supplied policy context to determine the recommended action. Do not invent offers or policy rules.

    Return these fields:
    subscriber_id
    risk_band
    recommended_action
    policy_source

    The policy_source must be the actual policy filename.
    """

    policy_context = ""
    for chunk in chunks:
        policy_context += (
            f"[{chunk['source']}]\n"
            f"{chunk['text']}\n"
        )

    user_message = (
        f"FACTS:\n"
        f"subscriber_id: {sub}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed)}\n"
        f"segment: {segment_name}\n"
        f"\n"
        f"POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    response = call_llm(messages=[
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]
)
    try:
        # Parse JSON
        response_data = json.loads(response)

        # Validate using Pydantic
        brief = RetentionBrief.model_validate(response_data)

        # Consistency checks
        assert brief.subscriber_id == sub
        assert brief.risk_band == risk_band
        assert brief.policy_source == "retention_offers_policy.txt"
    except (json.JSONDecodeError,ValidationError,AssertionError) as e:
        raise ValueError(f"Invalid retention brief: {e}")

    result = brief.model_dump()
    try:
        valid_briefs.append(result)
        print(f"Successfully generated brief: {sub}")
    except Exception as e:
        print(f"Error processing {sub}: {e}")

print("\nRetention Copilot Summary")
print(f"Valid briefs: {len(valid_briefs)}/15")
results_df = pd.DataFrame(valid_briefs)

# Writing retention briefs into json file
with open("outputs/retention_briefs.jsonl","w") as file:
    for line in valid_briefs:
        file.write(json.dumps(line) + "\n")
print("retention_briefs.jsonl saved successfully")
if not results_df.empty:
    print(results_df.columns.tolist())
    print(results_df.head())
    print("\nRisk band counts:")
    print(results_df["risk_band"].value_counts())
    print("\nRecommended action counts:")
    print(results_df["recommended_action"].value_counts())

"""
def build_brief(subscriber_id):
    subscriber_id = str(subscriber_id)
    priority_row = retention_df[retention_df["subscriber_id"] == subscriber_id]

    if priority_row.empty:
        raise ValueError(f"{subscriber_id} not found in priority list")
    saved_probability = float(priority_row.iloc[0]["churn_probability"])

    # 2. Re-score subscriber using saved model
    model_probability, subscriber_df = (get_churn_probability(subscriber_id))

    # 3. Check probability agreement
    assert round(saved_probability, 4) == round(model_probability, 4), (
        f"Probability mismatch for {subscriber_id}: "
        f"CSV={saved_probability:.4f}, "
        f"Model={model_probability:.4f}"
    )

    # Use probability from the priority file
    probability = saved_probability

    # 4. Determine risk band
    risk_band = get_risk_band(probability)

    # 5. Read subscriber facts
    tenure_months = int(
        subscriber_df.iloc[0]["tenure_months"]
    )

    n_failed = int(
        subscriber_df.iloc[0]["n_failed_6m"]
    )

    # 6. Get subscriber segment
    segment = get_segment(subscriber_id)

    # 7. Build retrieval query
    query = create_policy_query(
        risk_band,
        tenure_months,
        n_failed
    )

    # 8. Retrieve top 3 policy chunks
    chunks = retrieve_policy_chunks(
        query,
        top_k=3
    )

    if len(chunks) != 3:
        raise ValueError(
            f"Expected 3 policy chunks, got {len(chunks)}"
        )

    # 9. Create model messages
    system_message, user_message = create_messages(
        subscriber_id,
        risk_band,
        tenure_months,
        n_failed,
        segment,
        chunks
    )

    # 10. Call model
    raw_response = call_retention_model(
        system_message,
        user_message
    )

    # 11. Validate model response
    brief = validate_retention_response(
        raw_response,
        subscriber_id,
        risk_band,
        VALID_POLICY_FILES
    )

    # 12. Return facts and validated brief
    return {
        "subscriber_id": subscriber_id,
        "churn_probability": probability,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "brief": brief.model_dump()
    }
"""



conn.close()