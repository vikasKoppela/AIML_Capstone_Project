from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
import re
from mock_llm import STOP
from llm_client import call_llm

def chunk_text(text, size=400, overlap=60):
    """
    Split text into overlapping character chunks. Default positions: 0, 340, 680, ...
    """
    chunks = []
    step = size - overlap

    for start in range(0, len(text), step):
        # Stop when the remaining text is only already-covered overlap
        if start + overlap >= len(text):
            break

        chunk = text[start:start + size]
        chunks.append(chunk)

    return chunks


# Load all policy documents
with open("data/policies/cancellation_policy.txt", "r") as f1:
    file1 = f1.read()

chunks1 = chunk_text(file1)

with open("data/policies/plan_change_policy.txt", "r") as f2:
    file2 = f2.read()

chunks2 = chunk_text(file2)

with open("data/policies/recharge_and_refund_policy.txt", "r") as f3:
    file3 = f3.read()

chunks3 = chunk_text(file3)

with open("data/policies/retention_offers_policy.txt", "r") as f4:
    file4 = f4.read()

chunks4 = chunk_text(file4)

with open("data/policies/technical_support_policy.txt", "r") as f5:
    file5 = f5.read()

chunks5 = chunk_text(file5)

Total_chunk_count = (len(chunks1)+len(chunks2)+len(chunks3)+len(chunks4)+len(chunks5))

print("cancellation_policy -", len(chunks1))

print("plan_change_policy -", len(chunks2))

print("recharge_and_refund_policy -", len(chunks3))

print("retention_offers_policy -", len(chunks4))

print("technical_support_policy -", len(chunks5))

print("Total chunk count -", Total_chunk_count)

# Embedding

#embedding_function = (embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2"))
embedding_function = embedding_functions.ONNXMiniLM_L6_V2()
# Create an in-memory ChromaDB client
client = chromadb.Client()

# Create collection using cosine distance
collection = client.create_collection(
    name="policy_collection",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

all_chunks = []

policy_data = [
    ("cancellation_policy.txt", chunks1),
    ("plan_change_policy.txt", chunks2),
    ("recharge_and_refund_policy.txt", chunks3),
    ("retention_offers_policy.txt", chunks4),
    ("technical_support_policy.txt", chunks5)
]

for source, chunks in policy_data:
    for index, chunk in enumerate(chunks):
        all_chunks.append({
            "id": f"{source}_{index}",
            "source": source,
            "chunk": index,
            "text": chunk
        })

collection.add(
    ids=[item["id"] for item in all_chunks],
    documents=[item["text"] for item in all_chunks],
    metadatas=[{"source": item["source"], "chunk": item["chunk"]} for item in all_chunks]
)

print("Stored chunks:", collection.count())

def retrieve(query, k=3):
    results = collection.query(query_texts=[query], n_results=k)
    retrieved_chunks = []
    for i in range(len(results["ids"][0])):
        retrieved_chunks.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - results["distances"][0][i],
            "text": results["documents"][0][i]
        })

    return retrieved_chunks

eval_df = pd.read_csv("data/raw/policy_eval.csv")

questions = eval_df["question"].to_list()
sources = eval_df["expected_file"].to_list()
facts = eval_df["expected_fact"].to_list()

correct1 = correct3 = 0
similarities = []
for question, source in zip(questions, sources):
    result3 = retrieve(question)
    result_source3 = [item["source"] for item in result3]
    if source in result_source3:
        correct3 += 1
    result1 = retrieve(question, k=1)
    if source == result1[0]["source"]:
        correct1 += 1
    similarities.append(result1[0]["similarity"])
eval_df["similarities"] = similarities
print("Correct sources count for k=3:", correct3)

print("Correct sources count for k=1:", correct1)

Answerable = eval_df[~eval_df["expected_file"].isna()]
UnAnswerable = eval_df[eval_df["expected_file"].isna()]
Ans_Simi = Answerable["similarities"]
print(f"Answerable Top-1 similarities {Ans_Simi.min():.3f} to {Ans_Simi.max():.3f}, mean = {Ans_Simi.mean():.3f}")

print("Un Answerable similarities:", UnAnswerable["similarities"].round(3).to_list())

# Keyword base similarity
policy_files = {
    "cancellation_policy.txt": file1,
    "plan_change_policy.txt": file2,
    "recharge_and_refund_policy.txt": file3,
    "retention_offers_policy.txt": file4,
    "technical_support_policy.txt": file5
}

def keyword_baseline(question):

    question_words = set(re.findall(r"[a-z]+", question.lower()))
    question_words = question_words - set(STOP)

    scores = {}

    for filename, text in policy_files.items():
        policy_words = set(re.findall(r"[a-z]+", text.lower()))
        policy_words = policy_words - set(STOP)

        scores[filename] = len(question_words.intersection(policy_words))

    # Highest score wins; alphabetical order breaks ties
    best_file = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[0][0]

    return best_file


keyword_correct = 0

for question, file in zip(questions, sources):
    predicted_file = keyword_baseline(question)
    if predicted_file == file:
            keyword_correct += 1

print("Keyword baseline accuracy:", keyword_correct, "/ 12")

# Rejection Threshold
Ans_min_sim = Ans_Simi.min()
UnAns_max_sim = UnAnswerable["similarities"].max()

Reject_threshold = (Ans_min_sim + UnAns_max_sim)/2
print("Rejection Threshold:", Reject_threshold)

def answer(question):
    retrieved_chunks = retrieve(question, k=3)
    top_similarity = retrieved_chunks[0]["similarity"]

    # Reject questions with low similarity
    if top_similarity < Reject_threshold:
        return ("I don't have enough information to answer that.",[])

    # Prepare context from the three retrieved chunks
    context = "\n\n".join(f"[{item['source']}]\n{item['text']}"for item in retrieved_chunks)

    system_prompt = """
    POLICY ASSISTANT

    Answer the question using only the CONTEXT provided below. Do not use outside knowledge or make assumptions. 
    If the answer is not available in the context, say: I don't have enough information to answer that.
    """

    user_prompt = f"""CONTEXT: 
    {context}
    \n\nQUESTION: 
    {question}"""

    response = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])


    retrieved_sources = [item["source"] for item in retrieved_chunks]

    return response, retrieved_sources


# Ungrounded function
def answer_ungrounded(question):
    messages = [{
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }]

    response = call_llm(messages)
    return response
grounded = ungrounded = 0

print("lengths=", len(questions), len(facts), len(sources))
for question, fact, source in zip(questions, facts, sources):
    response1, sources1 = answer(question)
    response2 = answer_ungrounded(question)
    if str(fact) in response1:
        grounded += 1
    if str(fact) in response2:
        ungrounded += 1

print("Grounded Answers containing expected fact =", grounded)
print("ungrounded fallback sentences count =", ungrounded)
print("Un Grounded Answer:", response2)

final_results = []

for question, source in zip(questions, sources):
    retrieved = retrieve(question, k=3)
    grounded_response, sources = answer(question)
    ungrounded_response = answer_ungrounded(question)
    final_results.append({
        "question": question,
        "expected_file": source,
        "top1_source": retrieved[0]["source"],
        "top1_similarity": retrieved[0]["similarity"],
        "hit_at_3": (source in [item["source"] for item in retrieved] if pd.notna(source) else False),
        "grounded_answer": grounded_response,
        "ungrounded_answer": ungrounded_response
    })

final_eval_df = pd.DataFrame(final_results)

final_eval_df.to_csv("outputs/rag_eval.csv", index=False)

print("Evaluation saved successfully!")


# Limiting Size to 200
small_chunks1 = chunk_text(file1, size=200, overlap=30)
small_chunks2 = chunk_text(file2, size=200, overlap=30)
small_chunks3 = chunk_text(file3, size=200, overlap=30)
small_chunks4 = chunk_text(file4, size=200, overlap=30)
small_chunks5 = chunk_text(file5, size=200, overlap=30)

small_policy_data = [
    ("cancellation_policy.txt", small_chunks1),
    ("plan_change_policy.txt", small_chunks2),
    ("recharge_and_refund_policy.txt", small_chunks3),
    ("retention_offers_policy.txt", small_chunks4),
    ("technical_support_policy.txt", small_chunks5)
]

for source, chunks in small_policy_data:
    print(source, "-", len(chunks))

small_total_chunks = sum(len(chunks) for source,chunks in small_policy_data)

print("Total small chunks:", small_total_chunks)

small_collection = client.create_collection(
    name="policy_collection_small",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

small_all_chunks = []

for source, chunks in small_policy_data:
    for index, chunk in enumerate(chunks):
        small_all_chunks.append({
            "id": f"small_{source}_{index}",
            "source": source,
            "chunk": index,
            "text": chunk
        })

small_collection.add(
    ids=[item["id"] for item in small_all_chunks],
    documents=[item["text"] for item in small_all_chunks],
    metadatas=[
        {
            "source": item["source"],
            "chunk": item["chunk"]
        }
        for item in small_all_chunks
    ]
)

print("Stored small chunks:", small_collection.count())

def retrieve_small(query, k=3):
    results = small_collection.query(query_texts=[query], n_results=k)
    retrieved_chunks = []
    for i in range(len(results["ids"][0])):
        retrieved_chunks.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - results["distances"][0][i],
            "text": results["documents"][0][i]
        })

    return retrieved_chunks

small_results = []

answerable_df = eval_df[eval_df["expected_file"].notna()]

for question, fact, source in zip(questions, facts, sources):
    retrieved = retrieve_small(question, k=3)
    retrieved_sources = [item["source"] for item in retrieved]
    combined_text = " ".join(item["text"] for item in retrieved).lower()
    small_results.append({
        "question": question,
        "expected_file": source,
        "expected_fact": str(fact),
        "hit_at_3": source in retrieved_sources,
        "fact_in_top3": str(fact) in combined_text
    })
    print(small_results)
print(small_results)
small_eval_df = pd.DataFrame(small_results)
print("Evaluation rows:", len(small_eval_df))
print(small_eval_df["hit_at_3"].isna().sum())
print(small_eval_df["hit_at_3"].unique())
print("Correct policy files in top 3:", small_eval_df['hit_at_3'].sum(), "/ 12")

print("Expected facts in top 3 chunks:",small_eval_df['fact_in_top3'].sum(),"/ 12")

def answer_small(question):
    retrieved_chunks = retrieve_small(question, k=3)
    top_similarity = retrieved_chunks[0]["similarity"]
    if top_similarity < Reject_threshold:
        return "I don't have enough information to answer that."

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved_chunks
    )

    system_prompt = """
    POLICY ASSISTANT

    Answer the question using only the CONTEXT provided below.
    Do not use outside knowledge or make assumptions.
    If the answer is not available in the context,
    say: I don't have enough information to answer that.
    """

    user_prompt = f"""CONTEXT:
{context}

QUESTION:
{question}"""

    response = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])

    return response

small_answer_correct = 0

for _, row in answerable_df.iterrows():

    response = answer_small(row["question"])

    expected_fact = str(row["expected_fact"]).lower()

    if expected_fact in str(response).lower():
        small_answer_correct += 1

print(
    "Small chunk grounded answers containing expected facts:",
    small_answer_correct,
    "/ 12"
)