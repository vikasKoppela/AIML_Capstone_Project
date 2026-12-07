# Tata Play Subscriber Retention & Support Copilot — Capstone Project

# Overview

## Project Objective
The objective of this project is to develop an AI-powered Subscriber Retention & Support Copilot for Tata Play that addresses three key business challenges: improving the quality and reliability of subscriber and recharge data through data cleaning and preprocessing, predicting subscriber churn and estimating the monthly revenue at risk to enable proactive retention strategies, and automating customer support and answering policy-related queries using Retrieval-Augmented Generation (RAG). The solution aims to provide actionable retention recommendations, reduce manual support effort, and help improve subscriber satisfaction and business revenue retention.


## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- K-Means Clustering
- ChromaDB
- Sentence Transformers
- Retrieval-Augmented Generation (RAG)

# Reproduce

Execute the following commands from the repository root directory in the specified order.

1. Create virtual environment:

```bash
python -m venv venv
```

2. Activate virtual environment (Windows):

```bash
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run data preprocessing and model training:

```bash
python preprocessing.py
```

5. Run the RAG policy assistant:

```bash
python rag_policy_assistant.py
```

6. Run the retention copilot:

```bash
python copilot.py
```

# Part A

## Task - 1
- Created a virtuat environment (python -m venv venv)
- Installed allowed libraries
- Written requirements.txt with pip freeze and created gitignore
- Executed python generate_data.py from Terminal. 
Output: generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5

## Task -2
- Created A_EDA.py to Exploratory Data Analysis. 
Output:-
************ Info belongs to Subscriber.csv **************
Shape: (2415, 17)

Data types:
 subscriber_id                  str
city                           str
plan_id                        str
tenure_months                int64
age                        float64
payment_mode                   str
auto_renew                     str
add_on_count                 int64
monthly_recharge_inr         int64
hours_watched_per_week     float64
hd_hours_per_week          float64
sports_hours_per_week      float64
channels_watched             int64
support_calls_90d            int64
closure_request_logged         str
next_cycle_recharge_inr    float64
churned                      int64
dtype: object

Missing value count:
 subscriber_id                0
city                         0
plan_id                      0
tenure_months                0
age                         99
payment_mode               116
auto_renew                   0
add_on_count                 0
monthly_recharge_inr         0
hours_watched_per_week       0
hd_hours_per_week            0
sports_hours_per_week        0
channels_watched             0
support_calls_90d            0
closure_request_logged       0
next_cycle_recharge_inr    516
churned                      0
dtype: int64

Missing value count Percentage:
 subscriber_id               0.000000
city                        0.000000
plan_id                     0.000000
tenure_months               0.000000
age                         4.099379
payment_mode                4.803313
auto_renew                  0.000000
add_on_count                0.000000
monthly_recharge_inr        0.000000
hours_watched_per_week      0.000000
hd_hours_per_week           0.000000
sports_hours_per_week       0.000000
channels_watched            0.000000
support_calls_90d           0.000000
closure_request_logged      0.000000
next_cycle_recharge_inr    21.366460
churned                     0.000000
dtype: float64

Exact duplicate rows = 15
Distinct subscriber Ids = 2400
Blank age values: 99
count of age values outside 10-100: 6
Blank payment_mode values: 116
distinct raw city spellings = 22
distinct raw auto_renew spellings = 6
Blank next_cycle_recharge_inr values: 516

************ Info belongs to Recharges.csv **************
Shape: (13055, 6)

Data types:
 recharge_id      str
subscriber_id    str
recharge_date    str
amount_inr       str
status           str
channel          str
dtype: object

Missing value count:
 recharge_id      0
subscriber_id    0
recharge_date    0
amount_inr       0
status           0
channel          0
dtype: int64

Missing value count Percentage:
 recharge_id      0.0
subscriber_id    0.0
recharge_date    0.0
amount_inr       0.0
status           0.0
channel          0.0
dtype: float64

Exact duplicate rows = 60
Distinct recharge Ids = 12995
values that are not plain numbers = 366
distinct raw status spellings = 6
no of rows whose subscriber_id does not exist in recharges = 10

Report:
- Dataset dimensions before and after cleaning.
- Missing values identified and handled.
- Invalid age values identified and handled.
- Duplicate records identified and removed.
- Invalid subscriber IDs identified and handled.
- Categorical inconsistencies identified and standardized.

## Data Quality Findings

| Finding | Result |
|---|---|
| Initial subscriber records | To be filled |
| Missing IDs | To be filled |
| Invalid age records | To be filled |
| Duplicate records | To be filled |
| Final cleaned records | To be filled |

# Part B

## Exploratory Data Analysis and Churn Prediction

Report:
- Important EDA findings.
- Train-test split details.
- Preprocessing and feature engineering.
- Models evaluated.
- Best-performing model.
- Evaluation metrics.

## Model Performance

| Metric | Result |
|---|---|
| Accuracy | To be filled |
| Precision | To be filled |
| Recall | To be filled |
| F1-score | To be filled |
| ROC-AUC | To be filled |

## Feature Importance

Report the five most important features from the best Random Forest model.

| Rank | Feature | Importance |
|---|---|---|
| 1 | To be filled | To be filled |
| 2 | To be filled | To be filled |
| 3 | To be filled | To be filled |
| 4 | To be filled | To be filled |
| 5 | To be filled | To be filled |

# Part C

## Customer Segmentation and Retention Analysis

Report:
- Clustering algorithm and selected number of clusters.
- Cluster sizes.
- Important characteristics of each cluster.
- Churn distribution across clusters.
- High-risk subscriber identification.
- Retention recommendations.

# Part D

## RAG Policy Assistant and Retention Copilot

Report:
- Documents used in the policy knowledge base.
- Embedding model used.
- Vector database used.
- Retrieval configuration.
- Evaluation questions and results.
- Churn probability and risk classification.
- Retention recommendations generated.
- Sample retention briefs.

# Limitations and Next Steps

## Limitations
- Model predictions depend on the quality and representativeness of historical data.
- Churn patterns may change over time.
- Clustering results depend on selected features and parameters.
- RAG responses depend on the quality and coverage of policy documents.
- Recommendations require business validation before implementation.

## Next Steps
- Incorporate additional customer behavioral features.
- Monitor model performance and data drift.
- Evaluate alternative classification algorithms.
- Improve policy document coverage and retrieval quality.
- Integrate the retention copilot with a customer relationship management system.
