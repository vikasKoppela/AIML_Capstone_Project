# Tata Play Subscriber Retention & Support Copilot — Capstone Project

# Overview

## Project Objective
The objective of this project is to develop an AI-powered Subscriber Retention & Support Copilot for Tata Play that addresses three key business challenges: improving the quality and reliability of subscriber and recharge data through data cleaning and preprocessing, predicting subscriber churn and estimating the monthly revenue at risk to enable proactive retention strategies, and automating customer support and answering policy-related queries using Retrieval-Augmented Generation (RAG). The solution aims to provide actionable retention recommendations, reduce manual support effort, and help improve subscriber satisfaction and business revenue retention.


# Reproduce

1. Created virtual environment:


```bash 
python -m venv venv
````

2. Activated virtual environment (Windows):

```bash
venv\Scripts\activate
```

3. Installed mentioned library versions:

```bash
python -m pip install pandas==3.1.1 numpy==2.4.6 scikit-learn==1.9.1 pydantic==2.14.4 langchain-core==1.8.4 chromadb==1.5.9 joblib==1.6.0  sentence-transformers==6.3.0
```

4. Ran EDA and data cleaning python file :

```bash
python A_EDA_Cleaning.py
```

5. Ran the preprocessing:

```bash
python B_Preprocess_Prediction.py
```

6. Ran the Clustering script :

```bash
python C_Clustering.py
```

7. Ran llm client script:

```bash
python D1_llm_client.py
```

8. Ran rag policy assistant script:

```bash
python D2_rag_policy_assistant.py
```

9. Ran the copilot script:

```bash
python D3_copilot.py
```


# Part A

## Task - 1
- Created a virtuat environment (python -m venv venv)
- Installed allowed libraries
- Written requirements.txt with pip freeze and created gitignore
- Executed python generate_data.py from Terminal. 
Output: generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5

## Task - 2
- Created A_EDA.py to Exploratory Data Analysis. 
Output:-
************ Info belongs to Subscriber.csv **************
|Shape: (2415, 17)

|Data types:
|subscriber_id                  str
|city                           str
|plan_id                        str
|tenure_months                int64
|age                        float64
|payment_mode                   str
|auto_renew                     str
|add_on_count                 int64
|monthly_recharge_inr         int64
|hours_watched_per_week     float64
|hd_hours_per_week          float64
|sports_hours_per_week      float64
|channels_watched             int64
|support_calls_90d            int64
|closure_request_logged         str
|next_cycle_recharge_inr    float64
|churned                      int64
dtype: object

Missing value count:
|subscriber_id                0
|city                         0
|plan_id                      0
|tenure_months                0
|age                         99
|payment_mode               116
|auto_renew                   0
|add_on_count                 0
|monthly_recharge_inr         0
|hours_watched_per_week       0
|hd_hours_per_week            0
|sports_hours_per_week        0
|channels_watched             0
|support_calls_90d            0
|closure_request_logged       0
|next_cycle_recharge_inr    516
|churned                      0
dtype: int64

|Missing value count Percentage:
|subscriber_id               0.000000
|city                        0.000000
|plan_id                     0.000000
|tenure_months               0.000000
|age                         4.099379
|payment_mode                4.803313
|auto_renew                  0.000000
|add_on_count                0.000000
|monthly_recharge_inr        0.000000
|hours_watched_per_week      0.000000
|hd_hours_per_week           0.000000
|sports_hours_per_week       0.000000
|channels_watched            0.000000
|support_calls_90d           0.000000
|closure_request_logged      0.000000
|next_cycle_recharge_inr    21.366460
|churned                     0.000000
dtype: float64

|Exact duplicate rows = 15
|Distinct subscriber Ids = 2400
|Blank age values: 99
|count of age values outside 10-100: 6
|Blank payment_mode values: 116
|distinct raw city spellings = 22
|distinct raw auto_renew spellings = 6
|Blank next_cycle_recharge_inr values: 516

************ Info belongs to Recharges.csv **************
|Shape: (13055, 6)

Data types:
|recharge_id      str
|subscriber_id    str
|recharge_date    str
|amount_inr       str
|status           str
|channel          str
dtype: object

|Missing value count:
|recharge_id      0
|subscriber_id    0
|recharge_date    0
|amount_inr       0
|status           0
|channel          0
dtype: int64

|Missing value count Percentage:
|recharge_id      0.0
|subscriber_id    0.0
|recharge_date    0.0
|amount_inr       0.0
|status           0.0
|channel          0.0
dtype: float64

|Exact duplicate rows = 60
|Distinct recharge Ids = 12995
|values that are not plain numbers = 366
|distinct raw status spellings = 6
|no of rows whose subscriber_id does not exist in recharges = 10

Report:
- Dataset dimensions before and after cleaning.
- Missing values identified and handled.
- Invalid age values identified and handled.
- Duplicate records identified and removed.
- Invalid subscriber IDs identified and handled.
- Categorical inconsistencies identified and standardized.

## Task - 3
************ cleaning subscribers.csv **************
|Subscribers shape after removing exact duplicate rows: (2400, 17)

|city
|Mumbai       524
|Delhi        436
|Chennai      391
|Bengaluru    386
|Hyderabad    262
|Pune         245
|Kolkata      156
|Name: count, dtype: int64

|auto_renew
|No     1355
|Yes    1045
|Name: count, dtype: int64

|missing age count = 104
|missing payment mode count = 114
|Churned subscribers =  514
|Churned subscribers percentage = 21.42 %
|Successfully cleaned the data and saved in data/clean/subscribers.csv

## Task = 4
|************ cleaning recharges.csv **************
- Removed duplicates using drop_duplicates() function. 
|Rows after removing duplicates and subscribers not present in subsciber.csv is: 12985

|status
|success    11442
|failed      1422
|pending      121
|Name: count, dtype: int64

- Rebuilt non numeric amount using **recharges_df["amount_inr"] = pd.to_numeric(recharges_df["amount_inr"], errors="coerce")**
|Rebuild count of non numneric amount: 364
|Data type of recharge_date: datetime64[us]
|Total successful recharge amount INR 6457573.0
|Successfully cleaned the data and saved in data/clean/recharges.csv
|Successfully copied plans data into data/clean/plans.csv
          name
|0  subscribers
|1    recharges
|2        plans

## Task - 5

### Database creation

The three cleaned datasets were stored in a SQLite database named `tataplay.db` using Python's `sqlite3` library and Pandas `to_sql()` method.

The database contains three tables:
- subscribers
- recharges
- plans

All four SQL queries are maintained in `sql/queries.sql` and executed from Python. Results were stored in Pandas DataFrames for validation and analysis.

### Q1 – Revenue by Plan

- Used INNER JOIN to combine recharges, subscribers and plans.
- Considered only successful recharges.
- Calculated total revenue, average recharge amount and distinct subscriber count for each plan.
- Ordered results by total revenue in descending order.

|Q1 - Revenue by plan
       |plan_name  total_revenue  avg_recharge  unique_subscribers
|0       Premium      1471199.0        860.35                 339
|1      Standard      1323622.0        492.60                 559
|2   Standard HD      1283471.0        645.61                 407
|3  Premium Plus      1262398.0       1075.30                 228
|4         Basic       782554.0        326.61                 493
|5    Basic Lite       334329.0        224.83                 298

- Cross-checked the Premium plan results using Pandas merge and groupby.

|Revenue calculated from pandas group for validation (Premium)
|plan_name  total_revenue  avg_recharge  unique_subscribers
|Premium      1471199.0        860.35                 339

### Q2 – Subscribers Who Never Successfully Recharged

- Used LEFT JOIN between subscribers and successful recharges.
- Selected records where the recharge ID was NULL.
- Identified 76 subscribers who never successfully recharged.
- Among them, 68 subscribers had zero tenure months.

An INNER JOIN would exclude subscribers without successful recharges because no matching recharge records exist. Therefore, it would silently hide these 76 subscribers.

|Q2 - Never successfully recharged
    |subscriber_id  tenure_months       city
|0        TP01847              0     Mumbai
|1        TP01369              0     Mumbai
|2        TP00878              1     Mumbai
|3        TP00430              0      Delhi
|4        TP00073              0       Pune
|..           ...            ...        ...
|71       TP01629              0  Hyderabad
|72       TP00644              0    Chennai
|73       TP01134              0      Delhi
|74       TP01486              0    Chennai
|75       TP02029              0    Chennai

|[76 rows x 3 columns]

### Q3 – Ranking Within a City

Used SQL window functions to rank subscribers based on their total successful recharge amount within each city.

Three ranking functions were compared:

- RANK(): Assigns equal ranks to tied values and skips subsequent ranks.
- DENSE_RANK(): Assigns equal ranks to tied values without skipping subsequent ranks.
- ROW_NUMBER(): Assigns a unique sequential number to every subscriber.

|Q3 - City-wise ranking
      |subscriber_id       city   total  rank_no  dense_rank_no  row_num
|0          TP00106  Bengaluru  6876.0        1              1        1
|1          TP00126  Bengaluru  6876.0        1              1        2
|2          TP00552  Bengaluru  6876.0        1              1        3
|3          TP01173  Bengaluru  6876.0        1              1        4
|4          TP01287  Bengaluru  6876.0        1              1        5
|...            ...        ...     ...      ...            ...      ...
|2319       TP00506       Pune   498.0      233             69      233
|2320       TP01261       Pune   498.0      233             69      234
|2321       TP00167       Pune   496.0      235             70      235
|2322       TP01501       Pune   449.0      236             71      236
|2323       TP00701       Pune   248.0      237             72      237

|[2324 rows x 6 columns]

|Q3 - City-wise ranking
      |subscriber_id       city   total  rank_no  dense_rank_no  row_num
|0          TP00106  Bengaluru  6876.0        1              1        1
|1          TP00126  Bengaluru  6876.0        1              1        2
|2          TP00552  Bengaluru  6876.0        1              1        3
|3          TP01173  Bengaluru  6876.0        1              1        4
|4          TP01287  Bengaluru  6876.0        1              1        5
|...            ...        ...     ...      ...            ...      ...
|2319       TP00506       Pune   498.0      233             69      233
|2320       TP01261       Pune   498.0      233             69      234
|2321       TP00167       Pune   496.0      235             70      235
|2322       TP01501       Pune   449.0      236             71      236
|2323       TP00701       Pune   248.0      237             72      237

|[2324 rows x 6 columns]

|per city, how many subscribers have RANK() = 1:
         city  count(*)
|0  Bengaluru        10
|1    Chennai        10
|2      Delhi         5
|3  Hyderabad         5
|4    Kolkata         2
|5     Mumbai         6
|6       Pune         4

|For Kolkata the first four rows:
|   subscriber_id     city   total  rank_no  dense_rank_no  row_num
|0       TP00074  Kolkata  6876.0        1              1        1
|1       TP00917  Kolkata  6876.0        1              1        2
|2       TP00143  Kolkata  6582.0        3              2        3
|3       TP01355  Kolkata  6582.0        3              2        4

### Q4 – Running Total

- Selected successful recharge records for subscriber TP00010.
- Used SUM() OVER() to calculate the cumulative recharge amount.
- Ordered the calculations by recharge date and recharge ID.

|Q4 - Running total
|   subscriber_id recharge_id        recharge_date  amount_inr  running_total
|0       TP00010     R000053  2025-10-15 00:00:00       498.0          498.0
|1       TP00010     R000055  2025-12-15 00:00:00       498.0          996.0
|2       TP00010     R000056  2026-01-15 00:00:00       498.0         1494.0
|3       TP00010     R000057  2026-02-15 00:00:00       498.0         1992.0
|4       TP00010     R000058  2026-03-13 00:00:00       498.0         2490.0

Results:
- Successful recharge records: 5
- Final cumulative recharge amount: INR 2,490


# Part B

## Task - 1

- Q1: what decision the prediction drives
    - The prediction derives the churn probability based on the given features.

- Q2: who acts and what they do differently
    - Retention desk will act, they provide retention offers to the customers who are going to churn next month.

- Q3: the exact target column
    - churned is the exact target column

- Q4: whether the target is a number, a category or absent, and what a wrong prediction costs.
    - The target is binary category. Wrong prediction costs loss in revenue or unneccessary offer amount

## Task - 2
`output` :- 
|recency_days missing for: 76 subscribers

|The twelve numeric features are: ['tenure_months', 'age', 'add_on_count', 'monthly_recharge_inr', 'hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week', 'channels_watched', 'support_calls_90d', 'n_success_6m', 'n_failed_6m', 'recency_days']

|the four categorical features are: ['city', 'plan_id', 'payment_mode', 'auto_renew']

|X - Training/validation/testing = 1440 480 480

|Churners - Training/validation/testing = 308 103 103

- Training set is used for training the model
- Validation set is used for hyperparameter tuning and finding final parameters 
- Testing set is used to test the data after determining final best hyperparameters. Testing set was not used for training or validation.   

Shape after preprocessing: (1440, 31)

- `next_cycle_recharge_inr` and `closure_request_logged` are the two leaky columns. next cycle recharge column says that the customer is going to stay for next month. Where as closure request contain the data about churn customer. 

## Task - 3

Missing values after preprocess transform: 0

Shape after preprocessing: (1440, 31)
The number of output columns are = 31
Learned median age: 38.0
Scaler mean tenure: 22.653
Full-data mean tenure: 22.46
- Scaler mean and full data mean will be different because we are applying preprocessing steps in scaler mean like imputing. Where are full data mean will be calculated on data with null values. 

## Task - 4

************** Baseline (Dummy Classifier)) ***************
|Baseline Accuracy: 0.785
|Baseline Churn F1: 0.0

************** Logistic Regression ***************
Accuracy : 0.833
Precision: 0.646
Recall   : 0.495
F1 Score : 0.56
Grid results:
 [0.42019688 0.52682949 0.53997491 0.54260496 0.5423424 ]
Logistic Regression Best Parameters: {'C': 10}
Best Mean CV F1: 0.507

************** Decision Tree ***************
Standard Deviation: 0.035
Training Accuracy: 1.0
Validation F1: 0.46
   max_depth  train_accuracy  validation_f1
0          1           0.815          0.434
1          2           0.832          0.413
2          3           0.839          0.408
3          4           0.844          0.422
4          5           0.862          0.529
5          6           0.883          0.545
6          7           0.908          0.488
7          8           0.924          0.489
8          9           0.944          0.468
9         10           0.957          0.440
Best max_depth: 6.0
Best validation F1: 0.545

- Decision tree is greedy because as soon as max_depth increases the accuracy will increase. The model tries to get more accuracy. Where as F1 score is maximum at depth 6. Hence choosing max_depth as 6.

************** Random Forest ***************
Training Accuracy: 1.0
Validation F1: 0.51
Random Forest Best Parameters: {'max_depth': 8, 'max_features': 5, 'n_estimators': 100}
Best Mean CV F1: 0.436
Standard Deviation: 0.059

## Task - 5

- The random-forest pipeline (random_state=42) over n_estimators ∈ {50, 100, 150}, max_depth ∈ {3, 4, 5, 6, 8} and max_features ∈ {3, 4, 5}
- 3 * 5 * 3 = 45 
the number of combinations (45) 
- 45 * 5 (Stratified K-folds)
the number of model fits behind the scenes (225)

|Logistic Regression Best Parameters: {'C': 10}
|Best Mean CV F1: 0.507

|Random Forest Best Parameters: {'max_depth': 8, 'max_features': 5, 'n_estimators': 100}
|Best Mean CV F1: 0.436
|Standard Deviation: 0.059

- Random Forest model is more consistent across folds.

## Task - 6

Logistic Regression Cost Curve:
  threshold  FP  FN   cost
      0.10 178  10  65400
      0.15 136  17  61200
      0.20 112  19  56400
      0.25  90  28  60600
      0.30  77  32  61500
      0.35  64  36  62400
      0.40  49  41  63900
      0.45  38  46  66600
      0.50  29  52  71100
      0.55  23  57  75300
      0.60  17  62  79500
      0.65  12  64  80400
      0.70  10  69  85800
      0.75   7  72  88500
      0.80   2  76  91800
      0.85   0  82  98400
      0.90   0  91 109200

Logistic Regression Threshold and cost
Best Threshold: 0.2
Minimum Validation Cost: 56400.0

Random Forest Cost Curve:
  threshold  FP  FN   cost
      0.10 236   5  76800
      0.15 168  11  63600
      0.20 126  15  55800
      0.25  93  22  54300
      0.30  69  27  53100
      0.35  52  36  58800
      0.40  38  39  58200
      0.45  28  48  66000
      0.50  16  59  75600
      0.55  11  72  89700
      0.60   3  83 100500
      0.65   1  89 107100
      0.70   0  91 109200
      0.75   0  99 118800
      0.80   0 102 122400
      0.85   0 102 122400
      0.90   0 103 123600

Random Forest threshold and cost
Best Threshold: 0.3
Minimum Validation Cost: 53100.0

Logistic Regression Test Results
TN : 274
FP : 103
FN : 17
TP : 86
Precision : 0.455
Recall : 0.835
F1 : 0.589
Total Cost : 51300

Random Forest Test Results
TN : 310
FP : 67
FN : 29
TP : 74
Precision : 0.525
Recall : 0.718
F1 : 0.607
Total Cost : 54900
churners: 103
non_churners: 377
No Action Cost: 123600
Offer Everybody Cost: 113100
Selected Model: Random Forest
Selected Threshold: 0.3

- Selectec `Random Forest` model based on the validation cost. It provides a good balance between predictive accuracy and the ability to identify customers who are likely to churn. Although Logistic Regression offer greater interpretability, Random Forest provides better flexibility in capturing complex customer behaviour, while its feature importance scores help the retention desk understand the key factors influencing churn. Therefore, Random Forest was considered a practical choice for prioritising at-risk subscribers and supporting targeted customer retention strategies.

Final Test Results:
Recall: 0.718
F1 Score: 0.607
Total Cost: 54900

cost percentage to the no-action cost: 44.417475728155345


## Task - 7

Top-5 features derived from Random forest:                
feature  importance
num__support_calls_90d        0.20
     num__recency_days        0.09
    num__tenure_months        0.08
     num__n_success_6m        0.08
num__hd_hours_per_week        0.07


features derived from Logistic regression:
num__support_calls_90d : 1.0733778012678938
num__tenure_months : -0.5101574347728414
num__n_failed_6m : 0.2109573269139279

- Random Forest saved to `outputs/churn_model.joblib`
- test scrores saved to `outputs/test_scores.csv`
|Number of rows: 480

- no imputer, scaler, encoder or threshold search saw test rows. I have trained the model on training data, used validation data for hyperparameter tuning. At last testing was data.

# Part C

## Task - 1

Output:-
Shape of cluster_df: (2400, 3)
K=2: inertia=3728.2, silhouttescore=0.420
K=3: inertia=2813.0, silhouttescore=0.346
K=4: inertia=2193.9, silhouttescore=0.340
K=5: inertia=1781.1, silhouttescore=0.343
K=6: inertia=1502.5, silhouttescore=0.344
K=7: inertia=1292.8, silhouttescore=0.364
K=8: inertia=1191.4, silhouttescore=0.336

- K=8 always has lower inertia than K=2 because increasing the number of clusters allows data points to be closer to their assigned centroids, reducing within-cluster distances. K=2 has the best silhouette score here because it provides the strongest balance between clusters and separation between clusters. However, neither metric alone determines the optimal K: inertia naturally decreases as K increases.

## Task - 2

segment_id
0    593
1    543
2    480
3    784
Name: count, dtype: int64

Segment Profile:
    segment_id  subscriber_count  avg_tenure  avg_weekly_hours  avg_monthly_recharge  churn_rate
0           0               593       23.58              7.08                301.33       22.43
1           1               543       34.16             22.24                559.73       13.44
2           2               480       34.20             33.64                942.32       10.62
3           3               784        6.32             14.85                513.51       32.78
segment names:
premium_id=2 
risk_id=3 
loyal_subscribers_id=1 
regular_subscribers_id=0

- the 784-subscriber segment has mean tenure 6.32 months and churn 32.78% (At-Risk)
- the 480-subscriber segment has mean monthly recharge INR 942.32 and churn 10.62% (Premium)

Cluster 0: Distance = 1.7083
Cluster 1: Distance = 2.0937
Cluster 2: Distance = 3.1170
Cluster 3: Distance = 0.1529
Nearest cluster: 3
Nearest cluster name: At-Risk_Subscribers
Nearest distance: 0.1529471858536735
Manual Calculation assignment: 3
KMeans prediction: [3]

- saved `outputs/segments.csv` with all 2400 subscribers.

## Task - 3

Correlation matrix:
                        hours_watched_per_week  hd_hours_per_week  sports_hours_per_week  channels_watched
hours_watched_per_week                   1.000              0.979                  0.947             0.938
hd_hours_per_week                        0.979              1.000                  0.927             0.921
sports_hours_per_week                    0.947              0.927                  1.000             0.891
channels_watched                         0.938              0.921                  0.891             1.000

hours_watched_per_week - hd_hours_per_week = 0.979
hours_watched_per_week - sports_hours_per_week = 0.947
hours_watched_per_week - channels_watched = 0.938
hd_hours_per_week - sports_hours_per_week = 0.927
hd_hours_per_week - channels_watched = 0.921

- After train_test_split
Training rows: 1508
Testing rows: 378

Best Ridge alpha: {'model__alpha': 0.01}
Ridge GridSearchCV R2: 0.9941145214761355

Best Lasso alpha: {'model__alpha': 0.1}
Lasso GridSearchCV R2: 0.994

Linear Regression Cross Validation mean R2: 0.994

Linear Regression Test results:
R2 score = 0.993 
MAE = 20 
RMSE = 25

Ridge Test results:
R2 score = 0.993 
MAE = 20 
RMSE = 25

Lasso Test results:
R2 score = 0.993 
MAE = 20 
RMSE = 25

Lasso removed feature:
['tenure_months', 'hours_watched_per_week', 'channels_watched']

- Lasso drops a correlated, redundant feature because it uses L1 regularization, which encourages some feature coefficients to become exactly zero. When two features provide similar information, Lasso typically retains one and eliminates the other to reduce model complexity and avoid unnecessary redundancy.

Stability Experiment:
Linear Regression coefficient values: 
[np.float64(-5.731494761514398), np.float64(-1.7121639243986948), np.float64(-4.8385570093482055), np.float64(-7.736449235337231), np.float64(-4.733468527153043)]

Ridge coefficient values: [np.float64(13.25981578093536), np.float64(15.553739622958046), np.float64(13.58118931753601), np.float64(13.02367346204125), np.float64(13.786054501391911)]

-population standard deviation:
Linear Regression standard deviation: 1.95
Ridge standard deviation: 0.9

- We feature are correlated we cannot trust the accuracy. We should regularise to get optimal and consistent accuracy for training and testing.

- test subscribers shape = 
(480, 3)

- revenue at risk computation
revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr

['subscriber_id', 'churn_probability', 'churned']

    subscriber_id  churn_probability  predicted_next_recharge_inr  revenue_at_risk_inr         segment_name  churned
180       TP00798               0.82                       973.55               796.00  Premium_Subscribers        1
412       TP02346               0.73                      1012.06               735.79  Premium_Subscribers        1
368       TP02228               0.58                      1194.10               695.89  Premium_Subscribers        1
330       TP00923               0.53                      1298.76               690.81  Premium_Subscribers        1
344       TP00986               0.70                       908.66               640.20  At-Risk_Subscribers        1
265       TP00453               0.58                      1037.07               597.15  At-Risk_Subscribers        1
81        TP00061               0.69                       866.39               596.67  At-Risk_Subscribers        1
206       TP01620               0.65                       893.39               583.63  At-Risk_Subscribers        1
127       TP00188               0.66                       784.09               515.33    Loyal_Subscribers        1
155       TP02317               0.44                      1116.04               494.27  Premium_Subscribers        1
70        TP01548               0.37                      1320.75               483.71  Premium_Subscribers        1
121       TP01015               0.40                      1195.13               480.60  Premium_Subscribers        1
210       TP00834               0.65                       726.82               473.37  At-Risk_Subscribers        1
86        TP00447               0.44                      1059.25               469.76  At-Risk_Subscribers        1
43        TP02113               0.75                       621.59               463.35    Loyal_Subscribers        1

Total revenue at risk: 8716.53

Number of subscribers who actually churned: 15

`outputs/retention_priority.csv` saved successfully!

- This list is generated using test-set subscribers whose actual churn outcomes are already known; therefore, it demonstrates how the retention prioritisation method works.


# Part D

## Task - 1

- By default, the application runs in mock mode to enable testing and demonstration without requiring an external API call. To enable live LLM integration, set the environment variable LLM_MODE=live and configure the required API endpoint URL and API key through environment variables. In live mode, the same application function uses requests.post to send requests, with the API key securely collected from the environment.

- the code must never contain a key

`Output:-`
(a) 
Missing Authorization headers
 401 {'error': {'message': 'Missing or invalid Authorization header'}}

Wrong URL
 404 {'error': {'message': 'Not Found'}}

(b)
Token limit=3
finish reason: length. 
Response truncated: max_tokens limit reached.
Truncated response: I am

(c) Model memory:- 
Without previous conversation: I do not know your name.
With previous conversation: Your name is Asha.

(d) - Rate-limit retry:-
Successful requests: 30
Total mock API calls: 33
Recovered rate limits: 3

## Task - 2

- Shape of `data/raw/tickets.csv`
|(146, 4)

|WEAK PROMPT
|----------------------------------------
|Valid labels: 0 out of 146
|Correct predictions: 0 out of 146
|Accuracy: 0.00%
|Total API calls: 164
|Recovered rate limits: 18

|STRONG ZERO-SHOT PROMPT
|----------------------------------------
|Valid labels: 146 out of 146
|Correct predictions: 123 out of 146
|Accuracy: 84.25%
|Total API calls: 164
|Recovered rate limits: 18

|FEW-SHOT PROMPT
|----------------------------------------
|Valid labels: 146 out of 146
|Correct predictions: 142 out of 146
|Accuracy: 97.26%
|Total API calls: 164
|Recovered rate limits: 18

|Incorrectly classified few-shot tickets:
    ticket_id true_category zero_shot      few_shot
|39      T0041   plan_change   billing       billing
|91      T0094  cancellation    signal        signal
|106     T0110        signal    signal  cancellation
|132     T0136        signal    signal  cancellation

- All four tickets have two different things, a recharge and a plan change, or cancellation and signal problems.

- By adding more few-shot examples containing multiple customer intents may get these right.
- By introducing a rule to identify customer request based on observing secondary issues rather than only primary issue.


## Task - 3

`Output:-`

|String urgency converted: 3

|Urgency data type: int
|Validation error: field = ('urgency',) | error type = less_than_equal
|Validation error: field = ('category',) | error type = literal_error

|--- Extraction outcome counts ---
|status
|valid            146
|manual_review      4
|Name: count, dtype: int64

|--- Attempt counts ---
|attempts
|1    118
|2     28
|3      4
|Name: count, dtype: int64

|--- Task 3 Summary ---
|Total tickets: 150
|Valid records: 146
|Manual review: 4

|First-attempt failure types:
|Invalid JSON: 16
|Valid JSON but schema error: 16

|Rate limits recovered: 23

|Valid record statistics:
|Wants refund = True: 31
|Null subscriber ID: 75


## Task - 4

- I have used Chroma's built-in embedding_functions.ONNXMiniLM_L6_V2() as I was getting error for PyTorch 2.6.

`Output :-`

|cancellation_policy - 2
|plan_change_policy - 3
|recharge_and_refund_policy - 3
|retention_offers_policy - 3
|technical_support_policy - 2
|Total chunk count - 13

|Stored chunks: 13

|Correct sources count for k=3: 12
|Correct sources count for k=1: 12

|Answerable Top-1 similarities 0.334 to 0.637, mean = 0.514

|Un Answerable similarities: [0.069, -0.047, 0.295, 0.304]

|Keyword baseline accuracy: 9 / 12

|Rejection Threshold: 0.31884780526161194

|Grounded Answers containing expected fact = 12

|ungrounded fallback sentences count = 0

|Un Grounded Answer: As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
-  with the ungrounded prompt every question receives the same confident invented answer.

|Evaluation saved successfully! - `outputs/rag_eval.csv`

|cancellation_policy.txt - 4
|plan_change_policy.txt - 5
|recharge_and_refund_policy.txt - 6
|retention_offers_policy.txt - 5
|technical_support_policy.txt - 5
|Total small chunks: 25
|Stored small chunks: 25

|Expected facts in top 3 chunks: 11 / 12

|Small chunk grounded answers containing expected facts: 8 / 12

- Smaller chunks can lose information because splitting documents into very small segments may separate important context that depend on surrounding sentences. As a result, the retrieval system may return incomplete information, making it harder for the LLM to generate accurate and contextually relevant answers.

## Task - 5

|Successfully generated brief: TP00798
|Successfully generated brief: TP02346
|Successfully generated brief: TP02228
|Successfully generated brief: TP00923
|Successfully generated brief: TP00986
|Successfully generated brief: TP00453
|Successfully generated brief: TP00061
|Successfully generated brief: TP01620
|Successfully generated brief: TP00188
|Successfully generated brief: TP02317
|Successfully generated brief: TP01548
|Successfully generated brief: TP01015
|Successfully generated brief: TP00834
|Successfully generated brief: TP00447
|Successfully generated brief: TP02113

|Retention Copilot Summary
|Valid briefs: 15/15

|`retention_briefs.jsonl` saved successfully

|['subscriber_id', 'risk_band', 'recommended_action', 'policy_source']
  |subscriber_id risk_band                                 recommended_action                policy_source
|0       TP00798      High  Offer an auto-renew setup call and a 7 day gra...  retention_offers_policy.txt
|1       TP02346      High  Offer an auto-renew setup call and a 7 day gra...  retention_offers_policy.txt
|2       TP02228      High  Offer a loyalty discount of 15 percent on the ...  retention_offers_policy.txt
|3       TP00923      High  Offer a loyalty discount of 15 percent on the ...  retention_offers_policy.txt
|4       TP00986      High             Offer a free add-on pack for 2 months.  retention_offers_policy.txt

|Risk band counts:
|risk_band
|High      14
|Medium     1
|Name: count, dtype: int64

|Recommended action counts:
|recommended_action
|Offer a free add-on pack for 2 months.                                 6
|Offer an auto-renew setup call and a 7 day grace extension.            4
|Offer a loyalty discount of 15 percent on the next three recharges.    4
|No retention offer applies; keep monitoring the account.               1
|Name: count, dtype: int64

# Limitations and Next Steps

## Limitations
- Used synthetic subscriber and recharge data instead of actual customer records. Although the dataset simulates real customer behaviour, the patterns may not fully represent real world subscriber behaviour.
- The retention priority list is created using test data where we already know which subscribers churned. Therefore, it only demonstrates how the prioritisation process works and does not show how accurately it can identify customers who may churn in the future.
- LLM execution uses a deterministic mock response rather than an actual Large Language Model. 


## Next Steps
- Replace synthetic data with real world customer data to understand actual pattern 
- Use historical records to check how well the model is able to predict the churn
- Develop an interactive retention dashboard or application that helps retention teams to identify at-risk subscribers,  churn customers, and access relevant retention recommendations.
