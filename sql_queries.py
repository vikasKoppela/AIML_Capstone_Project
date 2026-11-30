import sqlite3
import pandas as pd
import os

conn = sqlite3.connect('data/tataplay.db')

with open('data/sql/queries.sql', 'r') as f:
    sql_content = f.read()

queries = [query.strip()
    for query in sql_content.split(';')
    if query.strip()
]

q1_df = pd.read_sql_query(queries[0], conn)

q2_df = pd.read_sql_query(queries[1], conn)


q3a_df = pd.read_sql_query(queries[2], conn)

q3b_df = pd.read_sql_query(queries[3], conn)

q3c_df = pd.read_sql_query(queries[4], conn)

q4_df = pd.read_sql_query(queries[5], conn)

print("Q1 - Revenue by plan\n", q1_df)

print("Q2 - Never successfully recharged\n", q2_df)

print("Q3 - City-wise ranking\n",q3a_df)

print("per city, how many subscribers have RANK() = 1:\n", q3b_df)

print("For Kolkata the first four rows:\n", q3c_df)

print("Q4 - Running total\n", q4_df)