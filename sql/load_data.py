import sqlite3
import pandas as pd

# Load CSV
df = pd.read_csv("../naija_loan_risk_dataset.csv")

# Create SQLite database
conn = sqlite3.connect("../naija_loan_risk.db")

# Load dataframe into SQLite table
df.to_sql("loan_data", conn, if_exists="replace", index=False)

print(f"✅ Database created successfully!")
print(f"✅ {len(df)} rows loaded into 'loan_data' table")
print(f"✅ Columns: {list(df.columns)}")

conn.close()
