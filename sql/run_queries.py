import sqlite3
import pandas as pd

conn = sqlite3.connect("../naija_loan_risk.db")

queries = {
    "Query 1: Customer Segmentation by Risk Tier": """
        SELECT risk_tier, COUNT(*) AS total_customers,
            ROUND(AVG(loan_amount_ngn), 2) AS avg_loan_amount_ngn,
            ROUND(AVG(debt_to_income_ratio), 4) AS avg_dti,
            SUM(loan_defaulted) AS total_defaults,
            ROUND(SUM(loan_defaulted) * 100.0 / COUNT(*), 2) AS default_rate_pct
        FROM loan_data GROUP BY risk_tier ORDER BY default_rate_pct DESC;
    """,
    "Query 2: Cohort Analysis — Repayment Rate by Loan Tenure": """
        SELECT
            CASE
                WHEN loan_tenure_months <= 6  THEN '1-6 months'
                WHEN loan_tenure_months <= 12 THEN '7-12 months'
                WHEN loan_tenure_months <= 24 THEN '13-24 months'
                ELSE '25+ months'
            END AS tenure_bucket,
            COUNT(*) AS total_customers,
            SUM(loan_defaulted) AS total_defaults,
            ROUND(SUM(loan_defaulted) * 100.0 / COUNT(*), 2) AS default_rate_pct,
            ROUND((1 - SUM(loan_defaulted) * 1.0 / COUNT(*)) * 100, 2) AS repayment_rate_pct
        FROM loan_data GROUP BY tenure_bucket ORDER BY MIN(loan_tenure_months);
    """,
    "Query 3: Top 10 Loan Purposes Among Defaulters": """
        SELECT loan_purpose,
            COUNT(*) AS total_defaulters,
            ROUND(AVG(loan_amount_ngn), 2) AS avg_loan_amount_ngn,
            ROUND(AVG(debt_to_income_ratio), 4) AS avg_dti
        FROM loan_data
        WHERE loan_defaulted = 1
        GROUP BY loan_purpose
        ORDER BY total_defaulters DESC
        LIMIT 10;
    """,
    "Query 4: Average DTI by Employment Type": """
        SELECT employment_type,
            COUNT(*) AS total_customers,
            ROUND(AVG(debt_to_income_ratio), 4) AS avg_dti,
            ROUND(AVG(loan_amount_ngn), 2) AS avg_loan_amount_ngn,
            ROUND(SUM(loan_defaulted) * 100.0 / COUNT(*), 2) AS default_rate_pct
        FROM loan_data
        GROUP BY employment_type
        ORDER BY avg_dti DESC;
    """,
    "Query 5: High Risk Customers — Monthly Spend Exceeds 80% of Income": """
        SELECT customer_id, employment_type, monthly_income_ngn,
            monthly_spend_ngn,
            ROUND(monthly_spend_ngn * 100.0 / monthly_income_ngn, 2) AS spend_pct_of_income,
            risk_tier, loan_defaulted
        FROM loan_data
        WHERE monthly_spend_ngn > 0.8 * monthly_income_ngn
        ORDER BY spend_pct_of_income DESC
        LIMIT 20;
    """
}

for title, query in queries.items():
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    df = pd.read_sql_query(query, conn)
    print(df.to_string(index=False))

conn.close()