"""Small SQLite persistence layer for assessments and normalized transactions."""
from __future__ import annotations
import json, sqlite3
from pathlib import Path
import pandas as pd

class LoanLensDB:
    def __init__(self,path="data/loanlens.db"):
        Path(path).parent.mkdir(parents=True,exist_ok=True); self.path=path; self.init()
    def connect(self): return sqlite3.connect(self.path)
    def init(self):
        with self.connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS assessments (id INTEGER PRIMARY KEY, customer_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, tier TEXT, priority REAL, capacity REAL, intention REAL, seriousness REAL, safe_emi REAL, loan_amount REAL, features_json TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS transactions (customer_id TEXT, txn_id TEXT, txn_date TEXT, description TEXT, direction TEXT, amount REAL, balance REAL, category TEXT, expense_class TEXT)")
    def save(self,customer_id,txns,scores,capacity,features):
        with self.connect() as c:
            c.execute("INSERT INTO assessments(customer_id,tier,priority,capacity,intention,seriousness,safe_emi,loan_amount,features_json) VALUES(?,?,?,?,?,?,?,?,?)",(customer_id,scores["lead_tier"],scores["priority_score"],scores["capacity_score"],scores["intention_score"],scores["seriousness_score"],capacity["recommended_emi"],capacity["safe_loan_amount"],json.dumps(features)))
            c.execute("DELETE FROM transactions WHERE customer_id=?",(customer_id,))
            rows=[(r.customer_id,r.txn_id,str(r.date),r.description,r.direction,float(r.amount),None if pd.isna(r.balance) else float(r.balance),r.merchant_category,r.expense_class) for r in txns.itertuples()]
            c.executemany("INSERT INTO transactions VALUES(?,?,?,?,?,?,?,?,?)",rows)
    def recent(self,limit=20):
        with self.connect() as c: return pd.read_sql_query("SELECT customer_id,tier,priority,capacity,intention,seriousness,created_at FROM assessments ORDER BY id DESC LIMIT ?",c,params=(limit,))
