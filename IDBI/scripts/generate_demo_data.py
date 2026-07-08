"""Generate five behaviorally distinct, reproducible LoanLens demo customers."""
from pathlib import Path
import numpy as np
import pandas as pd

PERSONAS={
 "CUST_1001":("Aarav Mehta","Disciplined salaried",125000,.16,.14,.08,65000),
 "CUST_1002":("Rohan Shah","High-income risky spender",160000,.08,.52,.18,35000),
 "CUST_1003":("Kavya Nair","Gig worker with irregular income",90000,.22,.22,.10,42000),
 "CUST_1004":("Meera Iyer","Existing EMI disciplined borrower",105000,.18,.19,.24,48000),
 "CUST_1005":("Dev Patel","Window shopper",72000,.02,.38,.08,25000),
}
CLICKSTREAM={
 "CUST_1001":[2,5,24,1,1,5,1,1],"CUST_1002":[3,3,9,1,0,3,0,1],"CUST_1003":[2,4,18,1,1,4,0,1],"CUST_1004":[3,6,29,1,1,6,1,1],"CUST_1005":[1,0,2,0,0,1,0,1]}

def generate(out_dir="data",seed=21):
 rng=np.random.default_rng(seed); root=Path(out_dir);(root/"personas").mkdir(parents=True,exist_ok=True); all_rows=[]
 for cid,(name,persona,income,save_rate,want_rate,emi_rate,start_balance) in PERSONAS.items():
  rows=[];balance=float(start_balance);start=pd.Timestamp("2025-07-01")
  for m in range(12):
   month=start+pd.DateOffset(months=m); actual_income=income*(1+rng.normal(0,.20 if "Gig worker" in persona else .015)); fixed=[(1,"SALARY OR CLIENT RECEIPT",actual_income,"credit"),(3,"HOUSE RENT UPI",income*.22,"debit"),(5,"NACH PERSONAL LOAN EMI",income*emi_rate,"debit"),(7,"SIP GROWW MUTUAL FUND",income*save_rate,"debit"),(9,"AIRTEL ELECTRICITY UTILITY BILL",2600,"debit"),(11,"DMART GROCERY",7200,"debit")]
   for day,desc,amount,direction in fixed:
    balance+=amount if direction=="credit" else -amount;rows.append([month+pd.Timedelta(days=day-1),desc,0 if direction=="credit" else amount,amount if direction=="credit" else 0,balance,cid])
   count=max(5,int(want_rate*35))
   for _ in range(count):
    day=int(rng.integers(2,28));amount=float(rng.integers(500,4200));desc=rng.choice(["UPI SWIGGY FOOD","AMAZON SHOPPING","PVR CINEMAS","ZOMATO CAFE","UBER TRAVEL"]);balance-=amount;rows.append([month+pd.Timedelta(days=day-1),desc,amount,0,balance,cid])
   if persona=="High-income risky spender":
    amount=float(rng.integers(10000,26000));balance-=amount;rows.append([month+pd.Timedelta(days=15),"ATM CASH WITHDRAWAL",amount,0,balance,cid])
  df=pd.DataFrame(rows,columns=["Transaction Date","Narration","Withdrawal","Deposit","Closing Balance","Customer ID"]).sort_values("Transaction Date");df[["Withdrawal","Deposit","Closing Balance"]]=df[["Withdrawal","Deposit","Closing Balance"]].round(2);df.to_csv(root/"personas"/f"{cid}.csv",index=False);all_rows.append(df)
 click=pd.DataFrame([[cid,*values] for cid,values in CLICKSTREAM.items()],columns=["customer_id","eligibility_checks","return_visits","loan_page_time","kyc_started","documents_uploaded","offer_views","application_completed","emi_calculator_used"]);click["dwell_minutes"]=click.loan_page_time;click.to_csv(root/"sample_clickstream.csv",index=False)
 profiles=pd.DataFrame([[cid,*v[:2]] for cid,v in PERSONAS.items()],columns=["customer_id","name","persona"]);profiles.to_csv(root/"customer_profiles.csv",index=False)
 pd.concat(all_rows).to_csv(root/"sample_statement.csv",index=False);return profiles,click

if __name__=="__main__":
 p,c=generate();print(f"Generated {len(p)} personas and {len(c)} clickstream profiles")
