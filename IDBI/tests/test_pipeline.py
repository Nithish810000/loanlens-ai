import pandas as pd
from reflex import BankingTransactionParser, BehaviourFeatureEngineer, NeedWantClassifier, calculate_scores, LoanLensDB
from reflex.model import synthetic_customers

def sample():
 return pd.DataFrame({"Transaction Date":["01/01/2026","03/01/2026","05/01/2026","07/01/2026"],"Narration":["SALARY ACME","HOUSE RENT","NACH LOAN EMI","SWIGGY ORDER"],"Withdrawal":[0,20000,8000,500],"Deposit":[60000,0,0,0],"Closing Balance":[60000,40000,32000,31500]})

def test_parser_and_classifier():
 x=BankingTransactionParser().normalize(sample());assert list(x.purpose)==["Income","Need","EMI","Want"];assert x.channel.iloc[0]=="Other"

def test_monthly_summary_and_features():
 x=BankingTransactionParser().normalize(sample());m=BankingTransactionParser.monthly_summary(x);assert m.income.iloc[0]==60000;f=BehaviourFeatureEngineer().transform(x);assert 0<=f.salary_stability.iloc[0]<=1;assert f.monthly_income.iloc[0]==60000

def test_classifier_unknown_and_ml_data():
 c=NeedWantClassifier(); assert c.classify("random transfer","debit")["purpose"]=="Unknown"

def test_synthetic_labels():
 d=synthetic_customers(500);assert set(d.lead_tier)=={"Hot Lead","Warm Lead","Cold Lead","Window Shopper"}

def test_loanlens_scores():
 f={"monthly_income":100000,"disposable_income":40000,"avg_balance":60000,"salary_stability":.9,"savings_ratio":.3,"emi_burden":.1,"low_balance_days":1,"balance_volatility":.1,"income_regularity":.9,"spending_discipline":.8,"want_spend_ratio":.2,"risk_spend_ratio":0,"emi_payment_discipline":1,"low_balance_recovery":.8,"return_visits":5,"dwell_minutes":25,"loan_page_time":25,"emi_calculator_used":1,"offer_views":5,"kyc_started":1,"documents_uploaded":1,"application_completed":1}
 s=calculate_scores(f);assert s["lead_tier"]=="Hot Lead";assert s["priority_score"]>75
