"""Transparent LoanLens scorecard and tiering logic."""
from __future__ import annotations
import numpy as np

def clamp(x): return round(float(np.clip(x,0,100)),1)

def calculate_scores(f: dict) -> dict:
    capacity=clamp(100*(.22*f.get("salary_stability",0)+.18*f.get("savings_ratio",0)+.22*(1-f.get("emi_burden",1))+.14*(1-min(f.get("low_balance_days",10)/8,1))+.12*(1-min(f.get("balance_volatility",1),1))+.12*f.get("income_regularity",0)))
    disposable=max(f.get("disposable_income",0),0)/(f.get("monthly_income",0)+1)
    capacity=clamp(100*(.25*f.get("salary_stability",0)+.25*min(disposable/.4,1)+.2*(1-f.get("emi_burden",1))+.2*min(max(f.get("avg_balance",0),0)/(f.get("monthly_income",1)*.5+1),1)+.1*(1-min(f.get("low_balance_days",10)/8,1))))
    intention=clamp(100*(.25*f.get("emi_payment_discipline",0)+.2*f.get("savings_ratio",0)+.2*f.get("spending_discipline",0)+.15*(1-f.get("want_spend_ratio",1))+.1*(1-f.get("risk_spend_ratio",1))+.1*f.get("low_balance_recovery",0)))
    seriousness=clamp(100*(.12*min(f.get("return_visits",0)/5,1)+.13*min(f.get("loan_page_time",f.get("dwell_minutes",0))/25,1)+.12*f.get("emi_calculator_used",0)+.18*f.get("kyc_started",0)+.25*f.get("documents_uploaded",0)+.2*f.get("application_completed",0)))
    risk_penalty=100*(.55*f.get("risk_spend_ratio",0)+.25*max(f.get("emi_burden",0)-.4,0)+.2*min(f.get("low_balance_days",0)/10,1))
    final=clamp(.42*capacity+.28*intention+.30*seriousness-.18*risk_penalty)
    if final>=72 and seriousness>=55 and capacity>=55: tier="Hot Lead"
    elif final>=57 and seriousness>=38 and capacity>=45: tier="Warm Lead"
    elif seriousness<25: tier="Window Shopper"
    elif final>=38: tier="Cold Lead"
    else: tier="Window Shopper"
    return {"capacity_score":capacity,"intention_score":intention,"seriousness_score":seriousness,"priority_score":final,"risk_penalty":round(risk_penalty,1),"lead_tier":tier}

def explain_scores(f,s):
    positive=[]; caution=[]
    if f.get("salary_stability",0)>.75: positive.append("Income is stable across observed months")
    if f.get("savings_ratio",0)>.18: positive.append("Healthy savings behavior supports repayment resilience")
    if f.get("spending_discipline",0)>.65: positive.append("Discretionary spending remains controlled")
    if s["seriousness_score"]>65: positive.append("Repeated visits and document activity indicate genuine intent")
    if f.get("emi_burden",0)>.35: caution.append("Existing EMI burden is above the preferred range")
    if f.get("low_balance_days",0)>4: caution.append("Frequent low-balance days weaken the liquidity buffer")
    if f.get("risk_spend_ratio",0)>.08: caution.append("Risk-classified transactions need manual review")
    if s["seriousness_score"]<40: caution.append("Digital journey depth resembles eligibility browsing")
    return positive or ["No dominant positive signal"], caution or ["No critical behavioral caution detected"]
