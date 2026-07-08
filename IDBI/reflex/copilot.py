"""Deterministic, compliant relationship-manager narrative generation."""
from __future__ import annotations

def generate_rm_summary(name, tier, capacity, features, prediction):
 positives=[]; risks=[]
 if features.get("salary_stability",0)>.75: positives.append("income credits are stable")
 if features.get("savings_ratio",0)>.18: positives.append("the customer consistently retains savings")
 if features.get("spending_discipline",0)>.65: positives.append("discretionary spending adapts well under pressure")
 if features.get("documents_uploaded",0): positives.append("documents have already been uploaded")
 if features.get("emi_burden",0)>.35: risks.append("existing EMI burden is elevated")
 if features.get("low_balance_days",0)>4: risks.append("low-balance frequency needs validation")
 if features.get("want_spend_ratio",0)>.45: risks.append("discretionary spending is high")
 if not risks: risks.append("no critical behavioral risk; confirm liabilities before sanction")
 opener="Lead with the pre-qualified offer" if tier in {"Hot Lead","Warm Lead"} else "Start with a needs-discovery call, not a hard offer"
 return {"why_contact":f"{name} is a {tier.lower()} because "+(", ".join(positives) if positives else "the combined financial and intent evidence merits review")+".","safe_offer":f"A monthly EMI up to ₹{capacity['recommended_emi']:,.0f} and an indicative loan near ₹{capacity['safe_loan_amount']:,.0f} preserve the modeled buffer.","risks":"; ".join(risks).capitalize()+".","conversation":f"{opener}. Ask about loan purpose, confirm existing obligations, and validate the preferred repayment date against the observed income cycle."}

