"""Customer behavior features derived from normalized transactions."""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURE_COLUMNS=["monthly_income","monthly_expense","savings_ratio","emi_burden","want_spend_ratio","need_spend_ratio","investment_ratio","min_balance","avg_balance","balance_volatility","salary_regularity","low_balance_days","spending_discipline","risk_spend_ratio","disposable_income","emi_payment_discipline","low_balance_recovery"]

class BehaviourFeatureEngineer:
    def transform(self, txns: pd.DataFrame) -> pd.DataFrame:
        rows=[]
        for cid,g in txns.groupby("customer_id"):
            g=g.sort_values("date").copy(); months=sorted(g.month.unique()); income=[]; spend=[]; emi=[]; want=[]; need=[]; invest=[]; risk=[]; ends=[]; low=0; paydays=[]; emi_months=0
            for m in months:
                z=g[g.month.eq(m)]; inc=z.loc[z.purpose.eq("Income"),"amount"].sum(); deb=z.loc[z.direction.eq("debit"),"amount"].sum()
                month_emi=z.loc[z.merchant_category.eq("emi"),"amount"].sum();income.append(inc);spend.append(deb);emi.append(month_emi);want.append(z.loc[z.expense_class.eq("Want"),"amount"].sum());need.append(z.loc[z.expense_class.eq("Need"),"amount"].sum());invest.append(z.loc[z.expense_class.eq("Investment"),"amount"].sum());risk.append(z.loc[z.expense_class.eq("Risk"),"amount"].sum());ends.append(z.balance.dropna().iloc[-1] if z.balance.notna().any() else max(inc-deb,0));emi_months+=int(month_emi>0)
                sal=z[z.purpose.eq("Income")]; paydays.extend(sal.date.dt.day.tolist()); threshold=max(inc*.1,5000); low+=int((z.balance<threshold).sum()) if z.balance.notna().any() else int((inc-deb)<threshold)
            ai=np.mean(income) if income else 0; total_sp=max(sum(spend),1); income_cv=np.std(income)/(ai+1); want_ratio=sum(want)/total_sp; emi_burden=np.mean(emi)/(ai+1); savings=(sum(invest)+sum(max(i-s,0) for i,s in zip(income,spend)))/(sum(income)+1)
            avg_exp=float(np.mean(spend));salary_reg=float(np.clip(1-(np.std(paydays)/10 if paydays else 1),0,1));recovery=float(np.clip((np.mean(ends)-min(ends))/(ai*.5+1),0,1))
            rows.append({"customer_id":cid,"monthly_income":ai,"monthly_expense":avg_exp,"monthly_expenses":avg_exp,"salary_stability":float(np.clip(1-income_cv,0,1)),"savings_ratio":float(np.clip(savings,0,1)),"emi_burden":float(np.clip(emi_burden,0,1)),"want_spend_ratio":float(np.clip(want_ratio,0,1)),"need_spend_ratio":float(np.clip(sum(need)/total_sp,0,1)),"investment_ratio":float(np.clip(sum(invest)/max(sum(income),1),0,1)),"balance_volatility":float(np.nanstd(g.balance)/(ai+1)) if g.balance.notna().any() else float(income_cv),"min_balance":float(g.balance.min()) if g.balance.notna().any() else min(ends),"minimum_balance":float(g.balance.min()) if g.balance.notna().any() else min(ends),"avg_balance":float(g.balance.mean()) if g.balance.notna().any() else np.mean(ends),"average_balance":float(g.balance.mean()) if g.balance.notna().any() else np.mean(ends),"month_end_balance":float(np.mean(ends)),"low_balance_days":low/max(len(months),1),"salary_regularity":salary_reg,"income_regularity":salary_reg,"spending_discipline":float(np.clip(1-want_ratio-.5*income_cv-.4*emi_burden-.3*sum(risk)/total_sp,0,1)),"risk_spend_ratio":float(np.clip(sum(risk)/total_sp,0,1)),"disposable_income":ai-avg_exp,"emi_payment_discipline":emi_months/max(len(months),1) if sum(emi)>0 else 1.,"low_balance_recovery":recovery,"months_observed":len(months)})
        return pd.DataFrame(rows)

    @staticmethod
    def repayment_capacity(row: pd.Series) -> dict:
        surplus=max(row.monthly_income*(1-row.want_spend_ratio-row.emi_burden)*.32,0); safe=max(round(surplus/1000)*1000,0); score=100*np.clip(.25*row.salary_stability+.2*row.savings_ratio+.2*(1-row.emi_burden)+.2*row.spending_discipline+.15*row.income_regularity,0,1)
        return {"reflex_score":round(score),"recommended_emi":safe,"safe_loan_amount":round(safe*36*.72/1000)*1000}
