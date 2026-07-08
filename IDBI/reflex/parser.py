"""CSV bank statement normalization and monthly summarization."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
from .classifier import NeedWantClassifier

ALIASES = {
 "date": ["date","transaction date","txn date","value date","posting date"],
 "description": ["description","narration","particulars","transaction details","remarks"],
 "amount": ["amount","transaction amount","txn amount"],
 "debit": ["debit","withdrawal","withdrawal amt","debit amount"],
 "credit": ["credit","deposit","deposit amt","credit amount"],
 "balance": ["balance","closing balance","available balance","running balance"],
 "customer_id": ["customer id","customer_id","account id","account_id"],
}

def _clean_amount(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True).replace("", np.nan), errors="coerce").fillna(0.)

class BankingTransactionParser:
    def __init__(self, classifier: NeedWantClassifier | None = None): self.classifier = classifier or NeedWantClassifier()

    @staticmethod
    def _column_map(columns) -> dict:
        lowered = {re.sub(r"\s+", " ", str(c).strip().lower()):c for c in columns}
        found = {}
        for target, names in ALIASES.items():
            for name in names:
                if name in lowered: found[target] = lowered[name]; break
        return found

    def read_csv(self, source: str | Path | object, customer_id: str = "CUST_UPLOAD") -> pd.DataFrame:
        raw = pd.read_csv(source)
        return self.normalize(raw, customer_id)

    def normalize(self, raw: pd.DataFrame, customer_id: str = "CUST_UPLOAD") -> pd.DataFrame:
        m = self._column_map(raw.columns)
        if "date" not in m or "description" not in m: raise ValueError("CSV needs a date and description/narration column.")
        dates = raw[m["date"]]
        # ISO dates are unambiguous; common Indian DD/MM/YYYY statements use day-first.
        iso_like = dates.astype(str).str.match(r"^\d{4}-\d{2}-\d{2}").mean() > .8
        parsed_dates = pd.to_datetime(dates, dayfirst=not iso_like, errors="coerce")
        out = pd.DataFrame({"date":parsed_dates,"description":raw[m["description"]].fillna("").astype(str)})
        if "debit" in m or "credit" in m:
            debit = _clean_amount(raw[m["debit"]]) if "debit" in m else pd.Series(0.,index=raw.index)
            credit = _clean_amount(raw[m["credit"]]) if "credit" in m else pd.Series(0.,index=raw.index)
            out["direction"] = np.where(credit > 0, "credit", "debit")
            out["amount"] = np.where(credit > 0, credit, debit)
        elif "amount" in m:
            signed = _clean_amount(raw[m["amount"]]); out["direction"] = np.where(signed >= 0,"credit","debit"); out["amount"] = signed.abs()
        else: raise ValueError("CSV needs amount, or separate debit/credit columns.")
        out["balance"] = _clean_amount(raw[m["balance"]]) if "balance" in m else np.nan
        out["customer_id"] = raw[m["customer_id"]].astype(str) if "customer_id" in m else customer_id
        out = out.dropna(subset=["date"]).sort_values(["customer_id","date"]).reset_index(drop=True)
        out["channel"] = np.select([out.description.str.contains("UPI",case=False),out.description.str.contains("ATM|CASH",case=False,regex=True),out.description.str.contains("NEFT|IMPS|RTGS",case=False,regex=True)],["UPI","Cash","Bank transfer"],default="Other")
        out = self.classifier.transform(out)
        out["month"] = out.date.dt.to_period("M").astype(str)
        out["txn_id"] = [f"TXN_{i+1:06d}" for i in range(len(out))]
        out["expense_class"] = out["purpose"].replace({"Income":"Income","EMI":"Need","Unknown":"Risk"})
        return out[["txn_id","customer_id","date","description","direction","amount","balance","channel","merchant_category","expense_class","purpose","category_confidence","category_reason","month"]]

    @staticmethod
    def monthly_summary(txns: pd.DataFrame) -> pd.DataFrame:
        x=txns.copy(); x["credit_amount"]=x.amount.where(x.direction.eq("credit"),0); x["debit_amount"]=x.amount.where(x.direction.eq("debit"),0)
        for label in ["Need","Want","Investment","EMI","Income","Unknown"]: x[label.lower()] = x.amount.where(x.purpose.eq(label),0)
        agg=x.groupby(["customer_id","month"],as_index=False).agg(income=("credit_amount","sum"),spend=("debit_amount","sum"),need=("need","sum"),want=("want","sum"),investment=("investment","sum"),emi=("emi","sum"),unknown=("unknown","sum"),closing_balance=("balance","last"),min_balance=("balance","min"),transaction_count=("txn_id","count"))
        agg["net_cashflow"]=agg.income-agg.spend
        return agg
