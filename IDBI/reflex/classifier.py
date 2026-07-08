"""Auditable transaction purpose classification with ML-ready outputs."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Mapping
import pandas as pd

@dataclass(frozen=True)
class Rule:
    label: str
    pattern: str
    confidence: float
    merchant_category: str

RULES = [
    Rule("Income", r"SALARY|PAYROLL|SAL CR|EMPLOYER|DIVIDEND|INTEREST CREDIT", .98, "income"),
    Rule("EMI", r"\bEMI\b|LOAN REPAY|NACH.*LOAN|ECS.*LOAN|HOME LOAN|CAR LOAN", .97, "emi"),
    Rule("Investment", r"SIP|MUTUAL FUND|ZERODHA|GROWW|UPSTOX|NPS|PPF|FIXED DEPOSIT|RD INSTALL", .96, "investment"),
    Rule("Need", r"\bRENT\b|HOUSE RENT|LANDLORD", .97, "rent"),
    Rule("Need", r"ELECTRIC|WATER BILL|GAS BILL|BROADBAND|AIRTEL|JIO|VI POSTPAID|INSURANCE|LIC", .93, "utilities"),
    Rule("Need", r"MEDICAL|HOSPITAL|PHARMACY|SCHOOL|COLLEGE|GROCERY|DMART|BIGBASKET|MILK", .92, "utilities"),
    Rule("Want", r"SWIGGY|ZOMATO|RESTAURANT|CAFE", .94, "food"),
    Rule("Want", r"AMAZON|FLIPKART|MYNTRA|AJIO|NYKAA|SHOPPING", .93, "shopping"),
    Rule("Want", r"NETFLIX|SPOTIFY|PVR|INOX|BOOKMYSHOW", .92, "shopping"),
    Rule("Want", r"HOTEL|MAKEMYTRIP|CLEARTRIP|AIR INDIA|INDIGO|IRCTC|UBER|OLA|METRO|PETROL|FUEL", .88, "travel"),
    Rule("Risk", r"ATM|CASH WDL|CASH WITHDRAW", .90, "cash_withdrawal"),
    Rule("Risk", r"BET|GAMBL|CASINO|POKER|PAYDAY|LATE FEE|BOUNCE CHARGE", .97, "risk"),
    Rule("Need", r"\bUPI\b", .65, "upi"),
]

class NeedWantClassifier:
    """Rules first; exposes text and engineered columns for later ML replacement."""
    def __init__(self, overrides: Mapping[str, str] | None = None): self.overrides = {k.upper():v for k,v in (overrides or {}).items()}

    def classify(self, description: str, direction: str = "debit") -> dict:
        text = re.sub(r"[^A-Z0-9 ]+", " ", str(description).upper())
        text = re.sub(r"\s+", " ", text).strip()
        if direction.lower() == "credit":
            if re.search(RULES[0].pattern, text): return self._result(text, RULES[0], "salary credit")
            return {"purpose":"Income","merchant_category":"income","category_confidence":.72,"category_reason":"credit transaction"}
        for merchant, label in self.overrides.items():
            if merchant in text: return {"purpose":label,"merchant_category":"manual_override","category_confidence":1.,"category_reason":f"override: {merchant}"}
        for rule in RULES[1:]:
            if re.search(rule.pattern, text): return self._result(text, rule, f"matched {rule.merchant_category} pattern")
        return {"purpose":"Unknown","merchant_category":"others","category_confidence":.25,"category_reason":"no rule matched"}

    @staticmethod
    def _result(text: str, rule: Rule, reason: str) -> dict:
        return {"purpose":rule.label,"merchant_category":rule.merchant_category,"category_confidence":rule.confidence,"category_reason":reason}

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        rows = [self.classify(d, t) for d,t in zip(out["description"], out["direction"])]
        return pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    @staticmethod
    def ml_ready(frame: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
        """Return text and weak labels suitable for TF-IDF or embedding training."""
        return frame["description"].fillna(""), frame[["purpose","category_confidence"]].copy()
