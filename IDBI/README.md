# LoanLens AI

LoanLens AI is a behavioral loan prospect intelligence MVP for banks. It combines bank-statement behavior with loan-journey clickstream signals to answer four different questions:

1. **Repayment Capacity** — can the customer afford the obligation?
2. **Repayment Intention** — do their financial reflexes suggest disciplined repayment?
3. **Lead Seriousness** — are they progressing through the loan journey or merely browsing?
4. **Final Priority** — should an RM contact this applicant now?

The final output is a Hot Lead, Warm Lead, Cold Lead, or Window Shopper tier, with safe EMI, approximate loan amount, risks, evidence, and an RM conversation opener.

## Stack

- Python, Streamlit, Pandas and NumPy
- Scikit-learn Random Forest with local feature-contribution explanations
- Plotly charts
- SQLite assessment and transaction audit trail
- Synthetic CSV and clickstream data

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-python.txt
python -m scripts.generate_demo_data
python -m scripts.train_model
python -m streamlit run app.py
```

Open `http://localhost:8501`.

## Demo flow

1. Begin with **Aarav Mehta**, the disciplined salaried Hot Lead.
2. Show the four separate scores and safe-offer recommendation.
3. Open **Financial behavior** to explain the transaction-derived evidence.
4. Open **Digital intent** to show how clickstream activity distinguishes genuine prospects.
5. Compare **Rohan Shah** (high income, impulsive behavior) with **Dev Patel** (window shopper).
6. Open **Explainability** for model feature impacts.
7. Save an assessment and show the SQLite record in **Audit trail**.
8. Upload a custom CSV to demonstrate parser flexibility.

## Accepted CSV columns

LoanLens tolerates common aliases for:

- Date: `date`, `transaction date`, `txn date`, `value date`
- Description: `description`, `narration`, `particulars`, `remarks`
- Money: signed `amount`, or separate `debit`/`credit`, `withdrawal`/`deposit`
- Optional: `balance`, `closing balance`, `customer_id`

Every transaction receives a bank category (`income`, `emi`, `rent`, `utilities`, `food`, `shopping`, `investment`, `travel`, `cash_withdrawal`, `risk`, or `others`) and an expense class (`Need`, `Want`, `Investment`, or `Risk`).

## Important limitation

This is a hackathon decision-support prototype trained on synthetic proxy labels. It must be calibrated and validated against consented, historical bank outcomes before production use. Final credit approval remains with a human underwriter.
