# LoanLens AI

A reproducible banking-intelligence portfolio prototype using **synthetic data**. It separates repayment capacity, behavioural proxy signals, and lead engagement, and records the evidence behind an assessment.

![CI](https://github.com/Nithish810000/loanlens-ai/actions/workflows/ci.yml/badge.svg)

## Run the demo

Python 3.12 or later:

```bash
git clone https://github.com/Nithish810000/loanlens-ai.git
cd loanlens-ai/IDBI
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-python.txt
python -m scripts.generate_demo_data
python -m scripts.train_model
python -m streamlit run app.py
```

Open http://localhost:8501. Try the fictional customers, compare the four separate scores, and save an assessment to inspect the audit trail. [Detailed demo and architecture](IDBI/README.md).

## Validate changes

```bash
cd IDBI
python -m pip install pytest
python -m pytest -q
```

The workflow runs the committed tests on each push and pull request. Training results are measured on synthetic proxy labels: they are not evidence of real repayment prediction or lending suitability. Production adoption would require independent validation on consented outcomes and a separate fairness assessment.

## Portfolio evidence

- Python/Streamlit UI, scikit-learn pipeline, transaction normalization and SQLite persistence.
- Explicit synthetic-data and proxy-label limitations.
- [Source tests](IDBI/tests/test_pipeline.py) and automated CI.
- [Demo generation](IDBI/scripts/generate_demo_data.py) and [training entry point](IDBI/scripts/train_model.py).

Contributor: Nithish K. See git history for the implementation record. AI tools assisted development; all results should be reproduced with the commands above.
