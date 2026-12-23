
# FinTrust
## A Context-Driven Adaptive Reliability Verification Framework for Financial AI Predictions

FinTrust investigates whether financial AI predictions can be assessed for reliability through context-aware, adaptive verification.

Rather than focusing on predicting stock prices, the project studies how a system can identify potentially unreliable predictions, allocate verification resources, and decide when further verification or abstention is appropriate.

## Research Objective

To evaluate whether context-driven adaptive verification can improve financial prediction failure detection while controlling verification costs.

## Research Pipeline

1. Financial market data acquisition and validation.
2. Point-in-time universe construction and security identity checks.
3. Feature engineering and baseline prediction modelling.
4. Material prediction-error labelling using realized outcomes.
5. Verification probe construction.
6. Context-driven risk assessment and adaptive verification.
7. Comparison against fixed and random verification policies.
8. Robustness analysis and failure decomposition.

## Dataset

The project uses the TejHQ Indian Markets dataset:

- Repository: https://huggingface.co/datasets/tejhq/indian-markets
- Pinned dataset revision: `617e4db6b2cb7a24c2efba53f8b4c043b7eaf849`
- Market: National Stock Exchange of India (NSE)
- Historical coverage: 2010–2025
- Main modelling period: 2012–2025

Raw market data and generated datasets are not included in this repository.

## Verification Framework

The current experimental framework investigates three verification signals:

- Volatility-based risk assessment.
- Prediction-magnitude-based risk assessment.
- Prediction-stability assessment.

The controller combines contextual risk information to allocate verification resources.

## Evaluation

The research compares verification strategies using:

- Failure detection recall.
- Precision and false-positive rate.
- Missed failure rate.
- Verification coverage.
- Verification resource cost.
- Detection performance under temporal and volatility regimes.

The experimental design includes temporal holdouts and random matched-budget comparisons.

## Preliminary Research Status

The current temporal holdout experiments show that the context-based controller detects more labelled failures than a random matched-budget policy at the evaluated budget levels.

However, the controller has substantial false positives and missed failures. Failure decomposition indicates that both verification allocation and probe sensitivity contribute to missed failures.

These results are preliminary internal validation findings, not independent final-test results or evidence of deployment readiness.

## Reproducibility

### Requirements

Python 3.14.7 was used in the current development environment. Dependencies are listed in `requirements.txt`.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run individual research scripts from the project root as required by their configuration and dependencies.

## Repository Structure

```text
FinTrust/
├── configs/
├── fintrust_data/
├── reports/
├── tests/
├── data/                 # Local datasets; not committed
├── requirements.txt
└── README.md
```

## Research Integrity

- Failure labels are based on realized prediction errors, not verification-probe alarms.
- Temporal separation is used to reduce information leakage.
- The final test dataset is kept separate from controller development.
- Exploratory validation results must not be presented as independent test results.
- Verification costs in simulations should not be interpreted as measured production costs.
- Results, including negative findings and limitations, should be reported transparently.

## Current Status

Research prototype under development. The verification controller, probe design, cost model, and independent evaluation require further validation.
