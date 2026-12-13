# Telco churn: survival analysis and customer lifetime value

Homework 3 (Survival Analysis). Parametric accelerated failure time (AFT) models are fitted to 1,000 telecom subscribers to find what drives churn. The best model is then used to compute customer lifetime value (CLV), find the most valuable segments and size an annual retention budget.

## Contents

| Path | What it is |
|---|---|
| `survival_analysis.ipynb` | Main notebook: code, results and the written report (section 6) |
| `src/survival_clv.py` | Helpers: data prep, the five AFT models, model comparison and the CLV formula |
| `data/telco.csv` | Input data (1,000 subscribers) |
| `models/final_lognormal_aft.pkl` | The final fitted model (Log-Normal AFT, significant features only) |
| `outputs/customer_clv.csv` | CLV per customer, plus 12-month churn risk and remaining CLV for active subscribers |
| `outputs/clv_by_segment.csv` | CLV and churn rate by segment |
| `figures/` | Charts produced by the notebook |

## Method in brief

1. **Models.** Exponential, Weibull, Log-Normal, Log-Logistic and Generalized Gamma AFT models with every feature, compared on AIC, BIC, C-index and fit against Kaplan–Meier.
2. **Final model.** Log-Normal AFT has the best AIC/BIC and the closest fit. Only significant features are kept: customer category, internet, voice, marital status, age and years at address.
3. **CLV.** `CLV = Σ_{t=1..36} MM · S(t) / (1 + r/12)^(t-1)` with MM = $30/month and r = 10%/year (stated assumptions; the data has no revenue).
4. **Budget.** The 12-month churn probability for active subscribers is conditional on their current tenure. At-risk means a probability of at least 20%, and the budget is the CLV expected to be lost from that group.

## Key findings

- Bundled plans (E-service, Plus, Total) keep customers about 2.3–2.8× longer than Basic. Internet cuts expected lifetime to 0.43×, and voice and being unmarried to about 0.63×. Each year of age or of living at the same address adds about 4%.
- The most valuable segment is married customers aged 40+ on non-Basic plans: 21% of customers hold 24% of total CLV.
- 77 of 726 active subscribers are at risk this year. The recommended retention budget is about $5.2K per 1,000 subscribers (ceiling $13.1K).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace survival_analysis.ipynb   # or open it in Jupyter
```
