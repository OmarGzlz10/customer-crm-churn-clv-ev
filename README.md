# Customer/CRM Churn and CLV/EV Targeting Project

This repository contains a complete, self‑contained project that demonstrates how to build a practical **Customer/CRM analytics** pipeline for a subscription‑style business (e.g. e‑commerce membership or loyalty program).  The goal is to predict churn, estimate customer lifetime value (CLV) using simple survival assumptions, and derive an optimal targeting policy based on **expected value (EV)**.

## Project Structure

```text
customer_crm_churn_clv_ev_v2/
├── data/                    # Raw input data (Telco churn data replicated locally)
├── src/                     # Python scripts for data preparation, modelling and reporting
├── notebooks/               # Jupyter notebook for exploration (generated automatically)
├── outputs/                 # Machine‑readable outputs (scored data, decile summaries, etc.)
├── reports/                 # Human‑readable reports (PDFs)
└── README.md                # This file
```

The core workflow is implemented in `src/train.py` which can be executed end‑to‑end to produce all outputs and a multipage report.  A quick one‑pager summary is also generated for inclusion in a LinkedIn profile or CV.

## How It Works

1. **Data loading and cleaning** – The script reads the Telco customer churn dataset (`data/telco_churn.csv`), converts numeric columns, and encodes the target (`ChurnFlag`).
2. **Feature engineering** – Numerical features are scaled and categorical features are one‑hot encoded via a scikit‑learn `ColumnTransformer`.
3. **Model training** – A logistic regression classifier is trained on 80 % of the data to predict churn probabilities.  Key evaluation metrics (ROC AUC, PR AUC, Brier score) are computed on the hold‑out set.
4. **Churn scoring** – The fitted model generates churn probabilities (`p_churn`) for every customer in the full dataset.
5. **Survival approximation** – For each segment defined by **contract type** and **auto‑pay status**, we approximate the expected lifetime using a constant hazard assumption:  
   $$\text{hazard}_{\text{segment}} = \frac{\sum_{i \in \text{segment}} \text{events}_i}{\sum_{i \in \text{segment}} \text{person‑months}_i}$$  
   The expected lifetime is then $1 / \text{hazard}_{\text{segment}}$.  This produces a simple proxy for the number of months a new customer from that segment is expected to remain active.
6. **Customer lifetime value (CLV)** – Using the expected lifetime, we compute a proxy CLV for each customer as:
   $$\text{CLV}_i = \text{MonthlyCharges}_i \times \text{margin rate} \times \frac{1 - (1 + r)^{-T_{\text{segment}}}}{r}$$
   where *margin rate* and *discount rate* $r$ can be adjusted via command‑line options.  By default the margin is 30 % and the monthly discount rate is 1 %.
7. **Expected value (EV) policy** – The expected profit of contacting each customer is computed as:
   $$\text{EV}_i = p_i(\text{churn}) \times \text{CLV}_i \times \Delta - C$$
   where $\Delta$ is the effectiveness of the retention offer (default 10 %) and $C$ is the cost of contacting (default $12).  Only customers with positive EV should be targeted.
8. **Outputs** – The script writes several artefacts into the `outputs/` folder:
   - `scored_customers_with_ev.csv` – Full dataset with predicted churn probabilities, CLV and EV values and a flag indicating which customers should be contacted.
   - `ev_decile_summary.csv` – Summary by decile of predicted churn probability (size, churn rate, average EV, etc.).
   - `segment_summary.csv` – Per‑segment averages of CLV, churn rate, predicted churn, average EV and contact rate.
   - `metrics_and_ev_summary.json` – JSON with overall metrics and hyperparameter settings.
9. **Reports** – A multi‑page PDF report (`reports/Customer_CRM_Churn_CLV_EV_Playbook.pdf`) is generated showing the model performance, charts (ROC, PR, decile EV), key tables and recommendations.  A concise one‑page summary (`reports/OnePager_CRM_Churn_CLV_EV.pdf`) is also produced.

## Usage

```bash
pip install -r requirements.txt  # optional – see notes below
python -m src.train --data data/telco_churn.csv --out . \
       --monthly_margin_rate 0.30 --monthly_discount_rate 0.01 \
       --delta 0.10 --cost 12 --capacity 0
```

If the environment already has `pandas`, `numpy`, `scikit‑learn` and `matplotlib` installed (as is the case in most Jupyter runtimes), running the script will succeed without installing anything.  The `requirements.txt` file lists the minimal dependencies.

## Notes

* The project is designed to run offline and does not require internet access.  All external data (Telco churn dataset) is included in the `data/` directory.
* The hazard‑based CLV approximation is simple but sufficient for demonstration.  In a production setting you could replace it with a more sophisticated survival analysis (e.g. Kaplan–Meier or parametric models) if additional longitudinal data were available.
