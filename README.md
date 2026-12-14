# Kenyan financial personas

Five customer personas for Kenyan financial services, built from what **19,750 adults in the FinAccess 2024 household survey** do with money (representing 28.1 million). The personas are based on behaviour: products used, money habits, saving goals and digital skills. A **five-question quiz** places any new customer in a persona, and agrees with the full model 91% of the time.

![Persona profiles](reports/figures/02_persona_profiles.png)

---

## The five personas

| Persona | Adults | Who they are | What to offer | How to reach them |
|---|---|---|---|---|
| **Salaried planner** | 3.7M (13%) | Formal workers (58% employed), urban, educated. 82% banked, 86% NSSF and NHIF/SHA, all saving for old age. | Voluntary pension, money market funds, bundled cover, salary-linked credit. | Banking app, payroll partners, relationship managers. |
| **Debt-free digital saver** | 5.3M (19%) | Young (median 30), urban, 92% on smartphones. Almost no loans, no defaults, 79% free of debt stress. | Goal-based savings with interest, a first money market fund, micro-insurance. | In-app journeys and nudges. |
| **Stretched digital borrower** | 5.5M (20%) | Young (median 30), urban, digital. 71% use the Hustler Fund and 39% Fuliza; 77% have defaulted on a loan. | Debt consolidation, credit tied to a savings habit, repayment reminders, coaching. | App and USSD, with plain repayment plans. |
| **Community borrower** | 6.9M (24%) | Older (median 41), rural, 59% in the poorest 40%. Few smartphones (10%); chama savings (43%) and shop or moneylender credit (69%). Most worried about daily needs (57%). | Digital chama wallets, group loans, agent banking, affordable credit. | Agents, USSD, chama meetings, local languages. |
| **Offline and left out** | 6.7M (24%) | Older (median 42), most rural, poorest (66% in the bottom 40%), mostly women. A third don't use mobile money; almost nothing else. | Free basic wallet, micro-savings, social protection payments. | Agents, community groups, feature-phone USSD. |

Financial health scores range from 0.63 for salaried planners to 0.36 for the offline and left out.

![Persona sizes](reports/figures/03_persona_sizes.png)

---

## The end-to-end process

| Step | What was done | Where |
|---|---|---|
| 1. Business understanding | A shared set of behaviour-based personas that marketing, product and risk teams can design for, plus a fast way to assign one. | this README |
| 2. Data acquisition | Official FinAccess 2024 public file, verified by SHA-256. | `src/data.py` |
| 3. Feature engineering | 28 yes/no behaviours: 14 products (including informal credit), 6 money-management and financial-health habits, 5 saving goals, 3 digital habits. Demographics are kept out and used only to describe the personas. | `src/config.py` |
| 4. Choosing k | k-means vs a latent class (Bernoulli mixture) model for k = 3–10: silhouette, BIC, bootstrap stability (ARI), smallest segment, assignment confidence. | `src/segment.py`, figure 01 |
| 5. Modelling | Latent class model fitted by EM with survey weights (k = 5, 8 starts). Segments are named by rules on their behaviour, not by position. | `src/segment.py`, `src/personas.py` |
| 6. Profiling | Behaviour heatmap against the national average; sizes; who they are; top counties; playbook per persona. | figures 02–04 |
| 7. Persona quiz | Decision tree, at most 5 questions per customer, trained on 75% of survey clusters and checked on the rest. | figure 05 |
| 8. Deployment | Streamlit app: quiz one question at a time, persona explorer, full 28-question check. | `app/` |

Full walkthrough with outputs: **[notebooks/kenya_financial_personas.ipynb](notebooks/kenya_financial_personas.ipynb)**

## Why five

| k | Stability (latent class / k-means ARI) | Smallest segment | Assignment confidence |
|---|---|---|---|
| 3 | 0.96 / 0.99 | 13% | 96% |
| 4 | 0.96 / 0.96 | 13% | 93% |
| **5** | **0.95 / 0.96** | **13%** | **91%** |
| 6 | 0.79 / 0.77 | 9% | 90% |
| 8 | 0.84 / 0.86 | 9% | 85% |

Stability collapses after five segments, and larger k makes small, fuzzy segments. BIC keeps falling as k grows, as it usually does with 20,000 respondents, so it cannot choose k on its own. At k = 5, k-means finds broadly the same structure (ARI 0.75 with the latent class model).

![Choosing k](reports/figures/01_choosing_k.png)

## The quiz

At most five yes/no questions per customer, drawn from 12 in total. The first is "Do you use the internet at least once a week?" On survey clusters it never saw, it matches the full model for **91%** of adults, and for 89–95% within each persona.

![Quiz accuracy](reports/figures/05_quiz_confusion.png)

## Limits

- FinAccess is one cross-section. The personas describe 2024, and people move between them.
- Behaviour flags record whether someone uses a product, not how much.
- The playbooks are proposals to test with campaigns, not measured results.

## Run it

```bash
pip install -r requirements.txt
# put 2024_Finaccess_Publicdata.dta in data/raw/ (see below)
python -m src.pipeline        # about 4 minutes the first time (choosing k), then seconds
pytest -q
streamlit run app/streamlit_app.py
```

The app uses only `models/personas.joblib`, so it deploys on Streamlit Community Cloud without the survey file: set the main file to `app/streamlit_app.py` and Python to 3.12.

## Getting the data

Download the **FinAccess 2024 household survey public dataset (Stata)** from the KNBS FinAccess portal: finaccess.knbs.or.ke → Reports and datasets. Save it as `data/raw/2024_Finaccess_Publicdata.dta`. The pipeline checks its SHA-256 against the official file.

## Project layout

```
src/        config, data, segmentation models, persona naming and playbooks, plots, pipeline
app/        Streamlit app
notebooks/  executed 8-step notebook
models/     saved latent class model and quiz
reports/    metrics.json and figures
tests/      pytest
```
