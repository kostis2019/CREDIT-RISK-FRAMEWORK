# Credit Risk Modelling Framework

A modular Python framework for developing, validating, and applying credit-risk models from Probability of Default (PD) through portfolio risk and credit decisioning. It started from a concrete application-time credit-risk modelling problem and evolved into a reusable framework for the broader credit-risk lifecycle. The framework includes automated unit testing, regression validation and continuous integration to help ensure reproducible and reliable model workflows.

## Overview

The framework covers:

⚫ PD model development and temporal validation<br>
⚫ PD calibration and recalibration<br>
⚫ Stochastic LGD modelling<br>
⚫ Expected Loss (EL) analysis<br>
⚫ Monte Carlo portfolio loss simulation<br>
⚫ Stochastic LGD integration into capital calculations <br>
⚫ Inverse portfolio-risk analysis<br>
⚫ Credit-policy and PD-threshold analysis<br>
⚫ Model diagnostics, explainability and fairness<br>
⚫ Input drift monitoring<br>
⚫ Automated pdf report creation<br>
⚫ Automated testing, regression validation, and CI<br>
⚫ Configuration driven decisioning<br>

<p align="center">
  <strong>Framework overview</strong>
</p>
<p align="center">
  <img src="figures/framework_summary.png" width="500">
</p>

<p align="center">
  <strong>Stress testing</strong>
</p>
<p align="center">
  <img src="figures/stress_testing.png" width="500">
</p>

<p align="center">
  <strong>Configurable decisioning</strong>
</p>
<p align="center">
  <img src="figures/credit_decisioning.png" width="300">
</p>

## Recommended Walkthrough

For a first look at the framework:

1. **[The First Case-Study](notebooks/00_first_case_study.ipynb)** — the initial business problem and the first modelling approach.
2. **[The PD Pipeline](notebooks/02_PD_pipeline.ipynb)** — the generalized PD modelling workflow.
3. **[The Role of the Calibration Window](https://forge.coreweave.com/wandb/kostiskaz-/my-credit-risk-model/reports/The-role-of-the-calibration-window--VmlldzoxNzI5ODQ1Nw?accessToken=toj1husani2utucu0hqjblde02ifflobt3upfar2rlx3s5slz7givai49bxs8ytu)** — W&B Report. 
4. **[Portfolio Risk Report](slides/reports/Test_Report.pdf)** — portfolio overview, risk, and capital analysis.

## Future Extensions

Planned extensions include:

⚪ Dedicated EAD modelling<br>
⚪ Configuration driven execution-retraining<br>
⚪ Model health dashboard<br>