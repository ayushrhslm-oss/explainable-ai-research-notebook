# Explainable AI research notebook

Independent Aiu Lab experiment exploring how predictor dependence and model selection can affect feature explanation agreement. All data are fictional energy demand observations generated in code. This is a teaching and reproducibility demonstration, not a result from Ayu's ongoing PhD or a production model.

[Explore the interactive research lab](https://aiu-lab-engineering-demos.ayu-aiulab.chatgpt.site/research-lab) to compare the results and explanation curves across conditions.

## Reproduce

```sh
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

The notebook `explanation_agreement.ipynb` runs the same experiment and explains the output. `output/experiment.json` is the deterministic result served in the interactive portfolio demonstration.

## Protocol

1. Generate 720 observations with weak (0.10) or strong (0.92) target temperature and humidity dependence; both conditions use a fixed seed and split.
2. Train four explicit NumPy ridge/basis models using 432 rows. Use 144 validation rows to retain models within 15% of the best validation RMSE. Keep the final 144 rows separate for test RMSE and effect profiles.
3. Compare partial dependence (PDP) and first order accumulated local effects (ALE) on the same eight empirical quantile intervals, weighted centre both profiles and calculate mean pairwise absolute disagreement across retained models.
4. If only one model is retained, agreement is undefined. Do not use test scores to select models or interpret a profile as a causal effect.

## Scope and limitations

Four candidate models, one synthetic data generating mechanism and one fixed split are deliberately small. The quantile bin centre ALE approximation and the validation tolerance are explicitly defined. A real research study needs repeated data generation and splits, sensitivity analysis, matched explanation protocols, uncertainty intervals and independently justified selection criteria. No personal information, medical records, real energy customer data or credit decisions are used.

See the [research capability page](https://ayushahirahsalem.framer.website/research) for Ayu's ongoing doctoral research. This repository is distinct from that academic work.
