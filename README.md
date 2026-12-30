# IBD Gut Microbiome Classifier and Lab Assistant

Can the bacteria in a stool sample tell Crohn's disease, ulcerative colitis and non-IBD apart? I built this project to find out. It also has a small lab assistant built with LangGraph.

This is a research prototype, not a diagnostic tool.

## What I found
I used 1,610 samples from 130 patients. Each patient was tested by a model that had never seen their samples.

| Model | Balanced accuracy | Macro F1 |
|---|---|---|
| Baseline | 0.33 | 0.21 |
| Random Forest | 0.40 | 0.38 |
| XGBoost | 0.41 | 0.41 |

The answer is "only weakly". XGBoost did a little better than the baseline. It got about 60% of Crohn's samples right, but only 30% of ulcerative colitis and 32% of non-IBD samples.

![Results tab](screenshots/results.png)

## How it works
- **Quality checks:** samples with fewer than 10 species or duplicate profiles are left out.
- **Model:** rare species are filtered, the data gets a centred log-ratio transform, and Random Forest and XGBoost are compared using 5-fold patient-grouped cross-validation. SHAP shows which species the model relied on.
- **Assistant:** it sends each question to SOP search (LangChain, FAISS, FastEmbed), a results explainer or a buffer calculator. Python does the buffer maths.

![Lab assistant](screenshots/assistant.png)

## Data
Download the HMP2 metadata CSV and the merged taxonomic profiles (`taxonomic_profiles_3.tsv.gz`) from [IBDMDB](https://ibdmdb.org/results). Put both in `data/`. The data is not included in this repo.

## Run it
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python clean_metadata.py
    python train.py data/taxonomic_profiles_3.tsv.gz data/metadata_clean.csv
    streamlit run app.py

For the assistant, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your Groq API key. The first question is slower because the embedding model has to download.

## Tests
    pip install pytest
    python -m pytest

## Limitations
- The best model was picked on the same folds used to score it, so its score is slightly optimistic.
- Patients with more samples carry more weight.
- There is no external validation, and diet, medication and age are not accounted for.
- SHAP shows what the model used, not what causes disease.
- The SOP is an unvalidated draft, and the assistant can get things wrong.