# TriageMind

TriageMind helps a security analyst decide what to do with a network alert. For each alert it gives:

- the **type of attack**, from two Random Forests and XGBoost, averaged and calibrated
- the **severity** (Low, Medium, High or Critical), from a model that learned from independent human ratings, with the risk formula R(x) shown next to it
- the most likely **MITRE ATT&CK techniques**, found with Sentence-BERT and checked against the ATT&CK database
- a **decision**: recommend a technique, or send the alert to an analyst when the system is not sure
- an optional **explanation written by Gemini** from the retrieved evidence, with its sources checked

Everything runs in a Streamlit app. It works without Gemini and without an internet connection once it is set up.

This is a research prototype, not a finished security product. A technique it suggests is a candidate that an analyst must check, not proof that the technique was used.

## How it works

```
network flow (42 fields)
   -> input check
   -> attack type and probability        src/triage/flow_classifier.py
   -> severity and risk formula R(x)     src/risk/
   -> ATT&CK search and ID check         src/triage/mitre_retrieval.py, src/retrieval/
   -> recommend or send to an analyst    src/risk/
   -> report, optional Gemini text       src/ai/
```

`src/pipeline/flow_triage.py` joins these steps. The app can also analyse an incident typed as text.

## Setup

You need Python 3.13. The project was developed and tested on Windows. Run these commands in the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Download the datasets, the ATT&CK database and the sentence encoder
python scripts/fetch_and_verify_data_v1.py --download-all

# Build the models (about 8 minutes)
python scripts/build_app_models_v5.py
```

The datasets and the models are not in this repository; these two scripts download and build them. An antivirus may warn about two downloaded files, because they contain the text of attack commands and detection rules. Nothing in them is ever run.

## Run the app

```powershell
streamlit run app/app.py
```

Open **Network Flow Classifier**, pick one of the sample flows and run it. You can also upload a CSV file with the 42 UNSW-NB15 fields.

Gemini is optional. To use it, copy `.env.example` to `.env` and put your own key in it. The app asks for your approval before it sends anything to Gemini. Never commit `.env`.

## Run the tests

```powershell
python scripts/check_everything_v1.py
```

This runs the 399 unit tests and the checks of the app's pages. Tests that need the reviewers' private files or an older model are skipped.

## Folders

| Folder | Contents |
|---|---|
| `app/` | The Streamlit app, one file per page in `app/views/` |
| `src/` | The main program: classifier, severity, ATT&CK search, decision, Gemini, evaluation |
| `configs/` | Settings. The app uses `flow_pipeline_v5.json`, `flow_risk_v5.json`, `retrieval_v1.json` and `attack_example_search_v2.json` |
| `scripts/` | Setup, training and experiments |
| `tests/` | Unit tests |
| `results/` | The saved results that the app shows and the models are built from |

Some experiment scripts also need larger datasets or the reviewers' private files, which are not here.

## Main results

| Question | Result |
|---|---|
| How well are the ten traffic types recognised? | Macro-F1 0.54 and accuracy 0.76 on all 82,332 official test flows |
| Does it help to leave unsure alerts to an analyst? | Accuracy 0.85 on the 84% of flows it decides itself |
| How well does the severity model agree with people? | Macro-F1 0.76 in cross-validation on 450 rated alerts. It finds 42 of the 49 serious ones |
| How good is the risk formula R(x) on new alerts? | Macro-F1 0.58 on 150 new alerts with learned weights, 0.32 with the starting weights |
| Are Gemini's statements supported by the evidence? | Two reviewers judged 60 alerts: 97.1% supported with retrieval, 99.5% without. Retrieval makes the sources checkable, but does not make the text better supported |

The app's **Research Results** page shows every experiment with charts and tables.

### Limitations

- The classifier saw the official test file three times while its settings were chosen.
- The severity score of 0.76 comes from cross-validation, not from a test on new alerts.
- The rare attack types are often confused with each other.
- A model trained on one network does not work well on another without some labelled flows from it.
- The system has not been used by analysts in a real security team.

## Data sources

| Source | Used for |
|---|---|
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (Moustafa and Slay, 2015) | Training and testing |
| [MITRE ATT&CK](https://attack.mitre.org/) Enterprise 19.2 | Technique search |
| [Atomic Red Team](https://github.com/redcanaryco/atomic-red-team) (MIT licence) | Examples for typed incidents |
| [Sigma](https://github.com/SigmaHQ/sigma) (Detection Rule License 1.1) | Examples for typed incidents |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Sentence encoder |
