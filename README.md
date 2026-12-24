# TriageMind

TriageMind helps a security analyst decide what to do with a network alert. For each alert it gives:

- the **type of attack**, from two Random Forests and XGBoost, averaged and calibrated
- the **severity** (Low, Medium, High or Critical), from a model that learned from independent human ratings and a rule for Critical learned from 530 rated alerts, with the risk formula R(x) shown next to it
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

Sign-in is on. Before the first start, add an administrator:

```powershell
python scripts/manage_users.py add <user name> admin
streamlit run app/app.py
```

The password is asked for and stored only as a salted hash in `data/users.json`. Add more users the same way, with the role `viewer` (can only read), `analyst` (can triage and use Gemini) or `admin` (can also delete incidents and read the audit log). Five wrong passwords within 15 minutes lock a user name for up to 15 minutes, and a session ends after 30 minutes without use. For a single-user demo on one computer only, start the app with `TRIAGEMIND_SIGN_IN=off`.

Saved incidents are encrypted. The key is created at `~/.triagemind/db.key` the first time an incident is saved. Keep a copy of it somewhere safe: without it the saved incidents cannot be read.

Open **Network Flow Classifier**, pick one of the sample flows and run it. You can also upload a CSV file with the 42 UNSW-NB15 fields.

Gemini is optional. To use it, copy `.env.example` to `.env` and put your own key in it. The app asks for your approval before it sends anything to Gemini, and it masks IP addresses, e-mail addresses and user names first. Never commit `.env`.

## Run the tests

```powershell
python scripts/check_everything_v1.py
```

This runs the 450 unit tests and the checks of the app's pages. Tests that need the reviewers' private files or an older model are skipped.

## Folders

| Folder | Contents |
|---|---|
| `app/` | The Streamlit app, one file per page in `app/views/` |
| `src/` | The main program: classifier, severity, ATT&CK search, decision, Gemini, evaluation |
| `configs/` | Settings. The app uses `flow_pipeline_v6.json`, `flow_risk_v6.json`, `retrieval_v1.json` and `attack_example_search_v2.json` |
| `scripts/` | Setup, training and experiments |
| `tests/` | Unit tests |
| `results/` | The saved results that the app shows and the models are built from |

Some experiment scripts also need larger datasets or the reviewers' private files, which are not here.

## Main results

| Question | Result |
|---|---|
| How well are the ten traffic types recognised? | Macro-F1 0.54 and accuracy 0.76 on all 82,332 official test flows |
| Does the score hold on flows never used for choosing? | The full capture has 2,227,727 flows that neither official file contains, but only normal and Generic ones. On them, 99.9% of normal flows are left alone (75.5% on the test file) and 98.7% of Generic flows are recognised (97.4%) |
| Does it help to leave unsure alerts to an analyst? | Accuracy 0.85 on the 84% of flows it decides itself |
| How well does the severity model agree with people? | Macro-F1 0.76 in cross-validation on 450 rated alerts. It finds 42 of the 49 serious ones |
| How good is the risk formula R(x) on new alerts? | Macro-F1 0.58 on 150 new alerts with learned weights, 0.32 with the starting weights |
| When is an alert Critical? | On 80 new alerts the old rule (R(x) at least 0.75) found none of 11 Critical ones. The new rule (a completed session on an important service with at least 100,000 bytes returned, or an FTP login) finds 14 of 15 in cross-validation on 530 rated alerts. On 80 further alerts it called 38 Critical, and people rated only 1 of them Critical (37 High) |
| Does the severity work on another network? | On 80 ToN-IoT flows rated by people, a model on the inputs both datasets share reaches macro-F1 0.72, against 0.44 for a fixed level per attack type |
| Does the importance of the target help to set the priority? | Not as tested: on 48 cases the app's priority table agreed with two reviewers no better than the severity alone (26 and 24 of 48, against 27 and 23) |
| How much work is left for an analyst? | On all 82,332 test flows: 57.6% go to an analyst, 33.2% are closed as "no attack" (1.45% of the attacks are missed this way) and 9.2% get a recommended technique |
| Are Gemini's statements supported by the evidence? | Two reviewers judged 60 alerts: 97.1% supported with retrieval, 99.5% without. Retrieval makes the sources checkable, but does not make the text better supported |
| Does it save an analyst's time? | Not in a first small study: two reviewers needed a median of 14.1 s per alert with its output and 11.1 s without. Their attack-or-normal calls were right more often with it (27 against 19 of 40), mainly for one of the two |
| Can text in a log steer Gemini? | In a live test with 12 injected instructions in one synthetic incident, Gemini followed none and pointed out 8 |
| Is the learned severity better than established schemes? | Yes: macro-F1 0.76 against 0.31 for the Suricata priority and 0.54 for impact x confidence |
| Does SHAP for one Random Forest describe the app's whole classifier? | Mostly: SHAP for the whole classifier ranks the fields in a similar order (Spearman 0.875) |
| What does a split by capture session cost? | Up to 0.085 macro-F1 (trained on January, tested on February 2015) |
| Can fewer alerts go to an analyst? | A fixed list for Generic alerts would cut reviews from 57.6% to 35.3% without missing more attacks, but the list is not supported by the ratings |

The app's **Research Results** page shows every experiment with charts and tables.

### Limitations

- The classifier saw the official test file three times while its settings were chosen. A fresh test was possible only for normal and Generic flows, because the official files contain every flow of the other eight types.
- The severity score of 0.76 comes from cross-validation. The rule for Critical could not be confirmed on new alerts: in a fourth round of 80 alerts people rated only 2 Critical, and only 1 of the rule's 38 Critical calls was right. Treat Critical as a strong hint.
- The rare attack types are often confused with each other. Port numbers would help a little, but the official files do not have them.
- A model trained on one network does not work well on another without some labelled flows from it.
- The system has not been used by analysts in a real security team. The only timed study had two reviewers and 40 alerts, and TriageMind did not save them time.
- Forms for more studies with people (ATT&CK relevance to rank 10, a second timed study) and more Gemini runs are prepared but not yet done.

## Data sources

| Source | Used for |
|---|---|
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (Moustafa and Slay, 2015) | Training and testing |
| [UNSW-NB15, the four full CSV files](https://doi.org/10.5281/zenodo.10140548) (copy on Zenodo, CC BY 4.0) | Final test on unseen flows |
| [MITRE ATT&CK](https://attack.mitre.org/) Enterprise 19.2 | Technique search |
| [Atomic Red Team](https://github.com/redcanaryco/atomic-red-team) (MIT licence) | Examples for typed incidents |
| [Sigma](https://github.com/SigmaHQ/sigma) (Detection Rule License 1.1) | Examples for typed incidents |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Sentence encoder |
