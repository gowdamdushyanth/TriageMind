# TriageMind

TriageMind helps a security analyst decide what to do with a network alert. For each alert it gives:

- the **type of attack**, from two Random Forests and XGBoost, averaged and calibrated
- the **severity** (Low, Medium, High or Critical), from a model that learned from independent human ratings and a rule for Critical that people confirmed on 77 of 81 new alerts, with the risk formula R(x) shown next to it
- the most likely **MITRE ATT&CK techniques**, found with Sentence-BERT and the reviewers' ratings of earlier alerts, and checked against the ATT&CK database
- a **decision**: recommend a technique, or send the alert to an analyst when the system is not sure
- an optional **explanation written by Gemini** from the retrieved evidence, with its sources checked and weak statements marked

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

The app answers only on the computer it runs on, so nobody else in the same network can open it.

Open **Network Flow Classifier**, pick one of the sample flows and run it. You can also upload a CSV file with the 42 UNSW-NB15 fields. The page warns you if the file does not look like the network the models learned from. It then sends every alert of the file to a person, and it offers to learn the new network from 20 answers. Up to 500 flows can be triaged at once; the alerts that need a person can then be checked in groups of similar flows.

Gemini is optional. To use it, copy `.env.example` to `.env` and put your own key in it. The app asks for your approval before it sends anything to Gemini, and it masks IP addresses, e-mail addresses and user names first. Never commit `.env`.

An extra check of Gemini's statements uses a small language model that runs on your computer (about 700 MB). It is optional; without it the app says that the check was skipped. Download it once with `python -m src.ai.entailment_check`.

## Run the tests

```powershell
python scripts/check_everything_v1.py
```

This runs the 558 unit tests and the checks of the app's pages. Tests that need the reviewers' private files or an older model are skipped.

## Folders

| Folder | Contents |
|---|---|
| `app/` | The Streamlit app, one file per page in `app/views/` |
| `src/` | The main program: classifier, severity, ATT&CK search, decision, Gemini, evaluation |
| `configs/` | Settings. The app uses `flow_pipeline_v10.json` and the files it names, `retrieval_v1.json` and `attack_example_search_v2.json` |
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
| Does a short list of possible types help? | It holds the right type for 87% of the attacks, against 77% for the single answer, with 1.5 names on average |
| How well does the severity model agree with people? | Macro-F1 0.76 in cross-validation on 450 rated alerts. It finds 42 of the 49 serious ones |
| How good is the risk formula R(x) on new alerts? | Macro-F1 0.58 on 150 new alerts with learned weights, 0.32 with the starting weights |
| When is an alert Critical? | When a completed session on an important service returned at least 800,000 bytes, or at least 400,000 for Exploits and Worms. People rated 77 of 81 new alerts of this kind Critical (95%, interval 88% to 98%). Two earlier rules failed on new alerts and were replaced. The rule finds only the clear cases: of 17 earlier Critical alerts it misses 12, and the app then shows High with a hint |
| Does the severity work on another network? | On 80 ToN-IoT flows rated by people, a model on the inputs both datasets share reaches macro-F1 0.72, against 0.44 for a fixed level per attack type |
| Does the importance of the target help to set the priority? | Not as tested: on 48 cases the app's priority table agreed with two reviewers no better than the severity alone (26 and 24 of 48, against 27 and 23) |
| How much work is left for an analyst? | On all 82,332 test flows: 53.9% go to an analyst, 33.2% are closed as "no attack" (1.45% of the attacks are missed this way) and 12.9% get a recommended technique. If similar alerts are checked in groups, the analyst opens 22.9% of the flows. This is a count with the dataset's labels; no person has worked with the groups yet |
| Are Gemini's statements supported by the evidence? | Two reviewers and a third for disagreements judged 2,241 statements on 120 alerts: 97.1% supported with retrieval and 99.5% without in the first run, 98.7% and 98.1% in a second run with stricter rules. Retrieval makes the sources checkable, but does not make the text better supported |
| Are Gemini's recommended steps supported? | With a rule that asks for the reason of every step, people rejected 2 of 76 steps (2.6%), against 11 of 115 (9.6%) without it, on the same 60 alerts |
| Can a program find unsupported statements? | Partly: a small entailment model that reads the evidence as sentences marked 12 of 14 unsupported statements and 12 of 186 supported ones (37 before the evidence was written as sentences). It only marks them for the analyst |
| Do people triage better with it? | In a second timed study two reviewers got 43 of 80 calls right with it and 32 of 80 without it (p = 0.043). A third person did not gain (14 of 40 both ways). Over all three the gain is 12.5 percentage points (2.5 to 21.9) |
| Does it save an analyst's time? | No: neither timed study shows a saving |
| How good is the ATT&CK search for network alerts? | 43 of 60 alerts have a technique that both reviewers accept; the search has it in the first five for 77% of them and in the first ten for 95%. With the ratings of the other alerts added, the first technique is one that both accept for 34 of the 60 alerts, against 19 with the search alone |
| Does the app notice a file from another network? | It warned for every tested file that was half attacks from another network, and for no file from its own. For normal traffic of one other network it warned in only 46% of the cases |
| Can text in a log steer Gemini? | In a live test with 12 injected instructions in one synthetic incident, Gemini followed none and pointed out 8 |
| Is the learned severity better than established schemes? | Yes: macro-F1 0.76 against 0.31 for the Suricata priority and 0.54 for impact x confidence |
| Does SHAP for one Random Forest describe the app's whole classifier? | Mostly: SHAP for the whole classifier ranks the fields in a similar order (Spearman 0.875) |
| What does a split by capture session cost? | Up to 0.085 macro-F1 (trained on January, tested on February 2015) |
| How many labels does a new network need? | A small detector trained on 20 typical flows separates attacks from normal traffic with a mean ROC-AUC of 0.92 on two other networks, but 0.73 in the worst of 20 repeats. On a third one (GeNIS, recorded in 2025) it is 0.93, at worst 0.90 |
| What happens on a network from 2025 without labels? | On GeNIS nothing carries over: ROC-AUC 0.08 for the app's classifier. The app warned for every file, but it would still have closed nearly all attacks. Since then, every alert of a file with this warning goes to a person |
| Why are Analysis, Backdoor and DoS seldom named right? | The full capture lists most of these connections under several attack names. If any of these names counts, 92% of the attacks are named right, with one name 77% |
| How many false alerts does it raise? | 24.5% of the normal flows of the test file, but 0.73% of all 2.2 million normal records of the same capture |

The app's **Research Results** page shows every experiment with charts and tables.

### Limitations

- The official test file was used three times to decide whether a new classifier is kept. That was a mistake: a test file should be used only at the end. The estimated effect is small (0.001 in macro-F1). A fresh test was possible only for normal and Generic flows, because the official files contain every flow of the other eight types.
- The severity score of 0.76 comes from cross-validation. On two rounds of 80 new alerts the model found 48 of 51 and 55 of 56 serious alerts (macro-F1 0.58 and 0.64).
- The rule for Critical was tested only on large replies from important services. On 610 alerts rated before the reviewers' guide had a clear border between High and Critical, only 5 of its 14 Critical calls were right. In the lower range (400,000 to 799,999 bytes) one of the two reviewers called only half of the alerts Critical, and a third person decided.
- The rare attack types are often confused with each other. Port numbers would help a little, but the official files do not have them.
- The ranking with ratings was tested on the 60 alerts from which its rule was made, one left out at a time, and it knows only what two reviewers accepted.
- A model trained on one network does not work well on another without some labelled flows from it.
- The system has not been used by analysts in a real security team. The timed studies had two and three people and 40 and 80 alerts.
- The rule for Gemini's recommended steps was written after reading the rejected steps of the same alerts, so new alerts would be a harder test.
- One Gemini model was tested. A larger test with instructions hidden in logs (126 calls) is prepared but not yet run.
- Part of the code was written with an AI assistant.

## Data sources

| Source | Used for |
|---|---|
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (Moustafa and Slay, 2015) | Training and testing |
| [GeNIS](https://doi.org/10.5281/zenodo.14919237) (Silva et al., 2025, CC BY 4.0) | Last test on a network that no choice had used |
| [UNSW-NB15, the four full CSV files](https://doi.org/10.5281/zenodo.10140548) (copy on Zenodo, CC BY 4.0) | Final test on unseen flows |
| [MITRE ATT&CK](https://attack.mitre.org/) Enterprise 19.2 | Technique search |
| [Atomic Red Team](https://github.com/redcanaryco/atomic-red-team) (MIT licence) | Examples for typed incidents |
| [Sigma](https://github.com/SigmaHQ/sigma) (Detection Rule License 1.1) | Examples for typed incidents |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Sentence encoder |
