"""A level for typed incidents, learned from outside experts and tested on other outside experts (plan of 27 Dec 2026, before the score; guide's points 26, 27).

Weak spot  All human levels of this project come from three reviewers who were found through one contact. And a typed incident gets its level from a few keywords.
Idea       Sigma (SigmaHQ) is a public collection of detection rules. Hundreds of security experts wrote them, and every rule has a level: informational, low, medium,
           high or critical. 177 are critical. Nobody of this project chose these people or knows them.
Rules      title and the texts a rule looks for, in the form of a typed incident (sigma_question in src/retrieval/attack_examples.py). Same title twice: the first.
Learning   the older 80% of the rules by their date. Candidates: words (TF-IDF), meaning (the sentence vectors of the app), both; logistic regression with
           C = 0.3, 1, 3, 10; the level with the highest chance, or the average level rounded. Chosen by the weighted kappa (quadratic) in five groups by author:
           no author is in two groups. Nearly equal (0.005): the simpler one (words, meaning, both; smaller C; highest chance first).
Test 1     the newest 20% of the Sigma rules
Test 2     Splunk's own detections, written by another company. Splunk gives each a type and a risk score. "strong": type TTP with a score of 50 or more; "weak": type
           Anomaly or Hunting with a score of at most 25 or none. Rules that mention Sigma were left out (splunk_questions). Same titles as in Sigma: left out.
           Measure: the chance that a strong one gets a higher average level than a weak one (ROC-AUC).
Compared   the app's keyword rules (LogTriageParser) and, in test 1, always the most frequent level
Measure    test 1: weighted kappa, exact level, at most one level off, precision and recall of Critical; 95% intervals from 2,000 bootstrap samples of rules
Adoption   test 1: weighted kappa higher than with the keywords (95% interval above 0); test 2: AUC with a 95% interval above 0.60 and higher than with the keywords
Use        shown for typed incidents beside the keyword level, as "how serious experts call such events". The model of the app is then learned from all rules.
Limits     A rule describes one kind of event. It does not know the machine, and an incident may hold several events. Sigma's authors rate how sure and how bad a hit
           would be. The levels are not those of the network alerts.

Usage: python scripts/incident_level_v1.py   -> results/incident_level_v1/summary.json (one time), models/incident_level_v1/ if adopted
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import yaml
import zipfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.triage.expert_level import LEVELS, form, inputs, level_of  # noqa: E402

OUT, NEW = ROOT / "results/incident_level_v1", ROOT / "models/incident_level_v1"
KINDS, STRENGTHS, SEED, DRAWS, CLOSE = ("words", "meaning", "both"), (0.3, 1.0, 3.0, 10.0), 20261231, 2000, 0.005


def rules() -> list[dict]:
    """Sigma's rules with level, date and author, oldest first."""
    import evaluate_example_search_sigma_v1 as earlier
    from src.retrieval.attack_examples import SIGMA_FOLDERS, strings

    found = {}
    with zipfile.ZipFile(earlier.source(earlier.SIGMA, False)) as archive:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if not (name.endswith(".yml") and len(parts) > 2 and parts[1] in SIGMA_FOLDERS):
                continue
            rule = next(yaml.load_all(archive.read(name).decode("utf-8"), yaml.CSafeLoader))
            level = str(rule.get("level", "")).capitalize()
            lines = [s for part, content in (rule.get("detection") or {}).items() if part not in ("condition", "timeframe") and not part.lower().startswith("filter") for s in strings(content)]
            if level in LEVELS and lines and rule.get("date"):
                title = str(rule["title"]).strip()
                found.setdefault(title.lower(), {"title": title, "log": "\n".join(dict.fromkeys(lines)), "level": LEVELS.index(level), "date": str(rule["date"]).replace("/", "-")[:10],
                                                 "author": re.split(r"[,(@]", str(rule.get("author") or "unknown"))[0].strip().lower()})
    return sorted(found.values(), key=lambda r: (r["date"], r["title"]))


def splunk(titles: set[str]) -> tuple[list[dict], np.ndarray]:
    """Splunk's strong and weak detections."""
    import evaluate_example_search_sigma_v1 as earlier
    import evaluate_example_search_splunk_v1 as other
    from src.triage.mitre_retrieval import MITRE_FILE
    from rag_known_techniques_v1 import techniques_of

    known, _ = techniques_of(json.loads(MITRE_FILE.read_text(encoding="utf-8"))["objects"])
    path = earlier.source(other.SPLUNK, False)
    questions = {q["id"]: q for q in other.splunk_questions(path, {t for t, x in known.items() if x["live"]})[0]}

    def scores(x) -> list[float]:
        if isinstance(x, dict):
            return [float(v) for k, v in x.items() if k == "score" and isinstance(v, (int, float))] + [s for v in x.values() for s in scores(v)]
        return [s for v in x for s in scores(v)] if isinstance(x, list) else []

    kept, strong = [], []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith(".yml") and name.split("/")[1] == "detections":
                rule = yaml.load(archive.read(name).decode("utf-8"), yaml.CSafeLoader)
                q, most = questions.get(rule["id"]), max(scores([rule.get("finding"), rule.get("intermediate_findings"), rule.get("rba")]), default=None)
                if q is None or q["title"].lower() in titles:
                    continue
                if rule["type"] == "TTP" and most is not None and most >= 50:
                    kept.append(q), strong.append(True)
                elif rule["type"] in ("Anomaly", "Hunting") and (most is None or most <= 25):
                    kept.append(q), strong.append(False)
    return kept, np.array(strong)


def learn(kind: str, strength: float, texts: list[str], vectors: np.ndarray, y: np.ndarray):
    words = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"[A-Za-z][A-Za-z0-9]+").fit(texts) if kind != "meaning" else None
    return words, LogisticRegression(C=strength, max_iter=2000).fit(inputs(kind, words, texts, vectors), y)


def chances(model, matrix) -> np.ndarray:
    p = np.zeros((matrix.shape[0], len(LEVELS)))
    p[:, np.asarray(model.classes_, int)] = model.predict_proba(matrix)
    return p


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    return float(cohen_kappa_score(a, b, weights="quadratic", labels=range(len(LEVELS))))


def keyword_level(title: str, log: str) -> int:
    from src.triage.parser import LogTriageParser

    return LEVELS.index(LogTriageParser.analyze_offline(title, "Other", "Other", log).severity)


def main() -> None:
    if OUT.exists() or NEW.exists():
        raise SystemExit("Already run.")
    from src.triage.mitre_retrieval import MitreRetriever

    started, encoder, data = time.perf_counter(), MitreRetriever().encoder, rules()
    encode = lambda texts: encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, batch_size=64).astype(np.float32)  # noqa: E731
    texts, y, authors = [form(r["title"], r["log"]) for r in data], np.array([r["level"] for r in data]), np.array([r["author"] for r in data])
    vectors, cut = encode(texts), int(len(data) * 0.8)
    old, new = np.arange(cut), np.arange(cut, len(data))
    print(f"{len(data):,} rules by {len(set(authors)):,} first authors; {time.perf_counter() - started:.0f} s", flush=True)

    table = {}
    for kind in KINDS:
        for strength in STRENGTHS:
            held = np.zeros((cut, len(LEVELS)))
            for fit, rest in GroupKFold(5).split(old, groups=authors[old]):
                words, model = learn(kind, strength, [texts[i] for i in fit], vectors[fit], y[fit])
                held[rest] = chances(model, inputs(kind, words, [texts[i] for i in rest], vectors[rest]))
            for rounded in (False, True):
                table[kind, strength, rounded] = kappa(y[old], level_of(held, rounded))
        print(kind, {f"{s} {'rounded' if r else 'highest'}": round(v, 3) for (k, s, r), v in table.items() if k == kind}, f"{time.perf_counter() - started:.0f} s", flush=True)
    kind, strength, rounded = next(key for key, value in table.items() if value >= max(table.values()) - CLOSE)

    words, model = learn(kind, strength, [texts[i] for i in old], vectors[old], y[old])
    p = chances(model, inputs(kind, words, [texts[i] for i in new], vectors[new]))
    truth, said = y[new], level_of(p, rounded)
    keywords, frequent = np.array([keyword_level(data[i]["title"], data[i]["log"]) for i in new]), np.full(len(new), np.bincount(y[old]).argmax())
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(new), len(new)) for _ in range(DRAWS)]
    interval = lambda f: np.percentile([f(d) for d in draws], [2.5, 97.5]).tolist()  # noqa: E731
    top = LEVELS.index("Critical")
    one = {name: {"weighted_kappa": kappa(truth, a), "exact": float((a == truth).mean()), "at_most_one_level_off": float((abs(a - truth) <= 1).mean()),
                  "critical": {"rules": int((truth == top).sum()), "called": int((a == top).sum()), "right": int(((a == top) & (truth == top)).sum())}}
           for name, a in {"learned from experts": said, "keywords": keywords, "always the most frequent level": frequent}.items()}
    gain = {"difference": one["learned from experts"]["weighted_kappa"] - one["keywords"]["weighted_kappa"], "ci95": interval(lambda d: kappa(truth[d], said[d]) - kappa(truth[d], keywords[d]))}
    one["learned from experts"]["ci95"] = interval(lambda d: kappa(truth[d], said[d]))

    detections, strong = splunk({r["title"].lower() for r in data})
    other = [form(q["title"], q["log"]) for q in detections]
    average = chances(model, inputs(kind, words, other, encode(other))) @ np.arange(len(LEVELS))
    simple = np.array([keyword_level(q["title"], q["log"]) for q in detections])
    draws = [rng.integers(0, len(strong), len(strong)) for _ in range(DRAWS)]
    two = {"detections": len(strong), "strong": int(strong.sum()), "auc": float(roc_auc_score(strong, average)), "ci95": interval(lambda d: roc_auc_score(strong[d], average[d])),
           "auc_keywords": float(roc_auc_score(strong, simple)), "gain_ci95": interval(lambda d: roc_auc_score(strong[d], average[d]) - roc_auc_score(strong[d], simple[d])),
           "average_level": {"strong": float(average[strong].mean()), "weak": float(average[~strong].mean())}}
    adopted = bool(gain["ci95"][0] > 0 and two["ci95"][0] > 0.60 and two["gain_ci95"][0] > 0)
    confusion = [[int(((truth == a) & (said == b)).sum()) for b in range(len(LEVELS))] for a in range(len(LEVELS))]
    result = {"rules": len(data), "first_authors": len(set(authors)), "levels": {name: int((y == i).sum()) for i, name in enumerate(LEVELS)}, "learned_from": len(old), "newest_rules_from": data[cut]["date"],
              "choice": {f"{k}, C {s}, {'rounded' if r else 'highest'}": v for (k, s, r), v in table.items()}, "chosen": {"kind": kind, "C": strength, "rounded": rounded},
              "test_1_newest_rules": {"rules": len(new), **one, "gain_over_keywords": gain, "confusion_true_by_said": confusion}, "test_2_splunk": two, "adopted": adopted}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "incident_level_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), **result}, indent=2), encoding="utf-8")
    if adopted:
        words, model = learn(kind, strength, texts, vectors, y)
        NEW.mkdir(parents=True)
        joblib.dump({"kind": kind, "words": words, "model": model, "rounded": rounded}, NEW / "expert_level.joblib", compress=3)
    print(json.dumps({k: v for k, v in result.items() if k != "choice"}, indent=1), f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
