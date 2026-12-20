"""Real attack examples, each linked to one ATT&CK technique.

Three sources: what known groups and malware did (from ATT&CK), the commands security teams run to test their defences
(Atomic Red Team), and what public detection rules look for (Sigma).

``build_queries`` was moved here unchanged from scripts/evaluate_attack_procedure_retrieval_v1.py on 20 Dec 2026, so the
application and the benchmark build their examples with the same code. It drops examples that are too short, that name
their own technique, that repeat a technique's description, or that are linked to more than one technique.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
import yaml

from src.retrieval import ranking

WORD = re.compile(r"[a-z0-9]+")
LINK = re.compile(r"\[([^\]]+)\]\((?:https?://[^)]+)\)")
CITATION = re.compile(r"\(Citation:[^)]+\)", flags=re.IGNORECASE)
HTML = re.compile(r"<[^>]+>")
TECHNIQUE_ID = re.compile(r"\bT\d{4}(?:[._/]\d{3})?\b", re.IGNORECASE)


def normalize(text: str) -> str:
    return " ".join(WORD.findall(text.lower()))


def clean_description(text: str) -> str:
    text = LINK.sub(r"\1", text)
    text = CITATION.sub(" ", text)
    text = HTML.sub(" ", text)
    return " ".join(text.split())


def build_queries(objects: list[dict], app_techniques: list[dict]) -> tuple[list[dict], dict[str, int]]:
    stix_by_id = {obj.get("id"): obj for obj in objects if obj.get("id")}
    active_by_stix: dict[str, dict] = {}
    active_by_external: dict[str, dict] = {}
    for obj in objects:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        external_id = next((ref.get("external_id") for ref in obj.get("external_references", [])
                            if ref.get("source_name") == "mitre-attack"
                            and isinstance(ref.get("external_id"), str)
                            and ref["external_id"].startswith("T")), None)
        if external_id:
            active_by_stix[obj["id"]] = {**obj, "external_id": external_id}
            active_by_external[external_id] = obj
    indexed_docs = [normalize(tech["text"]) for tech in app_techniques]
    filters = Counter()
    candidates: list[dict] = []
    min_words = 12
    for relation in objects:
        if relation.get("type") != "relationship" or relation.get("relationship_type") != "uses":
            continue
        target = active_by_stix.get(relation.get("target_ref"))
        source = stix_by_id.get(relation.get("source_ref"))
        raw = relation.get("description")
        if target is None or source is None or not isinstance(raw, str) or not raw.strip():
            filters["not_eligible_relationship_or_missing_source"] += 1
            continue
        text = clean_description(raw)
        normalized = normalize(text)
        if len(normalized.split()) < min_words:
            filters["too_short"] += 1
            continue
        target_name = normalize(target.get("name", ""))
        target_id_normalized = normalize(target["external_id"])
        padded = f" {normalized} "
        if target_name and f" {target_name} " in padded:
            filters["mapped_technique_name_in_query"] += 1
            continue
        if target_id_normalized and f" {target_id_normalized} " in padded:
            filters["mapped_technique_id_in_query"] += 1
            continue
        if any(normalized in doc for doc in indexed_docs):
            filters["query_text_in_indexed_technique_document"] += 1
            continue
        candidates.append({
            "normalized_query": normalized,
            "query": text,
            "target_id": target["external_id"],
            "source_ref": relation["source_ref"],
            "source_type": source.get("type", "unknown"),
            "source_name": source.get("name", "unknown"),
            "relationship_stix_id": relation.get("id", ""),
            "source_url": next((ref.get("url", "") for ref in target.get("external_references", [])
                                 if ref.get("source_name") == "mitre-attack"
                                 and ref.get("external_id") == target["external_id"]), ""),
        })

    # Remove descriptions attached to more than one target. Exact text repeated
    # for one target is retained once and assigned to a single source group.
    by_text: dict[str, list[dict]] = defaultdict(list)
    for record in candidates:
        by_text[record["normalized_query"]].append(record)
    records: list[dict] = []
    for normalized, rows in sorted(by_text.items()):
        target_ids = {row["target_id"] for row in rows}
        if len(target_ids) != 1:
            filters["ambiguous_exact_query_text"] += len(rows)
            continue
        chosen = sorted(rows, key=lambda row: (row["source_ref"], row["relationship_stix_id"]))[0]
        chosen["query_id"] = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        chosen["mapping_origin"] = "MITRE ATT&CK STIX uses relationship; not human-adjudicated"
        records.append(chosen)
    if len({row["query_id"] for row in records}) != len(records):
        raise ValueError("Query identifier collision")
    return records, dict(filters)


def atomic_commands(path: Path, known: set[str]) -> list[tuple[str, str]]:
    """(technique, test name and command) with the test's default values filled in."""
    found = {}
    for tactic in yaml.load(path.read_text(encoding="utf-8"), yaml.CSafeLoader).values():
        for technique, block in tactic.items():
            for test in block.get("atomic_tests") or []:
                command = (test.get("executor") or {}).get("command") or ""
                for name, argument in (test.get("input_arguments") or {}).items():
                    command = command.replace("#{" + name + "}", str(argument.get("default", "")))
                if technique in known:
                    found[technique, test["auto_generated_guid"]] = TECHNIQUE_ID.sub(" ", f"{test['name']}\n{command}").strip()
    return [(technique, text) for (technique, _), text in sorted(found.items())]


SIGMA_FOLDERS = ("rules", "rules-emerging-threats", "rules-threat-hunting")


def strings(value) -> list[str]:
    """Every text a detection looks for, without the field names."""
    if isinstance(value, dict):
        return [s for v in value.values() for s in strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    return [value.strip()] if isinstance(value, str) and value.strip() else []


def sigma_question(rule: dict, text: str, known: set[str]) -> dict | None:
    """A rule as a person would type it: its title and the strings it looks for, without filters and technique IDs."""
    tags = {t[7:].upper() for t in rule.get("tags") or [] if re.fullmatch(r"attack\.t\d{4}(\.\d{3})?", str(t).lower())} & known
    if not tags or "atomic" in text.lower():
        return None
    looked_for = [s for name, part in (rule.get("detection") or {}).items()
                  if name not in ("condition", "timeframe") and not name.lower().startswith("filter") for s in strings(part)]
    looked_for = [s for s in dict.fromkeys(TECHNIQUE_ID.sub(" ", s).strip() for s in looked_for) if s]
    if not looked_for:
        return None
    log = "\n".join(looked_for)
    return {"id": str(rule["id"]), "title": rule["title"], "author": " ".join(str(rule.get("author") or "unknown").split()),
            "techniques": sorted(tags), "log": log, "form": f"{TECHNIQUE_ID.sub(' ', rule['title']).strip()}\n{log}"}


def sigma_questions(path: Path, known: set[str]) -> list[dict]:
    found = {}
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if name.endswith(".yml") and len(parts) > 2 and parts[1] in SIGMA_FOLDERS:
                text = archive.read(name).decode("utf-8")
                question = sigma_question(next(yaml.load_all(text, yaml.CSafeLoader)), text, known)
                if question:
                    found.setdefault(question["id"], question)
    return list(found.values())


class ExampleIndex:
    """Example texts searched with FAISS (meaning) and BM25 (words), summarised per technique."""

    def __init__(self, texts: list[str], techniques: Sequence[int | Sequence[int]], embeddings: np.ndarray, technique_count: int, k1: float = 1.5, b: float = 0.75):
        if not len(texts) == len(techniques) == len(embeddings):
            raise ValueError("Every example needs its technique (or a list of them) and one vector.")
        groups = [np.atleast_1d(t) for t in techniques]
        self.rows, self.owners = np.repeat(np.arange(len(groups)), [len(g) for g in groups]), np.concatenate(groups)
        self.count = technique_count
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.bm25 = ranking.make_bm25(texts, k1, b)

    def search(self, query: str, query_embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Best meaning score and best word score of each technique, and all examples from most to least similar."""
        similarity, order = self.index.search(np.asarray(query_embedding, dtype=np.float32)[None], self.index.ntotal)
        similarity, order = similarity[0], order[0]
        by_example = np.empty(self.index.ntotal, dtype=np.float32)
        by_example[order] = similarity
        semantic = np.full(self.count, -np.inf, dtype=np.float32)
        np.maximum.at(semantic, self.owners, by_example[self.rows])
        lexical = np.zeros(self.count, dtype=np.float64)
        np.maximum.at(lexical, self.owners, self.bm25(query)[self.rows])
        return semantic, lexical, order, similarity

    def examples_of(self, technique: int) -> np.ndarray:
        return self.rows[self.owners == technique]
