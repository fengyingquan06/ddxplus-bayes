"""Fit a four-class Bayesian network from the official DDXPlus splits."""
import argparse
import ast
import csv
import json
import math
from collections import Counter
from pathlib import Path

from infer import ROOT, infer

DISEASES = ["GERD", "Pericarditis", "Stable angina", "Unstable angina"]

def records(path, allowed):
    with path.open(encoding="utf-8", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            if row["PATHOLOGY"] in DISEASES:
                yield index, row, set(ast.literal_eval(row["EVIDENCES"])) & allowed


def fit(directory):
    metadata = json.loads((directory / "release_evidences.json").read_text())
    allowed = {key for key, item in metadata.items() if item["data_type"] == "B"}
    counts = Counter()
    positives = {disease: Counter() for disease in DISEASES}
    for _, row, evidence in records(directory / "train.csv", allowed):
        disease = row["PATHOLOGY"]
        counts[disease] += 1
        positives[disease].update(evidence)
    total = sum(counts.values())
    if any(not counts[disease] for disease in DISEASES):
        raise ValueError("Each disease needs training rows.")

    def mutual_information(key):
        present = sum(positives[disease][key] for disease in DISEASES)
        score = 0
        for disease, count in counts.items():
            positive = positives[disease][key]
            for joint, marginal in ((positive, present), (count - positive, total - present)):
                if joint:
                    score += joint / total * math.log2(joint * total / (count * marginal))
        return score

    def select(risk, size):
        pool = [key for key in allowed if metadata[key]["is_antecedent"] == risk]
        return sorted(pool, key=lambda key: (-mutual_information(key), key))[:size]

    features = select(False, 12) + select(True, 4)
    nodes = [{"id": "D", "domain": DISEASES, "parents": [],
              "cpt": {d: counts[d] / total for d in DISEASES}}]
    for key in features:
        item = metadata[key]
        cpt = {}
        for disease in DISEASES:
            q = (positives[disease][key] + 1) / (counts[disease] + 2)
            cpt[disease] = [1 - q, q]
        nodes.append({"id": key, "domain": [0, 1], "parents": ["D"],
                      "name": item["question_en"], "risk": item["is_antecedent"],
                      "counts": {d: positives[d][key] for d in DISEASES}, "cpt": cpt})
    return {"nodes": nodes, "train_counts": dict(counts)}, features


def evaluate(directory, model, features):
    matrix = {d: Counter() for d in DISEASES}
    full = {d: Counter() for d in DISEASES}
    examples = {}
    for index, row, observed in records(directory / "test.csv", set(features)):
        label = row["PATHOLOGY"]
        ranking = infer(model, dict.fromkeys(observed, 1))["posterior"]
        explicit = infer(model, {k: int(k in observed) for k in features})["posterior"]
        first, second = ranking[:2]
        matrix[label][first[0]] += 1
        full[label][explicit[0][0]] += 1
        gap = first[1] - second[1]
        tests = [
            ("典型", first[0] == label and first[1] >= .80 and len(observed) >= 3),
            ("稀证据", 0 < len(observed) <= 2),
            ("混淆", len(observed) >= 3 and gap <= .05),
        ]
        for tag, qualifies in tests:
            if qualifies:
                bucket = examples.setdefault((tag, label), [])
                if len(bucket) >= 4:
                    continue
                bucket.append({
                    "row": index, "age": int(row["AGE"]), "sex": row["SEX"],
                    "gold": label, "tag": tag, "evidence": sorted(observed), "ranking": ranking,
                })
    categories = ("典型", "稀证据", "混淆")
    limits = (4, 3, 3)
    cases = []
    used = set()
    for tag, limit in zip(categories, limits):
        buckets = [examples.get((tag, disease), []) for disease in DISEASES]
        group = [bucket[i] for i in range(4) for bucket in buckets if i < len(bucket)]
        unique = [case for case in group if case["row"] not in used][:limit]
        cases.extend(unique)
        used.update(case["row"] for case in unique)
    return {"cases": cases, "positive_matrix": matrix, "encoded_matrix": full}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    directory = parser.parse_args().dataset
    model, features = fit(directory)
    write_json(ROOT / "model.json", model)
    write_json(ROOT / "results.json", evaluate(directory, model, features))
