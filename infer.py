"""Exact variable elimination for the star-shaped diagnostic network."""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTICE = "本实验系统仅用于教学，不构成医疗建议或临床决策依据。"


def infer(model, evidence):
    nodes = model["nodes"]
    unknown_keys = set(evidence) - {node["id"] for node in nodes[1:]}
    if unknown_keys or any(value not in (0, 1) for value in evidence.values()):
        raise ValueError("Evidence must map valid feature IDs to 0 or 1.")

    weights = nodes[0]["cpt"].copy()
    factors = []
    for node in nodes[1:]:
        key = node["id"]
        observed = evidence.get(key)
        factor = {
            disease: sum(cpt) if observed is None else cpt[observed]
            for disease, cpt in node["cpt"].items()
        }
        factors.append({"id": key, "value": observed, "factor": factor})
        for disease, likelihood in factor.items():
            weights[disease] *= likelihood

    normalizer = sum(weights.values())
    posterior = sorted(((d, w / normalizer) for d, w in weights.items()),
                       key=lambda item: -item[1])
    return {"factors": factors, "weights": weights, "z": normalizer, "posterior": posterior}


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("--case", type=int, metavar="ROW")
    parser.add_argument("--evidence", nargs="*", default=[], metavar="E_ID=0|1")
    args = parser.parse_args()
    model = json.loads((ROOT / "model.json").read_text())
    cases = json.loads((ROOT / "results.json").read_text())["cases"]
    evidence = {}
    print(NOTICE)
    if args.case is not None:
        case = next((case for case in cases if case["row"] == args.case), None)
        if not case:
            parser.error("Unknown case row. Available: " + ", ".join(str(c["row"]) for c in cases))
        print(f"测试集记录 #{case['row']}  |  标签 {case['gold']}  |  {case['tag']}")
        evidence.update(dict.fromkeys(case["evidence"], 1))
    try:
        for item in args.evidence:
            key, value = item.split("=", 1)
            evidence[key] = int(value)
        start = time.perf_counter()
        result = infer(model, evidence)
        elapsed = (time.perf_counter() - start) * 1_000
    except ValueError as exc:
        parser.error(str(exc))
    hidden = [factor["id"] for factor in result["factors"] if factor["value"] is None]
    diseases = model["nodes"][0]["domain"]
    print("查询变量 D  |  观测", evidence)
    print("消元顺序", " → ".join(hidden) or "无")
    print("病种列顺序", " | ".join(diseases))
    for factor in result["factors"]:
        if factor["value"] is not None:
            values = " | ".join(f"{factor['factor'][d]:.6f}" for d in diseases)
            print(f"  {factor['id']}={factor['value']}  {values}")
    print("未观测节点消元因子均为 (1, 1, 1, 1)")
    print(f"归一化常数 Z={result['z']:.7g}  |  推理耗时 {elapsed:.3f} ms")
    for disease, probability in result["posterior"]:
        print(f"{disease:<20}  {probability:>8.3%}  w={result['weights'][disease]:.6g}")


if __name__ == "__main__":
    main()
