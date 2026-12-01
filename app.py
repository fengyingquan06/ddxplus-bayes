"""Local browser interface backed by the same inference engine as the CLI."""
import html
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from infer import NOTICE, ROOT, infer

MODEL = json.loads((ROOT / "model.json").read_text())
CASES = json.loads((ROOT / "results.json").read_text())["cases"]
FEATURES = MODEL["nodes"][1:]
CN = {"GERD": "胃食管反流病", "Pericarditis": "心包炎",
      "Stable angina": "稳定型心绞痛", "Unstable angina": "不稳定型心绞痛"}


def render(query):
    row = query.get("case", [str(CASES[0]["row"])])[0]
    case = next((c for c in CASES if str(c["row"]) == row), None)
    evidence = dict.fromkeys(case["evidence"], 1) if case else {}
    if "apply" in query:
        evidence = {n["id"]: int(query[n["id"]][0]) for n in FEATURES
                    if query.get(n["id"], ["?"])[0] in ("0", "1")}
    start = time.perf_counter()
    result = infer(MODEL, evidence)
    elapsed = (time.perf_counter() - start) * 1_000

    options = ['<option value="custom">自定义证据</option>']
    for c in CASES:
        selected = " selected" if c == case else ""
        options.append(f'<option{selected} value="{c["row"]}">#{c["row"]} · {c["tag"]} · {CN[c["gold"]]}</option>')
    fields, chips = [], []
    for node in FEATURES:
        key = node["id"]
        value = evidence.get(key)
        choices = "".join(f'<option value="{v}"{" selected" if value == v else ""}>{label}</option>'
                          for v, label in (("?", "未知"), (1, "是"), (0, "否")))
        fields.append(f'<label><span><b>{key}</b> {html.escape(node["name"])}</span><select name="{key}">{choices}</select></label>')
        active = " class=on" if key in evidence else ""
        chips.append(f'<span{active}>{key}{"=" + str(value) if value is not None else ""}</span>')

    bars = []
    for disease, prob in result["posterior"]:
        prior = MODEL["nodes"][0]["cpt"][disease]
        bars.append(f'<div class="rank"><b>{CN[disease]}</b><strong>{prob:.2%}</strong></div>'
                    f'<div class="track"><div style="width:{prob:.6%}"></div></div>'
                    f'<small>先验 {prior:.2%} · 未归一化权重 {result["weights"][disease]:.5g}</small>')
    hidden = [f["id"] for f in result["factors"] if f["value"] is None]
    disease_order = MODEL["nodes"][0]["domain"]
    headers = "".join(f'<th>{CN[d]}</th>' for d in disease_order)
    factors = []
    for f in result["factors"]:
        if f["value"] is not None:
            cells = "".join(f'<td>{f["factor"][d]:.5f}</td>' for d in disease_order)
            factors.append(f'<tr><th>{f["id"]}={f["value"]}</th>{cells}</tr>')
    label = f'测试集 #{case["row"]} · 数据集标签 {CN[case["gold"]]}' if case else '自定义证据'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>DDXPlus 贝叶斯诊断实验</title>
<style>
*{{box-sizing:border-box}}body{{background:#eef2f3;color:#172d35;font:15px/1.5 system-ui;margin:0}}main{{max-width:1160px;margin:auto;padding:28px}}h1{{font-size:34px;margin:0}}h2{{font-size:19px;margin:0 0 14px}}p{{margin:8px 0}}header{{margin-bottom:20px}}section{{background:white;border:1px solid #dce4e6;border-radius:14px;padding:18px 22px;margin-bottom:15px}}.grid{{display:grid;grid-template-columns:1.12fr 1fr;gap:16px}}.muted,small{{color:#526872}}.toolbar{{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:16px}}select,button{{font:inherit;padding:5px 9px;border:1px solid #b0c2c6;border-radius:7px;background:white;color:inherit}}button{{background:#14594f;color:white;border:0;padding:7px 13px;cursor:pointer}}label{{display:flex;justify-content:space-between;align-items:center;gap:8px;border-bottom:1px solid #edf1f1;padding:5px 0;font-size:12px}}label select{{font-size:12px}}.rank{{display:flex;justify-content:space-between;margin-top:12px}}.track{{height:8px;border-radius:8px;background:#e9eff0;overflow:hidden}}.track div{{height:100%;background:#167c68}}.network{{text-align:center;background:#f4f8f7;padding:12px;border-radius:8px;margin-bottom:14px}}.chips{{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}}.chips span{{background:#e8eeee;border-radius:5px;padding:3px;font-size:12px}}.chips .on{{background:#c1e9db;color:#114f45;font-weight:bold}}details{{margin-top:14px}}table{{width:100%;font-size:11px;text-align:center;border-collapse:collapse}}td,th{{padding:4px;border-bottom:1px solid #e3ebec}}@media(max-width:750px){{.grid{{grid-template-columns:1fr}}main{{padding:12px}}}}
</style><main>
<header><h1>DDXPlus 贝叶斯诊断实验</h1><p class="muted">{NOTICE}</p></header>
<form class="toolbar"><label for="case">测试病例</label><select id="case" name="case">{''.join(options)}</select><button>载入病例</button><a href="?case=custom">清空证据</a></form>
<div class="grid"><section><h2>观测证据</h2><form><input type="hidden" name="case" value="{case['row'] if case else 'custom'}"><input type="hidden" name="apply" value="1">{''.join(fields)}<p><button>更新后验</button></p></form></section>
<div><section><h2>疾病后验排序</h2><p class="muted">{label}</p>{''.join(bars)}
<p class="muted">归一化常数 Z = {result['z']:.6g} · 推理耗时 {elapsed:.3f} ms</p></section>
<section><h2>网络结构与消元</h2><div class="network"><b>疾病 D（四种取值）</b><div>↓ 每个证据节点的父节点均为 D</div><div class="chips">{''.join(chips)}</div></div>
<p>已观测 {len(evidence)} 个节点 · 边缘化 {len(hidden)} 个节点</p>
<details><summary>查看消元顺序和中间因子</summary><p>{' → '.join(hidden) or '无未观测节点'}</p>
<p>每个未观测节点求和后产生全 1 因子。</p><table><tr><th>证据</th>{headers}</tr>{''.join(factors)}</table></details></section></div></div></main></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/":
            self.send_error(404)
            return
        page = render(parse_qs(url.query)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)


if __name__ == "__main__":
    print("http://127.0.0.1:8765")
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
