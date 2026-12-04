#!/usr/bin/env python3
"""
ツール呼び出しの正確さと速度を測る（BFCL：Berkeley Function Calling Leaderboard の問題を使う）

エージェントの土台になる「関数を正しく選び，正しい引数で呼び出せるか」を，公開ベンチマークの問題で測る．
OpenAI 互換 API（llama.cpp の llama-server，vLLM など）にツール定義を渡し，返ってきた tool_calls を
BFCL の正解（受け付ける値の一覧）と照らして採点する．あわせて，1問ごとの応答時間と生成速度を記録する．

問題の種類（BFCL v3 の非 live カテゴリ）:
  simple             関数 1 つ，呼び出し 1 回
  multiple           関数 2〜4 つから正しいものを選んで 1 回
  parallel           同じ関数を，1 回の応答で複数回呼ぶ
  parallel_multiple  複数の関数を，1 回の応答でそれぞれ呼ぶ
  irrelevance        渡した関数では答えられない質問．関数を呼ばないのが正解（無理に呼ばないか）

採点（BFCL の AST 方式を簡略化したもの）:
  - 関数名が正解と一致する（parallel 系は，呼び出しの数が一致し，順不同で全部対応がつく）
  - 正解に挙がった引数は，値が受け付ける値のどれかと一致する（文字列は空白・記号・大小文字を無視，
    整数は小数として受け付ける，リストは要素ごとに比べる）
  - 省略してよい引数（正解の一覧に "" がある）は，省略しても正解
  - 関数の定義にない引数を付けたら不正解
  - tool_calls を返さず本文に書いただけの場合は「形式の誤り」として不正解

記録（tool_bench_results.csv，1問1行）:
  category, id, ok（正誤）, error（不正解の理由）, n_calls（呼び出しの数）, latency_s（応答時間）,
  prompt_tokens, completion_tokens, gen_tps（生成速度：llama.cpp は timings，ほかは出力トークン ÷ 応答時間）

使い方:
  python3 tool_bench.py --label tool-gemma4-12b                       # 各カテゴリ 50 問ずつ（初回はデータを取得）
  python3 tool_bench.py --limit 0 --label tool-gemma4-12b-all         # 全問（1,240 問）
  python3 tool_bench.py --parallel 4 --label tool4-gemma4-12b         # 4人同時に投げる（速度の測定用）
  python3 tool_bench.py --categories simple,irrelevance --limit 10 --verbose

llama-server は --jinja を付けて起動しておくこと（ツール呼び出しに必要）．
"""
import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.request

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from audit_bench import save_csv  # noqa: E402  CSV の書き方（衝突の印の確認を含む）を共有する

BFCL_URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
CATEGORIES = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]
# 本文に呼び出しを書いたように見えるもの（JSON の "name"，<tool_call> タグ，f(x=...) の形）．
# これに当たらない本文は「呼ばずに自分で答えた」として，形式の誤りと分ける
FORMAT_PAT = re.compile(r'"name"\s*:|<tool_call>|<function|\b[a-zA-Z_][\w.]*\(\s*[a-zA-Z_]\w*\s*=')


# ---------------------------------------------------------------- データ
def ensure_data(data_dir):
    """BFCL のデータが手元になければ取得する（Apache-2.0）"""
    os.makedirs(os.path.join(data_dir, "possible_answer"), exist_ok=True)
    for c in CATEGORIES:
        targets = [f"BFCL_v3_{c}.json"] + ([] if c == "irrelevance" else [f"possible_answer/BFCL_v3_{c}.json"])
        for rel in targets:
            path = os.path.join(data_dir, rel)
            if not os.path.exists(path):
                print(f"取得: {rel}")
                urllib.request.urlretrieve(f"{BFCL_URL}/{rel}", path)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_problems(data_dir, categories, limit, seed):
    problems = []
    for c in categories:
        qs = load_jsonl(os.path.join(data_dir, f"BFCL_v3_{c}.json"))
        ans = {}
        if c != "irrelevance":
            ans = {a["id"]: a["ground_truth"] for a in load_jsonl(os.path.join(data_dir, "possible_answer", f"BFCL_v3_{c}.json"))}
        if limit and limit < len(qs):
            qs = random.Random(seed).sample(qs, limit)  # seed 固定で，どのモデルにも同じ問題を出す
        for q in qs:
            problems.append({"category": c, "id": q["id"], "messages": q["question"][0],
                             "functions": q["function"], "answer": ans.get(q["id"])})
    return problems


# ---------------------------------------------------------------- ツール定義の変換
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "integer": "integer", "string": "string",
            "boolean": "boolean", "array": "array", "object": "object", "number": "number"}


def to_json_schema(s):
    """BFCL の独自の型（dict, float, tuple, any）を JSON Schema に直す"""
    if not isinstance(s, dict):
        return s
    out = {}
    for k, v in s.items():
        if k == "type":
            if v == "any":
                continue  # 型を指定しない
            out["type"] = TYPE_MAP.get(v, v)
        elif k == "properties":
            out["properties"] = {name: to_json_schema(p) for name, p in v.items()}
        elif k in ("items", "additionalProperties"):
            out[k] = to_json_schema(v)
        elif k == "optional":
            continue  # JSON Schema にない独自のキー
        else:
            out[k] = v
    return out


def safe_name(name):
    """OpenAI 形式の関数名に使えない文字（. など）を _ にする"""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:64]


def build_tools(functions):
    tools, name_map = [], {}
    for f in functions:
        n = safe_name(f["name"])
        name_map[n] = f["name"]
        tools.append({"type": "function", "function": {
            "name": n, "description": f.get("description", ""), "parameters": to_json_schema(f["parameters"])}})
    return tools, name_map


# ---------------------------------------------------------------- 採点
def norm_str(s):
    # BFCL の比較と同じく，空白と一部の記号を除き，小文字にする
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def value_eq(m, a):
    if isinstance(a, bool) or isinstance(m, bool):
        return isinstance(a, bool) and isinstance(m, bool) and a == m
    if isinstance(a, (int, float)):
        return isinstance(m, (int, float)) and float(m) == float(a)
    if isinstance(a, str):
        return isinstance(m, str) and norm_str(m) == norm_str(a)
    if isinstance(a, list):
        return isinstance(m, list) and len(m) == len(a) and all(value_eq(x, y) for x, y in zip(m, a))
    if isinstance(a, dict):  # 入れ子の辞書：値は「受け付ける値の一覧」
        if not isinstance(m, dict) or set(m) - set(a):
            return False
        for k, vals in a.items():
            if k not in m:
                if "" not in vals:
                    return False
            elif not any(v != "" and value_eq(m[k], v) for v in vals):
                return False
        return True
    if a is None:
        return m is None
    return m == a


def check_call(call, gt_name, gt_args, func_defs):
    """1 つの呼び出しを，正解の 1 つと照らす．合っていれば None，違えば理由を返す"""
    name, args = call
    if name != gt_name:
        return f"関数名が違う（{name}，正解は {gt_name}）"
    props = (func_defs.get(name, {}).get("parameters", {}) or {}).get("properties", {})
    extra = set(args) - set(props)
    if extra:
        return f"定義にない引数（{', '.join(sorted(extra))}）"
    for p, vals in gt_args.items():
        if p not in args:
            if "" not in vals:
                return f"必須の引数がない（{p}）"
            continue
        if not any(v != "" and value_eq(args[p], v) for v in vals):
            return f"引数の値が違う（{p}={json.dumps(args[p], ensure_ascii=False)[:60]}）"
    return None


def score(problem, calls):
    """calls: [(元の関数名, 引数の dict)]．戻り値は (正誤, 理由)"""
    if problem["category"] == "irrelevance":
        return (len(calls) == 0, "" if not calls else "呼ぶべきでない関数を呼んだ")
    gt = problem["answer"]
    if not calls:
        return False, "関数を呼ばなかった"
    if len(calls) != len(gt):
        return False, f"呼び出しの数が違う（{len(calls)}，正解は {len(gt)}）"
    func_defs = {f["name"]: f for f in problem["functions"]}
    if len(gt) == 1:
        (gname, gargs), = gt[0].items()
        why = check_call(calls[0], gname, gargs, func_defs)
        return (why is None, why or "")
    # parallel 系：順不同で，正解と呼び出しを1対1に対応づける
    remaining = list(range(len(calls)))
    for g in gt:
        (gname, gargs), = g.items()
        hit = next((i for i in remaining if check_call(calls[i], gname, gargs, func_defs) is None), None)
        if hit is None:
            return False, f"{gname} の正しい呼び出しがない"
        remaining.remove(hit)
    return True, ""


# ---------------------------------------------------------------- 実行
def ask(url, model, problem, opt):
    tools, name_map = build_tools(problem["functions"])
    payload = {"model": model, "messages": problem["messages"], "tools": tools, "tool_choice": "auto",
               "temperature": opt["temperature"], "max_tokens": opt["max_tokens"],
               "chat_template_kwargs": {"enable_thinking": opt["think"]}}
    if opt.get("reasoning_effort"):
        payload["reasoning_effort"] = opt["reasoning_effort"]
        payload["chat_template_kwargs"]["reasoning_effort"] = opt["reasoning_effort"]
    t0 = time.perf_counter()
    r = requests.post(url + "/v1/chat/completions", json=payload, timeout=opt["timeout"])
    latency = time.perf_counter() - t0
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    body = r.json()
    msg = body["choices"][0]["message"]
    calls, bad = [], ""
    for c in msg.get("tool_calls") or []:
        fn = c.get("function", {})
        raw = fn.get("arguments", "")
        try:
            args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            bad = "引数が JSON として読めない"
            args = {}
        calls.append((name_map.get(fn.get("name", ""), fn.get("name", "")), args))
    usage = body.get("usage") or {}
    t = body.get("timings") or {}
    completion = usage.get("completion_tokens") or t.get("predicted_n") or 0
    if t.get("predicted_per_second"):
        gen_tps = t["predicted_per_second"]
    else:
        gen_tps = completion / latency if latency > 0 else 0  # 入力処理の時間を含む（控えめな値）
    return {"calls": calls, "parse_error": bad, "content": msg.get("content") or "",
            "finish_reason": body["choices"][0].get("finish_reason"), "latency": latency,
            "prompt_tokens": usage.get("prompt_tokens") or t.get("prompt_n") or 0,
            "completion_tokens": completion, "gen_tps": gen_tps}


def main():
    ap = argparse.ArgumentParser(description="BFCL の問題でツール呼び出しの正確さと速度を測る")
    ap.add_argument("--url", action="append", help="llama-server などの URL（複数指定で振り分け．既定 http://127.0.0.1:8080）")
    ap.add_argument("--label", default="")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--limit", type=int, default=50, help="カテゴリごとの問題数（0 で全問）")
    ap.add_argument("--seed", type=int, default=0, help="問題を選ぶ乱数の種（モデル間で同じにする）")
    ap.add_argument("--parallel", type=int, default=1, help="同時に投げる数")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--think", action="store_true", help="推論（thinking）を有効にする")
    ap.add_argument("--reasoning-effort", help="推論の深さ（gpt-oss は low/medium/high，Inkling 2 は none〜max など）")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--data-dir", default=os.path.join(HERE, "bfcl_data"))
    ap.add_argument("--csv", default="tool_bench_results.csv")
    ap.add_argument("--verbose", action="store_true", help="不正解の問題の詳細を出す")
    a = ap.parse_args()

    ensure_data(a.data_dir)
    cats = [c.strip() for c in a.categories.split(",") if c.strip()]
    for c in cats:
        if c not in CATEGORIES:
            sys.exit(f"不明なカテゴリ: {c}（使えるのは {', '.join(CATEGORIES)}）")
    problems = load_problems(a.data_dir, cats, a.limit, a.seed)
    urls = [u.rstrip("/") for u in (a.url or ["http://127.0.0.1:8080"])]
    for u in urls:
        try:
            requests.get(u + "/health", timeout=10).raise_for_status()
        except Exception as ex:
            sys.exit(f"{u} に接続できません: {ex}")
    try:
        model = requests.get(urls[0] + "/v1/models", timeout=10).json()["data"][0]["id"]
    except Exception:
        model = "unknown"
    opt = {"temperature": a.temperature, "max_tokens": a.max_tokens, "think": a.think,
           "reasoning_effort": a.reasoning_effort, "timeout": a.timeout}
    print(f"model: {model}  urls: {', '.join(urls)}  問題数: {len(problems)}（{', '.join(cats)}）  parallel: {a.parallel}"
          f"  temperature: {a.temperature}  think: {a.think}")

    # ウォームアップ（結果は捨てる）
    try:
        ask(urls[0], model, problems[0], opt)
    except Exception as ex:
        sys.exit(f"ウォームアップに失敗しました: {ex}（llama-server に --jinja を付けていますか）")

    rows, lock = [], threading.Lock()
    done = [0]

    def run(i_p):
        i, p = i_p
        url = urls[i % len(urls)]
        row = {"datetime": dt.datetime.now().isoformat(timespec="seconds"), "label": a.label, "model": model,
               "url": url, "parallel": a.parallel, "category": p["category"], "id": p["id"]}
        try:
            res = ask(url, model, p, opt)
            ok, why = score(p, res["calls"])
            if res["parse_error"]:
                ok, why = False, res["parse_error"]
            elif not res["calls"] and p["category"] != "irrelevance":
                if FORMAT_PAT.search(res["content"]):
                    why = "tool_calls を使わず本文に書いた（形式の誤り）"
                elif res["content"].strip():
                    why = "関数を呼ばず本文で答えた"
            row.update(ok=ok, error=why, n_calls=len(res["calls"]), latency_s=round(res["latency"], 3),
                       prompt_tokens=res["prompt_tokens"], completion_tokens=res["completion_tokens"],
                       gen_tps=round(res["gen_tps"], 2), finish_reason=res["finish_reason"],
                       calls=json.dumps(res["calls"], ensure_ascii=False)[:2000], content=res["content"][:500])
        except Exception as ex:
            row.update(ok=False, error=f"通信エラー: {ex}"[:200], n_calls=0, latency_s="", prompt_tokens="",
                       completion_tokens="", gen_tps="", finish_reason="", calls="", content="")
        with lock:
            rows.append(row)
            done[0] += 1
            if a.verbose and not row["ok"]:
                print(f"  × {p['id']}: {row['error']}  calls={row['calls'][:200]}")
            if done[0] % 25 == 0 or done[0] == len(problems):
                acc = sum(1 for r in rows if r["ok"]) / len(rows)
                print(f"  {done[0]}/{len(problems)} 問  正答率 {100 * acc:.1f}%", flush=True)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(run, enumerate(problems)))
    total = time.time() - t0

    print("\n===== 正確さ（カテゴリごとの正答率）")
    accs = []
    for c in cats:
        rs = [r for r in rows if r["category"] == c]
        acc = sum(1 for r in rs if r["ok"]) / len(rs)
        accs.append(acc)
        errs = {}
        for r in rs:
            if not r["ok"]:
                k = re.sub(r"（.*", "", r["error"])
                errs[k] = errs.get(k, 0) + 1
        top = "、".join(f"{k} {v}" for k, v in sorted(errs.items(), key=lambda x: -x[1])[:3])
        print(f"  {c:18s} {100 * acc:5.1f}%（{len(rs)} 問）" + (f"  誤り: {top}" if top else ""))
    print(f"  {'平均':18s} {100 * statistics.mean(accs):5.1f}%（カテゴリの単純平均．BFCL の非 live 全体の算出に近い）")
    fmt_err = sum(1 for r in rows if "形式の誤り" in r["error"] or "JSON" in r["error"])
    self_ans = sum(1 for r in rows if "本文で答えた" in r["error"])
    print(f"  形式の誤り（呼び出しを本文に書いた・引数が JSON でない）: {fmt_err} 問，関数を呼ばず本文で答えた: {self_ans} 問")

    lat = [r["latency_s"] for r in rows if r["latency_s"] != ""]
    tps = [r["gen_tps"] for r in rows if r["gen_tps"] not in ("", 0) and r["completion_tokens"] and r["completion_tokens"] > 5]
    print("\n===== 速度")
    if lat:
        lat_sorted = sorted(lat)
        print(f"  応答時間: 中央値 {statistics.median(lat):.2f} 秒，95% 点 {lat_sorted[int(0.95 * (len(lat) - 1))]:.2f} 秒，最大 {max(lat):.2f} 秒")
    if tps:
        print(f"  生成速度: 中央値 {statistics.median(tps):.1f} tok/s，最小 {min(tps):.1f} tok/s")
    print(f"  全体: {len(rows)} 問を {total:.0f} 秒（{len(rows) / total:.2f} 問/秒）")

    save_csv(a.csv, rows)
    print(f"\nsaved: {a.csv}（{len(rows)} 行追記）")


if __name__ == "__main__":
    main()
