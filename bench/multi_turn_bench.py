#!/usr/bin/env python3
"""
複数手順（マルチターン・マルチステップ）のツール呼び出しを測る（BFCL v4 の multi_turn を使う）

tool_bench.py は「1回の応答で正しく呼べるか」を測る．こちらは，エージェントのように
「ツールを呼ぶ → 結果を見る → 次のツールを呼ぶ」を繰り返して，ユーザーの依頼を何ターンも
こなせるかを測る．BFCL（Berkeley Function Calling Leaderboard）の multi_turn の問題と，
BFCL が用意した擬似的な実行環境（ファイルシステム，チケット管理，旅行予約，株取引，車両操作，
SNS 投稿，メッセージ，計算）をそのまま使う．

1問の流れ:
  - 1問は 3〜5 ターン（平均 3.7）．各ターンでユーザーの依頼が1つ届く
    （例：「document の final_report.pdf を temp に移して」→「その中から budget analysis を grep して」→ …）
  - モデルは tool_calls を返し，こちらが擬似環境で実行して結果を返す．tool_calls を返さなくなったら
    そのターンは終わり（1ターン 20 手まで．超えたら打ち切り＝不正解．BFCL と同じ）

採点（BFCL の multi_turn と同じ考え方．順番や余分な呼び出しには寛容で，結果で判定する）:
  - 各ターンの終わりに，模範解答の呼び出しを別の環境で実行し，2つの環境の状態（ファイルの中身，
    予約，残高など）が一致するか（状態の一致）
  - 模範解答の呼び出しの実行結果が，モデルの呼び出しの実行結果にすべて含まれるか（結果の包含）
  - 模範解答があるターンで，モデルが1回も呼ばなかったら不正解
  - 全ターンを通過したら正解

カテゴリ（BFCL v4）:
  base          基本（既定）
  miss_param    途中で必要な情報が欠けたターンがある（聞き返すべき．無理に呼んでも次のターンの状態で判定）
  miss_func     途中まで必要な関数が渡されない（「関数を追加した」ターンで使う）
  long_context  環境の中身が大きい（長い入力でも見失わないか）

記録（multi_turn_bench_results.csv，1問1回につき1行）:
  category, id, run, ok, fail_turn（失敗したターン），error（理由），turns, steps（モデルを呼んだ回数），
  tool_calls, bad_calls（存在しない関数・引数が JSON でない・引数の誤りで実行できなかった呼び出し），
  wall_s（1問にかかった時間），max_prompt_tokens（最大の入力長），completion_tokens, gen_tps

  --runs 2 以上にすると，pass@k（k 回のうち1回でも正解した問題の割合）と pass^k（k 回とも正解した
  問題の割合．安定して解けるか）も出す．

準備:
  初回は BFCL の公式パッケージ（PyPI の bfcl-eval，版を固定）を取得し，問題・関数の定義・擬似環境の
  ソースだけを bench/bfcl_data/multi_turn/ に取り出す（ハッシュで改ざんを確認する．依存は増やさない）．
  計算の擬似環境（MathAPI）だけ mpmath が要る：pip install mpmath

使い方:
  python3 multi_turn_bench.py --label mt-gemma4-12b                         # base から 50 問
  python3 multi_turn_bench.py --categories base,miss_param --limit 30 --label mt-xxx
  python3 multi_turn_bench.py --runs 3 --temperature 0.7 --label mt-xxx-r3   # 安定性（pass^k）を見る
  python3 multi_turn_bench.py --parallel 4 --url http://127.0.0.1:8080 --url http://172.18.1.57:8081 --label mt4-xxx
  python3 multi_turn_bench.py --limit 2 --verbose                           # やり取りを画面に出す

llama-server は --jinja を付け，1人あたりの文脈長を 24,576 以上にしておくこと
（関数の定義だけで 4,000〜9,000 トークンあり，手数が進むと入力が伸びる）．
やり取りの全文は logs/mt_<label>_<日時>.jsonl に残る．
"""
import argparse
import ast
import concurrent.futures
import copy
import datetime as dt
import hashlib
import importlib
import inspect
import io
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request
import zipfile

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from audit_bench import save_csv  # noqa: E402
from tool_bench import build_tools  # noqa: E402  BFCL の独自の型を JSON Schema に直す処理を共有する

BFCL_PKG = "bfcl-eval"
BFCL_VER = "2026.3.23"
CATEGORIES = ["base", "miss_param", "miss_func", "long_context"]
MAX_STEPS = 20  # 1ターンの手数の上限（BFCL と同じ）
ADD_FUNC_PROMPT = "I have updated some more functions you can choose from. What about now?"  # BFCL と同じ文

CLASS_MODULE = {
    "GorillaFileSystem": "gorilla_file_system", "MathAPI": "math_api", "MessageAPI": "message_api",
    "TwitterAPI": "posting_api", "TicketAPI": "ticket_api", "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking", "VehicleControlAPI": "vehicle_control",
}
STATELESS = {"MathAPI"}
SRC_PREFIX = "bfcl_eval/eval_checker/multi_turn_eval/func_source_code/"
SRC_FILES = sorted(set(CLASS_MODULE.values()) | {"long_context"})


# ---------------------------------------------------------------- データと擬似環境
def ensure_data(data_dir):
    root = os.path.join(data_dir, "multi_turn")
    mark = os.path.join(root, f".ok-{BFCL_VER}")
    if os.path.exists(mark):
        return root
    print(f"BFCL の公式パッケージ（{BFCL_PKG} {BFCL_VER}）から multi_turn の問題と擬似環境を取り出します …")
    meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{BFCL_PKG}/{BFCL_VER}/json", timeout=60))
    whl = next(u for u in meta["urls"] if u["filename"].endswith(".whl"))
    blob = urllib.request.urlopen(whl["url"], timeout=300).read()
    if hashlib.sha256(blob).hexdigest() != whl["digests"]["sha256"]:
        sys.exit("ダウンロードしたパッケージのハッシュが PyPI の値と一致しません．中止します．")
    z = zipfile.ZipFile(io.BytesIO(blob))
    for sub in ("question", "answer", "func_doc", "bfcl_backend"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    for c in CATEGORIES:
        name = f"BFCL_v4_multi_turn_{c}.json"
        open(os.path.join(root, "question", name), "wb").write(z.read(f"bfcl_eval/data/{name}"))
        open(os.path.join(root, "answer", name), "wb").write(z.read(f"bfcl_eval/data/possible_answer/{name}"))
    for mod in CLASS_MODULE.values():
        name = f"{mod}.json"
        open(os.path.join(root, "func_doc", name), "wb").write(z.read(f"bfcl_eval/data/multi_turn_func_doc/{name}"))
    for mod in SRC_FILES:
        src = z.read(f"{SRC_PREFIX}{mod}.py").decode("utf-8")
        # パッケージ全体を入れずに動かすため，擬似環境どうしの import だけを相対 import に書き換える
        src = src.replace("from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.", "from .")
        if "bfcl_eval" in src:
            sys.exit(f"{mod}.py に想定外の依存があります（bfcl_eval）．版を確認してください．")
        open(os.path.join(root, "bfcl_backend", f"{mod}.py"), "w", encoding="utf-8").write(src)
    open(os.path.join(root, "bfcl_backend", "__init__.py"), "w").write("")
    open(os.path.join(root, "LICENSE_NOTE.txt"), "w").write(
        f"{BFCL_PKG} {BFCL_VER}（Apache License 2.0, https://github.com/ShishirPatil/gorilla）から取り出したもの\n")
    open(mark, "w").write(whl["digests"]["sha256"] + "\n")
    return root


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_problems(root, categories, limit, seed):
    probs = []
    for c in categories:
        qs = load_jsonl(os.path.join(root, "question", f"BFCL_v4_multi_turn_{c}.json"))
        ans = {a["id"]: a["ground_truth"] for a in load_jsonl(os.path.join(root, "answer", f"BFCL_v4_multi_turn_{c}.json"))}
        if limit and limit < len(qs):
            qs = random.Random(seed).sample(qs, limit)  # 同じ seed なら，モデルが違っても同じ問題
        for q in qs:
            q["category"] = c
            q["ground_truth"] = ans[q["id"]]
            probs.append(q)
    return probs


def func_docs(root, classes):
    docs = []
    for c in classes:
        docs += load_jsonl(os.path.join(root, "func_doc", f"{CLASS_MODULE[c]}.json"))
    return docs


def new_env(root, entry):
    """問題の初期状態で擬似環境を作る．{クラス名: インスタンス} と {関数名: メソッド} を返す"""
    if root not in sys.path:
        sys.path.insert(0, root)
    inst, methods = {}, {}
    long_ctx = entry["category"] == "long_context"
    for c in entry["involved_classes"]:
        obj = getattr(importlib.import_module(f"bfcl_backend.{CLASS_MODULE[c]}"), c)()
        if c not in STATELESS:
            obj._load_scenario(copy.deepcopy(entry["initial_config"].get(c, {})), long_context=long_ctx)
        inst[c] = obj
        for name, m in inspect.getmembers(obj, predicate=inspect.ismethod):
            if not name.startswith("_"):
                methods[name] = m
    return inst, methods


def to_text(res):
    """実行結果を文字列にする（BFCL と同じ規則．結果の包含の判定に使う）"""
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        try:
            return json.dumps(res)
        except (TypeError, ValueError):
            return str(res)
    return str(res)


def execute(methods, name, args=(), kwargs=None):
    """1つの呼び出しを実行する．(結果の文字列, 実行できたか) を返す"""
    m = methods.get(name)
    if m is None:
        return f"Error during execution: function '{name}' is not available.", False
    try:
        return to_text(m(*args, **(kwargs or {}))), True
    except Exception as ex:  # 引数の誤りなど．BFCL と同じくエラー文をモデルに返す
        return f"Error during execution: {ex}", False


def parse_gt(call):
    """模範解答の文字列（例：mv(source='a', destination='b')）を (関数名, 位置引数, キーワード引数) にする"""
    e = ast.parse(call, mode="eval").body
    return e.func.id, [ast.literal_eval(a) for a in e.args], {k.arg: ast.literal_eval(k.value) for k in e.keywords}


def public_state(obj):
    return {k: v for k, v in vars(obj).items() if not k.startswith("_")}


def state_diff(model_inst, gt_inst):
    for c, g in gt_inst.items():
        gs, ms = public_state(g), public_state(model_inst[c])
        diff = [k for k in gs if ms.get(k) != gs[k]]
        if diff:
            return f"{c}.{','.join(diff)}"
    return ""


def contains_all(model_results, gt_results):
    """模範解答の実行結果が，モデルの実行結果にすべて含まれるか（順不同，重複は数える）"""
    pool = list(model_results)
    missing = []
    for r in gt_results:
        try:
            pool.remove(r)
        except ValueError:
            missing.append(r)
    return missing


# ---------------------------------------------------------------- 1問を解かせる
def post(url, payload, timeout):
    t0 = time.perf_counter()
    r = requests.post(url + "/v1/chat/completions", json=payload, timeout=timeout)
    lat = time.perf_counter() - t0
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json(), lat


def solve(root, url, model, entry, opt, log):
    docs = func_docs(root, entry["involved_classes"])
    held = {}  # miss_func：後のターンで渡す関数
    for turn, names in (entry.get("missed_function") or {}).items():
        held[int(turn)] = [d for d in docs if d["name"] in names]
        docs = [d for d in docs if d["name"] not in names]

    m_inst, m_methods = new_env(root, entry)
    g_inst, g_methods = new_env(root, entry)
    messages = []
    all_model_results = []
    st = {"steps": 0, "tool_calls": 0, "bad_calls": 0, "prompt_max": 0, "completion": 0, "lat": 0.0, "pred_ms": 0.0}
    t_start = time.perf_counter()

    def finish(ok, fail_turn, error):
        return dict(ok=ok, fail_turn=fail_turn, error=error, wall_s=round(time.perf_counter() - t_start, 2), **st)

    for ti, turn_msgs in enumerate(entry["question"]):
        if ti in held:
            docs = docs + held[ti]
            turn_msgs = [{"role": "user", "content": ADD_FUNC_PROMPT}]
        tools, name_map = build_tools(docs)
        messages += [dict(m) for m in turn_msgs]
        log({"turn": ti, "user": turn_msgs})
        turn_calls = 0
        for step in range(MAX_STEPS + 1):
            if step == MAX_STEPS:
                return finish(False, ti, f"手数の上限（1ターン {MAX_STEPS} 手）")
            payload = {"model": model, "messages": messages, "tools": tools, "tool_choice": "auto",
                       "temperature": opt["temperature"], "max_tokens": opt["max_tokens"],
                       "chat_template_kwargs": {"enable_thinking": opt["think"]}}
            if opt.get("reasoning_effort"):
                payload["reasoning_effort"] = opt["reasoning_effort"]
                payload["chat_template_kwargs"]["reasoning_effort"] = opt["reasoning_effort"]
            try:
                body, lat = post(url, payload, opt["timeout"])
            except Exception as ex:
                if "Failed to parse tool call" in str(ex):  # モデルが壊れた JSON を出し，サーバーが読めなかった
                    return finish(False, ti, f"形式の誤り（サーバーがツール呼び出しを読めない）: {ex}"[:200])
                return finish(False, ti, f"通信エラー: {ex}"[:200])
            st["steps"] += 1
            st["lat"] += lat
            usage, tm = body.get("usage") or {}, body.get("timings") or {}
            st["prompt_max"] = max(st["prompt_max"], usage.get("prompt_tokens") or tm.get("prompt_n") or 0)
            st["completion"] += usage.get("completion_tokens") or tm.get("predicted_n") or 0
            st["pred_ms"] += tm.get("predicted_ms") or 0
            msg = body["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            am = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("reasoning_content"):
                am["reasoning_content"] = msg["reasoning_content"]  # 推論を次の手に引き継ぐ（推奨するモデルが多い）
            if calls:
                for k, c in enumerate(calls):
                    c.setdefault("id", f"call_{ti}_{step}_{k}")
                    c.setdefault("type", "function")
                am["tool_calls"] = calls
            messages.append(am)
            log({"turn": ti, "step": step, "content": am["content"][:2000],
                 "reasoning": (msg.get("reasoning_content") or "")[:2000],
                 "tool_calls": [c.get("function") for c in calls]})
            if not calls:
                break  # このターンは終わり
            for c in calls:
                fn = c.get("function") or {}
                name = name_map.get(fn.get("name", ""), fn.get("name", ""))
                raw = fn.get("arguments", "")
                st["tool_calls"] += 1
                turn_calls += 1
                try:
                    args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                except (json.JSONDecodeError, ValueError):
                    res, good = "Error during execution: arguments are not valid JSON.", False
                else:
                    res, good = execute(m_methods, name, kwargs=args)
                if not good:
                    st["bad_calls"] += 1
                all_model_results.append(res)
                messages.append({"role": "tool", "tool_call_id": c["id"], "name": fn.get("name", ""), "content": res})
                log({"turn": ti, "exec": f"{name}({raw if isinstance(raw, str) else json.dumps(raw)})"[:500],
                     "result": res[:1000]})

        # ターンの終わり：模範解答を実行して比べる
        gt_calls = entry["ground_truth"][ti]
        gt_results = []
        for g in gt_calls:
            name, pos, kw = parse_gt(g)
            gt_results.append(execute(g_methods, name, pos, kw)[0])
        if not gt_calls:
            continue  # 呼ばないのが期待されるターン（BFCL と同じく，ここでは判定せず次のターンの状態で判定）
        if turn_calls == 0:
            return finish(False, ti, "呼ぶべきターンで1回も呼ばなかった")
        d = state_diff(m_inst, g_inst)
        if d:
            return finish(False, ti, f"状態が模範解答と違う（{d}）")
        missing = contains_all(all_model_results, gt_results)
        if missing:
            return finish(False, ti, f"模範解答の実行結果が含まれない（{missing[0][:80]}）")
    return finish(True, "", "")


# ---------------------------------------------------------------- 集計
def pass_at(rows, k_all):
    """問題ごとに runs 回の結果をまとめ，pass@k と pass^k を返す"""
    by = {}
    for r in rows:
        by.setdefault((r["category"], r["id"]), []).append(bool(r["ok"]))
    n = len(by)
    at = sum(1 for v in by.values() if any(v)) / n
    hat = sum(1 for v in by.values() if all(v) and len(v) == k_all) / n
    return at, hat, n


def main():
    ap = argparse.ArgumentParser(description="BFCL multi_turn で複数手順のツール呼び出しを測る")
    ap.add_argument("--url", action="append", help="llama-server などの URL（複数指定で振り分け．既定 http://127.0.0.1:8080）")
    ap.add_argument("--label", default="")
    ap.add_argument("--categories", default="base", help=f"カンマ区切り（{', '.join(CATEGORIES)}）")
    ap.add_argument("--limit", type=int, default=50, help="カテゴリごとの問題数（0 で全問．各 200 問）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=int, default=1, help="1問を何回解かせるか（2 以上で pass@k と pass^k を出す）")
    ap.add_argument("--parallel", type=int, default=1, help="同時に解かせる数（4人同時なら 4）")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048, help="1回の生成の上限")
    ap.add_argument("--think", action="store_true", help="推論（thinking）を有効にする")
    ap.add_argument("--reasoning-effort", help="推論の深さ（gpt-oss は low/medium/high，Inkling 2 は none〜max など）")
    ap.add_argument("--timeout", type=int, default=600, help="1回の呼び出しの上限（秒）")
    ap.add_argument("--data-dir", default=os.path.join(HERE, "bfcl_data"))
    ap.add_argument("--csv", default="multi_turn_bench_results.csv")
    ap.add_argument("--verbose", action="store_true", help="やり取りを画面に出す")
    a = ap.parse_args()

    cats = [c.strip() for c in a.categories.split(",") if c.strip()]
    for c in cats:
        if c not in CATEGORIES:
            sys.exit(f"不明なカテゴリ: {c}（使えるのは {', '.join(CATEGORIES)}）")
    root = ensure_data(a.data_dir)
    probs = load_problems(root, cats, a.limit, a.seed)
    if any("MathAPI" in p["involved_classes"] for p in probs):
        try:
            import mpmath  # noqa: F401
        except ImportError:
            sys.exit("計算の擬似環境（MathAPI）に mpmath が要ります：pip install mpmath")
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
    jobs = [(r, p) for r in range(1, a.runs + 1) for p in probs]
    print(f"model: {model}  urls: {', '.join(urls)}  問題: {len(probs)}（{', '.join(cats)}）× {a.runs} 回"
          f"  parallel: {a.parallel}  temperature: {a.temperature}  think: {a.think}")

    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    tr_path = os.path.join(HERE, "logs", f"mt_{a.label or 'nolabel'}_{stamp}.jsonl")
    tr_file = open(tr_path, "a", encoding="utf-8")
    rows, lock, done = [], threading.Lock(), [0]

    def run(i_job):
        i, (run_no, p) = i_job
        url = urls[i % len(urls)]
        buf = []

        def log(ev):
            buf.append(ev)
            if a.verbose:
                print(f"    [{p['id']} r{run_no}] {json.dumps(ev, ensure_ascii=False)[:300]}")

        try:
            res = solve(root, url, model, p, opt, log)
        except Exception as ex:  # 擬似環境の想定外の失敗など
            res = dict(ok=False, fail_turn="", error=f"内部エラー: {type(ex).__name__}: {ex}"[:200], wall_s=0,
                       steps=0, tool_calls=0, bad_calls=0, prompt_max=0, completion=0, lat=0.0, pred_ms=0.0)
        if res["pred_ms"]:
            tps = res["completion"] / (res["pred_ms"] / 1000)
        else:
            tps = res["completion"] / res["lat"] if res["lat"] else 0
        row = {"datetime": dt.datetime.now().isoformat(timespec="seconds"), "label": a.label, "model": model,
               "url": url, "parallel": a.parallel, "temperature": a.temperature, "category": p["category"],
               "id": p["id"], "run": run_no, "ok": res["ok"], "fail_turn": res["fail_turn"], "error": res["error"],
               "turns": len(p["question"]), "steps": res["steps"], "tool_calls": res["tool_calls"],
               "bad_calls": res["bad_calls"], "wall_s": res["wall_s"], "max_prompt_tokens": res["prompt_max"],
               "completion_tokens": res["completion"], "gen_tps": round(tps, 2)}
        with lock:
            rows.append(row)
            tr_file.write(json.dumps({"id": p["id"], "run": run_no, "result": row, "events": buf},
                                     ensure_ascii=False) + "\n")
            tr_file.flush()
            done[0] += 1
            mark = "○" if res["ok"] else "×"
            print(f"  {done[0]}/{len(jobs)} {mark} {p['id']} r{run_no}  手数 {res['steps']}  呼び出し {res['tool_calls']}"
                  f"  {res['wall_s']:.0f} 秒" + (f"  ターン{res['fail_turn']}: {res['error']}" if not res["ok"] else ""),
                  flush=True)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(run, enumerate(jobs)))
    total = time.time() - t0
    tr_file.close()

    print("\n===== 正確さ")
    for c in cats:
        rs = [r for r in rows if r["category"] == c]
        acc = sum(1 for r in rs if r["ok"]) / len(rs)
        errs = {}
        for r in rs:
            if not r["ok"]:
                k = r["error"].split("（")[0].split(":")[0]
                errs[k] = errs.get(k, 0) + 1
        top = "、".join(f"{k} {v}" for k, v in sorted(errs.items(), key=lambda x: -x[1])[:3])
        line = f"  {c:13s} 正答率 {100 * acc:5.1f}%（{len(rs)} 回）"
        if a.runs > 1:
            at, hat, n = pass_at(rs, a.runs)
            line += f"  pass@{a.runs} {100 * at:.1f}%  pass^{a.runs} {100 * hat:.1f}%（{n} 問）"
        print(line + (f"  誤り: {top}" if top else ""))
    print(f"  道具: 1問あたり {statistics.mean(r['tool_calls'] for r in rows):.1f} 回，"
          f"実行できなかった呼び出し {sum(r['bad_calls'] for r in rows)} 回，"
          f"最大の入力長 {max(r['max_prompt_tokens'] for r in rows)} トークン")
    print("\n===== 速度")
    w = [r["wall_s"] for r in rows if r["wall_s"]]
    tps = [r["gen_tps"] for r in rows if r["gen_tps"] and r["completion_tokens"] > 20]
    if w:
        print(f"  1問の時間: 中央値 {statistics.median(w):.0f} 秒，最大 {max(w):.0f} 秒")
    if tps:
        print(f"  生成速度: 中央値 {statistics.median(tps):.1f} tok/s，最小 {min(tps):.1f} tok/s")
    print(f"  全体: {len(rows)} 回を {total:.0f} 秒")
    save_csv(a.csv, rows)
    print(f"\nsaved: {a.csv}（{len(rows)} 行追記）  やり取り: {tr_path}")


if __name__ == "__main__":
    main()
