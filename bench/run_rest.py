#!/usr/bin/env python3
"""
残りの検証をまとめて自動で実行する（GPU ごとに独立したサーバーの構成）

plan_rest.json に書いた段階（stage）を上から順に処理する．
  1. Head の llama-server を，その段階のモデルで起動する（RPC は使わない．出力は logs/ に保存）
  2. 読み込みが終わるのを待つ（初回はダウンロードも含む）
  3. 測定（groups）を順に実行する．1つの group の中の測定は同時に実行する
     （Head と Worker は別の GPU なので，同時に測っても互いの速度に影響しない）
  4. Head の llama-server を止め，次の段階へ

Worker の llama-server は自動では起動しない．Inkling 2 Mini（UD-Q4_K_M）のサーバーを立てたままにしておく
（手順書の 4-1）．Worker に届かないとき，または別のモデルが動いているときは，Worker を使う測定だけ飛ばす．

測定の対象（target）:
  head    Head のサーバー（plan の head_url）
  worker  Worker のサーバー（plan の worker_url）
  both    両方（--url を2つ渡す．4人を2つのサーバーに振り分けて測る）

測定済み（結果の CSV に同じ label の行がある）は飛ばすので，途中で止まっても同じコマンドで続きから再開できる．
段階の中の測定がすべて済んでいれば，その段階のサーバーは起動しない．

使い方（Head で，bench ディレクトリから．tmux の中で）:
  python3 run_rest.py --list                    # 段階と測定の一覧（済み／未）
  python3 run_rest.py --dry-run                 # 実行するコマンドを表示するだけ
  python3 run_rest.py                           # 全部（数時間〜半日）
  python3 run_rest.py --only inkling-head       # 一部の段階だけ（カンマ区切り）
  python3 run_rest.py --force --only gemma4-12b # 測定済みでもやり直す

終わったら python3 report.py で結果を見る．実行の記録は logs/run_rest_<日時>.csv．
"""
import argparse
import concurrent.futures
import csv
import datetime as dt
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_all import done_labels, health, last_error, now, placement, stop_server  # noqa: E402

RESULT_CSV = {
    "audit_bench.py": "audit_bench_results.csv",
    "tool_bench.py": "tool_bench_results.csv",
    "multi_turn_bench.py": "multi_turn_bench_results.csv",
    "agent_bench.py": "agent_bench_results.csv",
}
print_lock = threading.Lock()


def say(msg):
    with print_lock:
        print(msg, flush=True)


def served_model(base):
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
            return json.load(r)["data"][0]["id"]
    except Exception:
        return ""


def build_cmd(job, plan):
    urls = {"head": [plan["head_url"]], "worker": [plan["worker_url"]],
            "both": [plan["head_url"], plan["worker_url"]]}[job["target"]]
    logs = sorted(glob.glob(job["logs"])) if job.get("logs") else []
    cmd = [sys.executable, job["script"]] + logs + list(job.get("args", [])) + ["--label", job["label"]]
    for u in urls:
        cmd += ["--url", u]
    return cmd, logs


def run_job(job, plan, stamp, procs):
    """1つの測定を実行する．状態（ok / failed / no_logs）と時間を返す"""
    cmd, logs = build_cmd(job, plan)
    if job.get("logs") and not logs:
        return "no_logs", 0
    tag = f"[{job['label']}]"
    log_path = f"logs/bench_{job['label']}_{stamp}.log"
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        procs.append(p)
        echo = True
        for line in p.stdout:
            lf.write(line)
            if line.startswith("----- 回答"):
                echo = False  # 回答の全文は画面に出さない（ファイルと CSV には残る）
            elif line.startswith("=====") or line.startswith("saved:"):
                echo = True
            if echo:
                say(f"  {tag} {line.rstrip()}")
        rc = p.wait()
    return ("ok" if rc == 0 else f"failed（終了コード {rc}，ログ {log_path}）"), round(time.time() - t0)


def start_head(plan, stage, server_bin, stamp, load_timeout_min):
    base = plan["head_url"]
    host_port = base.split("//", 1)[1]
    host, port = host_port.rsplit(":", 1)
    cmd = [server_bin] + list(stage["head_server"]) + ["--host", host, "--port", port]
    log_path = f"logs/server_rest_{stage['name']}_{stamp}.log"
    say(f"  server: {' '.join(cmd)}")
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    last_note = t0
    while True:
        if proc.poll() is not None:
            return None, f"起動に失敗しました: {last_error(log_path)}（ログ {log_path}）"
        if health(base) == "ok":
            break
        if time.time() - t0 > load_timeout_min * 60:
            stop_server(proc, base)
            return None, f"読み込みが {load_timeout_min:.0f} 分で終わりませんでした（ログ {log_path}）"
        if time.time() - last_note > 300:
            say(f"  [{now()}] 読み込み中…（{(time.time() - t0) / 60:.0f} 分経過）")
            last_note = time.time()
        time.sleep(3)
    say(f"  [{now()}] 起動しました（{time.time() - t0:.0f} 秒）．配置: {placement(log_path) or '不明'}")
    return proc, ""


def main():
    ap = argparse.ArgumentParser(description="残りの検証を自動で実行する（plan_rest.json）")
    ap.add_argument("--plan", default=os.path.join(HERE, "plan_rest.json"))
    ap.add_argument("--only", help="この名前の段階だけ（カンマ区切り）")
    ap.add_argument("--force", action="store_true", help="測定済みでもやり直す")
    ap.add_argument("--list", action="store_true", help="段階と測定の一覧を出すだけ")
    ap.add_argument("--dry-run", action="store_true", help="コマンドを表示するだけで実行しない")
    ap.add_argument("--server-bin", help="llama-server の場所（省略時は models.json の server_bin）")
    ap.add_argument("--load-timeout-min", type=float, default=240, help="読み込み（ダウンロードを含む）を待つ上限（分）")
    ap.add_argument("--cooldown", type=float, default=15, help="サーバーを止めてから次を起動するまでの待ち時間（秒）")
    a = ap.parse_args()

    os.chdir(HERE)
    os.makedirs("logs", exist_ok=True)
    plan = json.load(open(a.plan, encoding="utf-8"))
    cfg = json.load(open("models.json", encoding="utf-8"))
    server_bin = os.path.expanduser(a.server_bin or cfg.get("server_bin", "~/llama.cpp/build/bin/llama-server"))
    stages = plan["stages"]
    if a.only:
        want = {x.strip() for x in a.only.split(",")}
        unknown = want - {s["name"] for s in stages}
        if unknown:
            sys.exit(f"plan にない段階: {', '.join(sorted(unknown))}（使えるのは {', '.join(s['name'] for s in stages)}）")
        stages = [s for s in stages if s["name"] in want]

    def is_done(job):
        return not a.force and job["label"] in done_labels(RESULT_CSV[job["script"]])

    if a.list or a.dry_run:
        for s in stages:
            print(f"\n■ {s['name']}：{s.get('note', '')}")
            if a.dry_run:
                print(f"  server: {server_bin} {' '.join(s['head_server'])}")
            for gi, g in enumerate(s["groups"], 1):
                for j in g:
                    mark = "済" if is_done(j) else "未"
                    par = "（同時）" if len(g) > 1 else ""
                    print(f"  {mark} {gi}{par} {j['label']:42s} → {j['target']}")
                    if a.dry_run and mark == "未":
                        cmd, logs = build_cmd(j, plan)
                        print("       " + " ".join(cmd[:2]) + (f" （ログ {len(logs)} 本）" if logs else "")
                              + " " + " ".join(cmd[2 + len(logs):]))
        return

    if not os.path.exists(server_bin):
        sys.exit(f"llama-server が見つかりません: {server_bin}（--server-bin か models.json の server_bin で指定）")
    if health(plan["head_url"]) != "down":
        sys.exit(f"{plan['head_url']} で既に何かが動いています．先に止めてください（別の llama-server が残っていませんか）")

    # Worker の確認（立てたままのサーバーを使う）
    need_worker = any(j["target"] in ("worker", "both") and not is_done(j) for s in stages for g in s["groups"] for j in g)
    worker_ok = False
    if need_worker:
        if health(plan["worker_url"]) != "ok":
            say(f"! Worker（{plan['worker_url']}）に届きません．Worker を使う測定は飛ばします"
                "（Worker で Inkling 2 Mini のサーバーを立て，Head からの通信を許可してから，もう一度実行すれば続きから測れます）")
        else:
            m = served_model(plan["worker_url"])
            hint = plan.get("worker_model_hint", "")
            if hint and hint.lower() not in m.lower():
                say(f"! Worker で動いているモデルが想定と違います（{m}）．Worker を使う測定は飛ばします")
            else:
                worker_ok = True
                say(f"Worker: {plan['worker_url']} で {m} が動いています")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = f"logs/run_rest_{stamp}.csv"
    summary = []

    def record(stage, job, status, secs=""):
        summary.append({"datetime": dt.datetime.now().isoformat(timespec="seconds"), "stage": stage["name"],
                        "label": job["label"], "target": job["target"], "status": status, "seconds": secs})
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)

    procs = []
    head = None
    try:
        for si, s in enumerate(stages, 1):
            pending = [j for g in s["groups"] for j in g if not is_done(j)]
            say(f"\n===== [{now()}] ({si}/{len(stages)}) {s['name']}：{s.get('note', '')}")
            if not pending:
                say("  すべて測定済みなので飛ばします（やり直すなら --force）")
                continue
            runnable = [j for j in pending if j["target"] == "head" or worker_ok]
            if not runnable:
                for j in pending:
                    record(s, j, "skipped_worker_down")
                continue
            needs_head = any(j["target"] in ("head", "both") for j in runnable)
            if needs_head:
                head, err = start_head(plan, s, server_bin, stamp, a.load_timeout_min)
                if head is None:
                    say(f"  ! {err}．この段階の Head の測定は飛ばします")
            for gi, g in enumerate(s["groups"], 1):
                jobs = []
                for j in g:
                    if is_done(j):
                        continue
                    if j["target"] in ("worker", "both") and not worker_ok:
                        record(s, j, "skipped_worker_down")
                        continue
                    if j["target"] in ("head", "both") and head is None:
                        record(s, j, "skipped_head_failed")
                        continue
                    jobs.append(j)
                if not jobs:
                    continue
                say(f"\n  --- [{now()}] {s['name']} {gi}/{len(s['groups'])}: " + "，".join(j["label"] for j in jobs)
                    + ("（同時に実行）" if len(jobs) > 1 else ""))
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                    futs = {ex.submit(run_job, j, plan, stamp, procs): j for j in jobs}
                    for fu in concurrent.futures.as_completed(futs):
                        j = futs[fu]
                        status, secs = fu.result()
                        say(f"  [{now()}] {j['label']}: {status}（{secs} 秒）")
                        record(s, j, status, secs)
                if head is not None and head.poll() is not None:
                    say(f"  ! Head の llama-server が止まりました．この段階の残りは飛ばします")
                    head = None
            if head is not None:
                stop_server(head, plan["head_url"])
                head = None
                time.sleep(a.cooldown)
    except KeyboardInterrupt:
        say("\n中断します．測定とサーバーを止めています…")
        for p in procs:
            if p.poll() is None:
                p.terminate()
    finally:
        if head is not None:
            stop_server(head, plan["head_url"])

    say(f"\n===== [{now()}] まとめ（{summary_path}）")
    for r in summary:
        say(f"  {r['label']:42s} {r['status']}  {r['seconds']} 秒")
    say("結果は python3 report.py で見られます．")


if __name__ == "__main__":
    main()
