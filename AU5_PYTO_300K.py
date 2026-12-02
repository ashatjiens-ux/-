#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AU5 API68 live recommender and optional local-history trainer for Pyto.

Live mode uses the Python standard library. Local 300K walk-forward training
requires at least 10,000 valid records and NumPy. Set PYTO_ACTION or use CLI flags.
"""
from __future__ import annotations
import csv, json, os, sqlite3, sys, math, hashlib, argparse
from pathlib import Path
from collections import deque, Counter
from datetime import datetime
try:
    import numpy as np
except Exception:
    np = None

APP_NAME = "AU5_300K"
DEFAULT_DIR = Path(__file__).resolve().parent
PYTO_ACTION = "live"  # live / train / predict / settle
PYTO_SETTLE_ISSUE = ""
PYTO_SETTLE_CODE = ""
DB_NAME = "au5_300k_history.sqlite3"
REPORT_NAME = "au5_300k_learning_report.json"

# Source priority: API68 verified > recent CSV > full historical TXT.
SOURCE_FILES = [
    ("api68_verified_history_through_51373085.csv", "api68_verified"),
    ("au_lucky5_30days.csv", "recent_csv"),
    ("australia5_history_all.txt", "full_history_txt"),
]


def _valid_code(code: str) -> bool:
    return len(code) == 5 and code.isdigit()


def load_sources(base: Path):
    by_issue = {}
    source_counts = Counter()
    invalid = []
    conflicts = []
    priorities = {"full_history_txt": 1, "recent_csv": 2, "api68_verified": 3}

    for filename, source in SOURCE_FILES:
        path = base / filename
        if not path.exists():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if filename.endswith(".txt"):
            with path.open("r", encoding="utf-8-sig", errors="replace") as f:
                for line_no, line in enumerate(f, 1):
                    parts = line.strip().split()
                    if len(parts) < 3:
                        if line.strip(): invalid.append((filename, line_no, "bad_columns"))
                        continue
                    issue, code, draw_time = parts[0], parts[1], " ".join(parts[2:])
                    _add_row(by_issue, source_counts, invalid, conflicts, filename,
                             line_no, issue, code, draw_time, source, priorities)
        else:
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for line_no, row in enumerate(reader, 2):
                    issue = row.get("issue") or row.get("期号") or ""
                    code = row.get("code") or row.get("号码") or ""
                    draw_time = row.get("draw_time") or row.get("开奖时间") or ""
                    _add_row(by_issue, source_counts, invalid, conflicts, filename,
                             line_no, issue, code, draw_time, source, priorities)
        source_counts[source + "_sha256"] = digest

    rows = [by_issue[k] for k in sorted(by_issue)]
    return rows, source_counts, invalid, conflicts


def _add_row(by_issue, source_counts, invalid, conflicts, filename, line_no,
             issue, code, draw_time, source, priorities):
    issue = str(issue).strip()
    code = str(code).strip().replace(",", "").replace(" ", "")
    draw_time = str(draw_time).strip()
    if not issue.isdigit() or not _valid_code(code):
        invalid.append((filename, line_no, "invalid_issue_or_five_digit_code"))
        return
    rec = {"issue": int(issue), "code": code, "draw_time": draw_time, "source": source}
    source_counts[source] += 1
    old = by_issue.get(rec["issue"])
    if old is None:
        by_issue[rec["issue"]] = rec
    else:
        if old["code"] != code:
            # One consolidated conflict entry per issue, even if several files
            # repeat the same disagreement during source loading.
            existing_conflict = next((x for x in conflicts if x.get("issue") == rec["issue"]), None)
            if existing_conflict is None:
                conflicts.append({"issue": rec["issue"], "old_code": old["code"],
                                  "new_code": code, "old_source": old["source"],
                                  "new_source": source, "resolution": "source_priority"})
            else:
                existing_conflict["new_code"] = code
                existing_conflict["new_source"] = source
        if priorities[source] > priorities[old["source"]]:
            rec["draw_time"] = draw_time or old.get("draw_time", "")
            by_issue[rec["issue"]] = rec
        elif not old.get("draw_time") and draw_time:
            old["draw_time"] = draw_time


def create_database(db_path: Path, rows, source_counts, invalid, conflicts, rebuild=False):
    if rebuild and db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.executescript("""
    PRAGMA journal_mode=WAL;
    PRAGMA synchronous=NORMAL;
    CREATE TABLE IF NOT EXISTS draws(
      issue INTEGER PRIMARY KEY, draw_time TEXT, code TEXT NOT NULL,
      d0 INTEGER NOT NULL, d1 INTEGER NOT NULL, d2 INTEGER NOT NULL,
      d3 INTEGER NOT NULL, d4 INTEGER NOT NULL, source TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS predictions(
      prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
      anchor_issue INTEGER NOT NULL, target_issue INTEGER,
      created_at TEXT NOT NULL, model_version TEXT NOT NULL,
      payload_json TEXT NOT NULL, settled INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS feedback(
      issue INTEGER NOT NULL, position INTEGER NOT NULL, actual_digit INTEGER NOT NULL,
      hit INTEGER NOT NULL, miss_streak INTEGER NOT NULL, model_version TEXT NOT NULL,
      PRIMARY KEY(issue, position)
    );
    CREATE TABLE IF NOT EXISTS model_runs(
      run_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
      dataset_rows INTEGER NOT NULL, train_end_issue INTEGER, validation_end_issue INTEGER,
      test_start_issue INTEGER, test_end_issue INTEGER, report_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_draws_time ON draws(draw_time);
    CREATE INDEX IF NOT EXISTS idx_predictions_anchor ON predictions(anchor_issue);
    """)
    priorities = {"full_history_txt": 1, "recent_csv": 2, "api68_verified": 3, "manual": 4}
    for r in rows:
        existing = cur.execute("SELECT code, source FROM draws WHERE issue=?", (r["issue"],)).fetchone()
        if existing is None:
            cur.execute("INSERT INTO draws VALUES(?,?,?,?,?,?,?,?,?)",
                        (r["issue"], r["draw_time"], r["code"], *[int(x) for x in r["code"]], r["source"]))
        elif existing[0] != r["code"]:
            conflict = {"issue": r["issue"], "old_code": existing[0], "new_code": r["code"],
                        "old_source": existing[1], "new_source": r["source"]}
            if not any(x.get("issue") == r["issue"] for x in conflicts):
                conflicts.append(conflict)
        elif priorities.get(r["source"], 0) > priorities.get(existing[1], 0):
            old_time = cur.execute("SELECT draw_time FROM draws WHERE issue=?", (r["issue"],)).fetchone()[0]
            cur.execute("UPDATE draws SET draw_time=?, source=? WHERE issue=?",
                        (r["draw_time"] or old_time or "", r["source"], r["issue"]))
        elif r.get("draw_time"):
            old_time = cur.execute("SELECT draw_time FROM draws WHERE issue=?", (r["issue"],)).fetchone()[0]
            if not old_time:
                cur.execute("UPDATE draws SET draw_time=? WHERE issue=?", (r["draw_time"], r["issue"]))
    con.commit()
    # Integrity and chronology audit.
    db_rows = cur.execute("SELECT issue, draw_time, code FROM draws ORDER BY issue").fetchall()
    gaps = []
    for prev, currow in zip(db_rows, db_rows[1:]):
        delta = currow[0] - prev[0]
        if delta > 1:
            gaps.append({"previous_issue": prev[0], "next_issue": currow[0],
                         "missing_issue_numbers": delta - 1,
                         "previous_time": prev[1], "next_time": currow[1]})
    audit = {
        "unique_rows": len(db_rows),
        "first_issue": db_rows[0][0] if db_rows else None,
        "last_issue": db_rows[-1][0] if db_rows else None,
        "first_time": db_rows[0][1] if db_rows else None,
        "last_time": db_rows[-1][1] if db_rows else None,
        "source_counts": dict(source_counts),
        "invalid_rows": len(invalid),
        "conflicting_duplicate_issues": conflicts,
        "issue_gaps": gaps,
        "integrity_check": cur.execute("PRAGMA integrity_check").fetchone()[0],
    }
    con.close()
    return audit


def _normalise(counts, alpha=1.0):
    total = float(sum(counts)) + alpha * 10.0
    return [(float(x) + alpha) / total for x in counts]


def _project_simplex(v):
    # Euclidean projection onto nonnegative weights summing to one.
    u = sorted(v, reverse=True)
    cssv = 0.0
    rho = 0
    for i, x in enumerate(u, 1):
        cssv += x
        if x - (cssv - 1.0) / i > 0:
            rho = i
    theta = (sum(u[:rho]) - 1.0) / rho if rho else 0.0
    return [max(0.0, x - theta) for x in v]


def fit_weights(val_actual_probs, iterations=250, eta=0.035):
    # Input: rows x models, probabilities assigned to the observed digit.
    if np is None:
        m = len(val_actual_probs[0]); w = [1.0 / m] * m; n = len(val_actual_probs)
        for _ in range(80):
            grad = [0.0] * m
            for row in val_actual_probs:
                p = max(1e-12, sum(w[j] * row[j] for j in range(m)))
                for j in range(m): grad[j] -= row[j] / p / n
            w = _project_simplex([w[j] - eta * grad[j] for j in range(m)])
        return w
    a = np.asarray(val_actual_probs, dtype=np.float64)
    m = a.shape[1]
    w = np.full(m, 1.0 / m, dtype=np.float64)
    for _ in range(iterations):
        mix = np.maximum(a @ w, 1e-12)
        grad = -np.mean(a / mix[:, None], axis=0)
        w = np.asarray(_project_simplex((w - eta * grad).tolist()), dtype=np.float64)
    return w.tolist()


def run_walkforward(rows, report_path: Path):
    n = len(rows)
    if n < 10000:
        raise ValueError("至少需要10000期有效历史记录才能执行初始滚动训练")
    if np is None:
        raise RuntimeError("缺少NumPy依赖。请先在Pyto的Package管理器中安装numpy，然后重新运行。")
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    test_start = val_end
    model_names = ["freq100", "freq500", "freq2000", "global_freq", "markov1"]
    val_n = val_end - train_end
    test_n = n - test_start
    val_actual = np.empty((val_n, 5, 5), dtype=np.float32)
    test_probs = np.empty((test_n, 5, 5, 10), dtype=np.float32)
    test_actual = np.empty((test_n, 5), dtype=np.int8)
    test_issues = np.empty(test_n, dtype=np.int64)

    windows = (100, 500, 2000)
    qs = {w: deque() for w in windows}
    wc = {w: [[0] * 10 for _ in range(5)] for w in windows}
    global_counts = [[0] * 10 for _ in range(5)]
    transitions = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    prev_digits = None
    prev_issue = None
    vi = ti = 0

    for idx, row in enumerate(rows):
        issue, code = row["issue"], row["code"]
        actual = [int(x) for x in code]
        if idx >= train_end:
            probs_by_pos = []
            for pos in range(5):
                p100 = _normalise(wc[100][pos])
                p500 = _normalise(wc[500][pos])
                p2000 = _normalise(wc[2000][pos])
                pg = _normalise(global_counts[pos])
                if prev_digits is not None and prev_issue is not None and issue - prev_issue == 1:
                    tr = transitions[pos][prev_digits[pos]]
                    denom = sum(tr) + 3.0
                    pm = [(tr[d] + 3.0 * p500[d]) / denom for d in range(10)]
                else:
                    pm = p500
                probs_by_pos.append([p100, p500, p2000, pg, pm])
            if idx < val_end:
                for pos in range(5):
                    val_actual[vi, pos, :] = [m[actual[pos]] for m in probs_by_pos[pos]]
                vi += 1
            else:
                test_probs[ti, :, :, :] = np.asarray(probs_by_pos, dtype=np.float32)
                test_actual[ti, :] = actual
                test_issues[ti] = issue
                ti += 1

        # Update memory only after the current draw's prediction has been recorded.
        if prev_digits is not None and prev_issue is not None and issue - prev_issue == 1:
            for pos in range(5): transitions[pos][prev_digits[pos]][actual[pos]] += 1
        for pos, digit in enumerate(actual): global_counts[pos][digit] += 1
        for w in windows:
            q = qs[w]; c = wc[w]
            q.append(actual)
            for pos, digit in enumerate(actual): c[pos][digit] += 1
            if len(q) > w:
                old = q.popleft()
                for pos, digit in enumerate(old): c[pos][digit] -= 1
        prev_digits, prev_issue = actual, issue

    weights = [fit_weights(val_actual[:, pos, :]) for pos in range(5)]
    weights_np = np.asarray(weights, dtype=np.float64)
    # Freeze validation-fitted weights; evaluate the final chronological holdout.
    mix = np.einsum('pm,tpmd->tpd', weights_np, test_probs.astype(np.float64))
    mix /= np.maximum(mix.sum(axis=2, keepdims=True), 1e-15)
    baseline = test_probs[:, :, 0, :].astype(np.float64)
    baseline /= np.maximum(baseline.sum(axis=2, keepdims=True), 1e-15)
    actual_idx = test_actual[:, :, None]
    mix_order = np.argsort(-mix, axis=2)
    base_order = np.argsort(-baseline, axis=2)
    totals, baseline_totals = {}, {}
    for k in (1, 3, 4, 5, 6):
        totals[k] = int(np.any(mix_order[:, :, :k] == actual_idx, axis=2).sum())
        baseline_totals[k] = int(np.any(base_order[:, :, :k] == actual_idx, axis=2).sum())
    rows_idx = np.arange(test_n)[:, None]
    pos_idx = np.arange(5)[None, :]
    chosen_p = np.maximum(mix[rows_idx, pos_idx, test_actual], 1e-15)
    baseline_chosen_p = np.maximum(baseline[rows_idx, pos_idx, test_actual], 1e-15)
    logloss = float(-np.log(chosen_p).mean())
    baseline_logloss = float(-np.log(baseline_chosen_p).mean())
    onehot = np.zeros_like(mix)
    onehot[rows_idx, pos_idx, test_actual] = 1.0
    brier = float(((mix - onehot) ** 2).sum(axis=2).mean())
    hit5 = np.any(mix_order[:, :, :5] == actual_idx, axis=2)
    max_streaks, misses_by_pos = [], []
    for pos in range(5):
        streak = longest = misses = 0
        for hit in hit5[:, pos].tolist():
            if hit: streak = 0
            else:
                misses += 1; streak += 1; longest = max(longest, streak)
        max_streaks.append(longest); misses_by_pos.append(misses)
    npos = test_n * 5
    result = {
        "system": APP_NAME,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_rows": n,
        "train_rows": train_end,
        "validation_rows": val_n,
        "test_rows": test_n,
        "train_end_issue": rows[train_end - 1]["issue"],
        "validation_end_issue": rows[val_end - 1]["issue"],
        "test_start_issue": int(test_issues[0]),
        "test_end_issue": int(test_issues[-1]),
        "model_names": model_names,
        "validation_weights_by_position": {"万": weights[0], "千": weights[1], "百": weights[2], "十": weights[3], "个": weights[4]},
        "test_metrics": {
            "adaptive_ensemble": {
                "top1": totals[1] / npos, "top3": totals[3] / npos,
                "top4": totals[4] / npos, "top5": totals[5] / npos,
                "top6": totals[6] / npos, "logloss": logloss,
                "brier": brier,
                "longest_consecutive_top5_misses_by_position": max_streaks,
                "top5_misses_by_position": misses_by_pos,
                "top5_hit_rate_by_position": {"万": 1.0 - misses_by_pos[0] / test_n,
                    "千": 1.0 - misses_by_pos[1] / test_n,
                    "百": 1.0 - misses_by_pos[2] / test_n,
                    "十": 1.0 - misses_by_pos[3] / test_n,
                    "个": 1.0 - misses_by_pos[4] / test_n},
            },
            "freq100_reference": {
                "top1": baseline_totals[1] / npos, "top3": baseline_totals[3] / npos,
                "top4": baseline_totals[4] / npos, "top5": baseline_totals[5] / npos,
                "top6": baseline_totals[6] / npos, "logloss": baseline_logloss,
            },
            "random_reference_top5": 0.5,
            "random_reference_top6": 0.6,
        },
        "notes": [
            "所有测试预测均在读取对应目标期开奖号码前生成。",
            "验证段用于拟合模型混合权重；测试段不参与权重选择。",
            "五个位置分别学习和推荐；本次报告只公布汇总指标，不输出预测号码。",
            "本轮为本地历史数据的第一轮基线训练，不保证未来开奖可预测。",
        ],
    }
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result



def load_database_rows(db_path: Path):
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    data = cur.execute("SELECT issue, draw_time, code, source FROM draws ORDER BY issue").fetchall()
    con.close()
    return [{"issue": int(x[0]), "draw_time": x[1] or "", "code": x[2], "source": x[3]} for x in data]


def predict_and_snapshot(db_path: Path, report_path: Path):
    con = sqlite3.connect(str(db_path))
    row = con.execute("SELECT report_json FROM model_runs ORDER BY run_id DESC LIMIT 1").fetchone()
    if not row:
        con.close(); raise RuntimeError("请先运行训练，尚无已验证模型权重。")
    report = json.loads(row[0])
    wmap = report["validation_weights_by_position"]
    pos_names = ["万", "千", "百", "十", "个"]
    weights = [wmap[p] for p in pos_names]
    rows = con.execute("SELECT issue, code FROM draws ORDER BY issue").fetchall()
    if len(rows) < 2001:
        con.close(); raise RuntimeError("历史数据不足2001期。")
    recent = rows[-2000:]
    all_counts = [[0] * 10 for _ in range(5)]
    win_counts = {w: [[0] * 10 for _ in range(5)] for w in (100, 500, 2000)}
    trans = [[[0] * 10 for _ in range(10)] for _ in range(5)]
    for _, code in rows:
        for p, ch in enumerate(code): all_counts[p][int(ch)] += 1
    for w in (100, 500, 2000):
        for _, code in rows[-w:]:
            for p, ch in enumerate(code): win_counts[w][p][int(ch)] += 1
    for (issue_a, code_a), (issue_b, code_b) in zip(rows, rows[1:]):
        if int(issue_b) - int(issue_a) == 1:
            for p in range(5): trans[p][int(code_a[p])][int(code_b[p])] += 1
    anchor_issue, anchor_code = rows[-1]
    distributions = []
    groups = []
    for p in range(5):
        p100 = _normalise(win_counts[100][p]); p500 = _normalise(win_counts[500][p])
        p2000 = _normalise(win_counts[2000][p]); pg = _normalise(all_counts[p])
        tr = trans[p][int(anchor_code[p])]
        if len(rows) > 1 and int(anchor_issue) - int(rows[-2][0]) == 1:
            den = sum(tr) + 3.0
            pm = [(tr[d] + 3.0 * p500[d]) / den for d in range(10)]
        else: pm = p500
        models = [p100, p500, p2000, pg, pm]
        mix = [sum(weights[p][m] * models[m][d] for m in range(5)) for d in range(10)]
        sm = sum(mix); mix = [x / sm for x in mix]
        order = sorted(range(10), key=lambda d: mix[d], reverse=True)
        groups.append("".join(str(d) for d in order[:5]))
        distributions.append(mix)
    payload = {"positions": pos_names, "five_digit_groups": groups,
               "probabilities": distributions, "weight_source": "last_validation_run"}
    created = datetime.now().isoformat(timespec="seconds")
    cur = con.cursor()
    cur.execute("INSERT INTO predictions(anchor_issue,target_issue,created_at,model_version,payload_json,settled) VALUES(?,?,?,?,?,0)",
                (int(anchor_issue), int(anchor_issue) + 1, created, "AU5_300K_v1", json.dumps(payload)))
    pred_id = cur.lastrowid
    con.commit(); con.close()
    print("已保存预测快照 ID:", pred_id, "锚定期号:", anchor_issue, "目标期号:", int(anchor_issue) + 1)
    for name, group in zip(pos_names, groups): print(name + "位五码:", group)
    return pred_id


def settle_draw(db_path: Path, issue: int, code: str, draw_time: str = ""):
    if not _valid_code(code): raise ValueError("开奖号码必须恰好为5位数字，前导零必须保留")
    con = sqlite3.connect(str(db_path)); cur = con.cursor()
    old = cur.execute("SELECT code FROM draws WHERE issue=?", (issue,)).fetchone()
    if old and old[0] != code:
        con.close(); raise ValueError("该期号已存在不同开奖号码，拒绝覆盖历史记录")
    if not old:
        cur.execute("INSERT INTO draws VALUES(?,?,?,?,?,?,?,?,?)",
                    (issue, draw_time or datetime.now().isoformat(timespec="seconds"), code,
                     *[int(x) for x in code], "manual"))
    pred = cur.execute("SELECT prediction_id, payload_json FROM predictions WHERE target_issue=? AND settled=0 ORDER BY prediction_id DESC LIMIT 1", (issue,)).fetchone()
    if not pred:
        con.commit(); con.close(); print("开奖号码已入库；没有找到该期对应的未结算预测快照。")
        return
    pred_id, raw = pred; payload = json.loads(raw); groups = payload["five_digit_groups"]
    pos_names = ["万", "千", "百", "十", "个"]
    for pos in range(5):
        actual = int(code[pos]); hit = int(str(actual) in groups[pos])
        prev = cur.execute("SELECT miss_streak FROM feedback WHERE position=? ORDER BY issue DESC LIMIT 1", (pos,)).fetchone()
        streak = 0 if hit else ((prev[0] if prev else 0) + 1)
        cur.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?,?,?,?)",
                    (issue, pos, actual, hit, streak, "AU5_300K_v1"))
    cur.execute("UPDATE predictions SET settled=1 WHERE prediction_id=?", (pred_id,))
    con.commit(); con.close()
    print("已结算预测快照:", pred_id, "期号:", issue)
    print("各位置命中状态(万千百十个):", [int(str(int(code[p])) in groups[p]) for p in range(5)])


def resolve_data_dir(requested: str = "") -> Path:
    """Choose a database deterministically: configured name first, then newest valid DB."""
    if requested:
        return Path(requested).expanduser()
    candidates = []
    for p in (DEFAULT_DIR, Path.home() / "Documents", Path.cwd()):
        p = p.expanduser()
        if p not in candidates:
            candidates.append(p)

    discovered = []
    for directory_index, directory in enumerate(candidates):
        preferred = directory / DB_NAME
        paths = []
        if preferred.is_file():
            paths.append(preferred)
        try:
            paths.extend(x for x in directory.glob("*.sqlite3")
                         if x.is_file() and x not in paths)
        except OSError:
            pass
        for db in paths:
            try:
                stat = db.stat()
                discovered.append((db.name == DB_NAME, stat.st_mtime_ns,
                                   -directory_index, str(db), db))
            except OSError:
                continue

    # Configured database name wins. Otherwise choose newest; path is a stable tie-breaker.
    discovered.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    for _is_preferred, _mtime, _dir_order, _path_key, db in discovered:
        con = None
        try:
            con = sqlite3.connect(str(db))
            row = con.execute("SELECT COUNT(*) FROM draws").fetchone()
            if row and row[0] >= 10000:
                globals()["DB_NAME"] = db.name
                print("已确定选择历史数据库：", db, "有效期数：", row[0])
                return db.parent
        except (sqlite3.Error, OSError):
            pass
        finally:
            if con is not None:
                con.close()

    for p in candidates:
        if any((p / name).exists() for name, _ in SOURCE_FILES):
            return p
    return DEFAULT_DIR


# ---------------- LIVE API68 MODE ----------------
LIVE_CURRENT_URL = "https://api.api68.com/CQShiCai/getBaseCQShiCai.do?lotCode=10010"
LIVE_HISTORY_URL = "https://api.api68.com/CQShiCai/getBaseCQShiCaiList.do"
LIVE_HISTORY_FILE = "au5_live_history.json"
LIVE_PREDICTIONS_FILE = "au5_live_predictions.jsonl"

def _http_json(url):
    import urllib.request
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 AU5-Pyto-Live/2.0",
        "Accept": "application/json,text/plain,*/*",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    })
    with urllib.request.urlopen(req, timeout=18) as resp:
        raw = resp.read()
        data = json.loads(raw.decode("utf-8-sig"))
        return data, resp.headers.get("Date", ""), len(raw)

def _find_current(obj):
    """Choose the best valid current record; avoid returning a loose nested match."""
    candidates = []
    def walk(node, depth=0):
        if isinstance(node, dict):
            issue = str(node.get("preDrawIssue") or "").strip()
            code = str(node.get("preDrawCode") or "").replace(",", "").replace(" ", "").strip()
            if issue.isdigit() and _valid_code(code):
                score = sum(bool(node.get(k)) for k in
                            ("drawIssue", "drawTime", "preDrawTime", "serverTime", "lotName"))
                candidates.append((score, -depth, node))
            for key in ("result", "data", "list", "rows", "records", "current", "lottery"):
                child = node.get(key)
                if isinstance(child, (dict, list)): walk(child, depth + 1)
        elif isinstance(node, list):
            for child in node:
                if isinstance(child, (dict, list)): walk(child, depth + 1)
    walk(obj)
    return max(candidates, key=lambda x: (x[0], x[1]))[2] if candidates else None


def _history_records(obj, out):
    """Parse record-like dictionaries only, following known API container keys."""
    containers = {"result", "data", "list", "rows", "records", "history", "drawList", "historyList"}
    if isinstance(obj, dict):
        issue = next((str(obj[k]).strip() for k in
                      ("issue", "drawIssue", "preDrawIssue", "expect", "period", "qihao")
                      if obj.get(k) is not None), "")
        val = next((obj[k] for k in
                    ("code", "drawCode", "preDrawCode", "openCode", "number", "开奖号码")
                    if obj.get(k) is not None), None)
        if isinstance(val, (list, tuple)): val = "".join(str(x) for x in val)
        code = str(val or "").replace(",", "").replace(" ", "").strip()
        if issue.isdigit() and _valid_code(code):
            key = int(issue)
            incoming_time = str(obj.get("drawTime") or obj.get("draw_time") or obj.get("time") or "").strip()
            old = out.get(key, {})
            out[key] = {"issue": key, "code": code,
                        "draw_time": incoming_time or old.get("draw_time", "")}
        for key, child in obj.items():
            if key in containers and isinstance(child, (dict, list)):
                _history_records(child, out)
            elif isinstance(child, list) and child and all(isinstance(x, dict) for x in child):
                if any(any(k in x for k in ("issue", "drawIssue", "preDrawIssue", "expect")) for x in child):
                    _history_records(child, out)
    elif isinstance(obj, list):
        for child in obj:
            if isinstance(child, dict):
                _history_records(child, out)

def _live_score(rows):
    """Score each position using recency, same-position transitions, and whole-draw context."""
    pos_names = ["万", "千", "百", "十", "个"]
    groups, details = [], []
    last_code = rows[-1]["code"]
    for p in range(5):
        counts = [0.0] * 10
        for age, row in enumerate(reversed(rows)):
            counts[int(row["code"][p])] += math.exp(-age / 180.0)
        total = sum(counts) + 10.0
        freq = [(x + 1.0) / total for x in counts]
        same_pos, context = [0.0] * 10, [0.0] * 10
        for i in range(len(rows) - 1):
            a, b = rows[i], rows[i + 1]
            if int(a["issue"]) + 1 != int(b["issue"]):
                continue
            if a["code"][p] == last_code[p]:
                same_pos[int(b["code"][p])] += 1.0
            distance = sum(x != y for x, y in zip(a["code"], last_code))
            if distance == 0:
                context[int(b["code"][p])] += 1.0
            elif distance == 1:
                context[int(b["code"][p])] += 0.25
        st, ct = sum(same_pos), sum(context)
        same_prob = [(same_pos[d] + 3.0 * freq[d]) / (st + 3.0) for d in range(10)] if st else freq
        context_prob = [(context[d] + 5.0 * freq[d]) / (ct + 5.0) for d in range(10)] if ct else freq
        mix = [0.50 * freq[d] + 0.30 * same_prob[d] + 0.20 * context_prob[d] for d in range(10)]
        order = sorted(range(10), key=lambda d: (-mix[d], d))
        groups.append("".join(str(d) for d in order[:5]))
        details.append([round(mix[d], 6) for d in range(10)])
    return pos_names, groups, details


def _live_position_selector(rows, max_tests=300):
    """Rank positions by strict walk-forward Top-5 hit rates."""
    names = ["万", "千", "百", "十", "个"]
    if len(rows) < 30:
        return {"tests": 0, "selected_position": None, "ranking": [],
                "has_verified_edge": False, "note": "连续历史不足30期，暂不选择位置。"}
    first = max(20, len(rows) - max_tests)
    hits, tests = [0] * 5, 0
    for target_idx in range(first, len(rows)):
        _, groups, _ = _live_score(rows[:target_idx])
        actual = rows[target_idx]["code"]
        for p in range(5):
            hits[p] += int(actual[p] in groups[p])
        tests += 1
    ranked = []
    for p, name in enumerate(names):
        rate = hits[p] / tests
        z = 1.96
        den = 1.0 + z*z/tests
        center = rate + z*z/(2.0*tests)
        margin = z * math.sqrt((rate*(1.0-rate) + z*z/(4.0*tests))/tests)
        lower = (center-margin)/den
        ranked.append({"position": name, "hits": hits[p], "tests": tests,
                       "top5_hit_rate": rate, "wilson95_lower": lower})
    ranked.sort(key=lambda x: (x["wilson95_lower"], x["top5_hit_rate"]), reverse=True)
    best = ranked[0]
    edge = bool(tests >= 100 and best["wilson95_lower"] > 0.5)
    return {"tests": tests, "selected_position": best["position"],
            "selected_top5_hit_rate": best["top5_hit_rate"],
            "selected_wilson95_lower": best["wilson95_lower"],
            "ranking": ranked, "has_verified_edge": edge,
            "random_top5_reference": 0.5,
            "method": "strict chronological walk-forward; target excluded",
            "note": ("95%置信下界高于50%随机基准，但不保证下一轮命中。"
                     if edge else "尚无充分证据证明任何位置稳定超过50%随机基准；暂按历史排名选择。")}


def _live_walkforward_audit(rows, max_tests=800):
    """Incremental strict walk-forward audit; avoids rescanning the full prefix per target."""
    if len(rows) < 25:
        return {"tests": 0, "all_five_hits": 0, "all_five_hit_rate": None, "position_top5_hit_rates": []}

    # range(first, len(rows)) must contain no more than max_tests targets.
    first = max(20, len(rows) - max_tests)
    decay = math.exp(-1.0 / 180.0)
    freq_counts = [[0.0] * 10 for _ in range(5)]
    transition_counts = [[[0.0] * 10 for _ in range(10)] for _ in range(5)]
    # previous full five-digit state -> next-draw digit counts by position
    context_counts = {}

    # Build the sufficient statistics for the first target's historical prefix.
    for age, row in enumerate(reversed(rows[:first])):
        factor = math.exp(-age / 180.0)
        for p, ch in enumerate(row["code"]):
            freq_counts[p][int(ch)] += factor
    for a, b in zip(rows[:first], rows[1:first]):
        if int(a["issue"]) + 1 != int(b["issue"]):
            continue
        state = a["code"]
        bucket = context_counts.setdefault(state, [[0.0] * 10 for _ in range(5)])
        for p in range(5):
            prev_digit, next_digit = int(a["code"][p]), int(b["code"][p])
            transition_counts[p][prev_digit][next_digit] += 1.0
            bucket[p][next_digit] += 1.0

    tests, all_five, pos_hits = 0, 0, [0] * 5
    miss_streak = max_miss_streak = 0

    for target_idx in range(first, len(rows)):
        anchor = rows[target_idx - 1]
        last_code = anchor["code"]
        groups = []
        for p in range(5):
            counts = freq_counts[p]
            total = sum(counts) + 10.0
            freq = [(x + 1.0) / total for x in counts]

            same = transition_counts[p][int(last_code[p])]
            same_total = sum(same)
            same_prob = ([(same[d] + 3.0 * freq[d]) / (same_total + 3.0)
                          for d in range(10)] if same_total else freq)

            context = [0.0] * 10
            exact = context_counts.get(last_code)
            if exact:
                for d in range(10): context[d] += exact[p][d]
            for q in range(5):
                for digit in "0123456789":
                    if digit == last_code[q]:
                        continue
                    neighbor = last_code[:q] + digit + last_code[q + 1:]
                    bucket = context_counts.get(neighbor)
                    if bucket:
                        for d in range(10): context[d] += 0.25 * bucket[p][d]
            context_total = sum(context)
            context_prob = ([(context[d] + 5.0 * freq[d]) / (context_total + 5.0)
                             for d in range(10)] if context_total else freq)
            mix = [0.50 * freq[d] + 0.30 * same_prob[d] + 0.20 * context_prob[d]
                   for d in range(10)]
            order = sorted(range(10), key=lambda d: (-mix[d], d))
            groups.append("".join(str(d) for d in order[:5]))

        actual = rows[target_idx]["code"]
        hits = [actual[p] in groups[p] for p in range(5)]
        tests += 1
        joint_hit = all(hits)
        all_five += int(joint_hit)
        if joint_hit:
            miss_streak = 0
        else:
            miss_streak += 1
            max_miss_streak = max(max_miss_streak, miss_streak)
        for p, hit in enumerate(hits):
            pos_hits[p] += int(hit)

        # Reveal the target only after scoring it, then incrementally update state.
        if int(anchor["issue"]) + 1 == int(rows[target_idx]["issue"]):
            bucket = context_counts.setdefault(last_code, [[0.0] * 10 for _ in range(5)])
            for p in range(5):
                prev_digit, next_digit = int(last_code[p]), int(actual[p])
                transition_counts[p][prev_digit][next_digit] += 1.0
                bucket[p][next_digit] += 1.0
        for p, ch in enumerate(actual):
            counts = freq_counts[p]
            for d in range(10):
                counts[d] *= decay
            counts[int(ch)] += 1.0

    return {"tests": tests, "all_five_hits": all_five,
            "all_five_hit_rate": all_five / tests if tests else None,
            "position_top5_hit_rates": [x / tests for x in pos_hits] if tests else [],
            "longest_consecutive_no_joint_hit": max_miss_streak,
            "random_independent_joint_reference": 0.03125,
            "method": "incremental chronological walk-forward; target excluded until scored"}


def live_api68_run(base):
    from urllib.parse import urlencode
    from datetime import timedelta
    print("AU5 实时推荐模式：正在连接 API68……")
    current, http_date, size = _http_json(LIVE_CURRENT_URL)
    if current.get("errorCode") not in (0, "0", None):
        raise RuntimeError("API68当前开奖接口返回错误：" + str(current.get("message")))
    data = _find_current(current)
    if not data:
        raise RuntimeError("API68响应中没有 preDrawIssue/preDrawCode，拒绝使用不完整数据。")
    latest_issue = str(data["preDrawIssue"]).strip()
    latest_code = str(data["preDrawCode"]).replace(",", "").replace(" ", "").strip()
    latest_time = str(data.get("preDrawTime") or "")
    if not latest_issue.isdigit() or len(latest_code) != 5 or not latest_code.isdigit():
        raise RuntimeError("API68最新已开奖记录格式无效，已停止推荐。")
    # Do not compare a timezone-less API timestamp with the phone's local clock.
    # Such a comparison can falsely fail across time zones or device clock drift.
    server_time = str(data.get("serverTime") or "")
    if server_time:
        try:
            datetime.strptime(server_time, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            raise RuntimeError("API68 serverTime 格式无效，不生成推荐。")
    history = {}
    hist_path = base / LIVE_HISTORY_FILE
    if hist_path.exists():
        try:
            for r in json.loads(hist_path.read_text(encoding="utf-8")):
                if str(r.get("issue", "")).isdigit() and _valid_code(str(r.get("code", ""))):
                    history[int(r["issue"])] = r
        except Exception:
            print("提示：本地实时缓存无法读取，将重新建立。")
    # Fetch the latest 14 calendar days on every fresh run; local cache retains older rows.
    today = datetime.now().date()
    for offset in range(13, -1, -1):
        day = today - timedelta(days=offset)
        url = LIVE_HISTORY_URL + "?" + urlencode({"lotCode": "10010", "date": day.isoformat()})
        try:
            hist_json, _, _ = _http_json(url)
            _history_records(hist_json, history)
        except Exception as e:
            print("历史接口暂不可用（" + day.isoformat() + "）：" + str(e))
    history[int(latest_issue)] = {"issue": int(latest_issue), "code": latest_code, "draw_time": latest_time}
    rows = [history[k] for k in sorted(history)]
    # Save the full merged cache BEFORE selecting a contiguous calculation suffix.
    hist_path.write_text(json.dumps([history[k] for k in sorted(history)],
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    # Never train across issue gaps; use only the latest contiguous suffix in memory.
    if rows:
        end = len(rows)
        start = end - 1
        while start > 0 and int(rows[start]["issue"]) - int(rows[start-1]["issue"]) == 1:
            start -= 1
        rows = rows[start:]
    if len(rows) < 20:
        raise RuntimeError("实时历史只有 " + str(len(rows)) + " 期连续有效数据（至少需要20期）；已停止输出号码，避免伪造走势。")
    audit = _live_walkforward_audit(rows, max_tests=800)
    selector = _live_position_selector(rows, max_tests=300)
    names, groups, probs = _live_score(rows)
    next_issue_raw = data.get("drawIssue")
    target_issue = int(next_issue_raw) if str(next_issue_raw or "").isdigit() else int(latest_issue) + 1
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "API68 live current + history",
        "server_time": server_time,
        "http_date": http_date,
        "anchor_issue": int(latest_issue),
        "anchor_code": latest_code,
        "anchor_draw_time": latest_time,
        "target_issue": target_issue,
        "continuous_history_rows": len(rows),
        "positions": names,
        "five_digit_groups": groups,
        "probabilities": probs,
        "walkforward_audit": audit,
        "position_selector": selector,
    }
    log = base / LIVE_PREDICTIONS_FILE
    # Idempotency: never append a second snapshot for the same anchor/target pair.
    duplicate = False
    if log.exists():
        with log.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    old = json.loads(line)
                    if (old.get("anchor_issue"), old.get("target_issue")) == (payload["anchor_issue"], payload["target_issue"]):
                        duplicate = True
                        break
                except Exception:
                    continue
    if not duplicate:
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        print("相同期号预测快照已存在，本次不重复追加。")
    print("\n澳洲幸运5｜最新数据驱动的下一期五码推荐")
    print("数据源：API68 | 最新已开奖期号：", latest_issue, "| 开奖号：", latest_code)
    print("开奖时间：", latest_time, "| API服务器时间：", server_time or "未提供")
    print("连续有效历史：", len(rows), "期 | API给出的下一目标期号：", target_issue)
    for name, group in zip(names, groups):
        print(name + "位五码：" + group)
    print("\\n下一轮单位置命中选择器（近", selector["tests"], "期严格样本外）：")
    if selector.get("selected_position"):
        print("本轮暂选位置：", selector["selected_position"], "位")
        print("该位置历史五码命中率：", round(selector["selected_top5_hit_rate"] * 100, 2), "%")
        print("95%置信下界：", round(selector["selected_wilson95_lower"] * 100, 2), "%")
        print("五位置历史排名：", [(x["position"], round(x["top5_hit_rate"] * 100, 2)) for x in selector["ranking"]])
        print("优势检验：", "通过（仍不保证下一轮）" if selector["has_verified_edge"] else "未证明超过随机基准")
        print("说明：", selector["note"])
    print("\n近期开奖严格滚动回测：", audit["tests"], "期")
    if audit["tests"]:
        print("五位置同时命中：", audit["all_five_hits"], "/", audit["tests"], "=", round(audit["all_five_hit_rate"] * 100, 2), "%")
        print("万千百十个各自Top5命中率：", [round(x * 100, 2) for x in audit["position_top5_hit_rates"]], "%")
        print("最长连续五位置未同时命中：", audit["longest_consecutive_no_joint_hit"], "期")
        print("随机独立位置理论联合基准：3.125%")
        if audit["all_five_hit_rate"] <= 0.03125:
            print("审计结论：当前模型未超过理论随机基准，不应视为已验证优势模型。")
        else:
            print("审计提示：高于理论随机基准仍需更长独立样本确认，不能据此保证未来命中。")
    print("说明：加入整组上一期开奖状态的相似转移信息；仅为概率候选，不保证命中。")
    print("本轮记录已保存：", log)
    print("历史缓存：", hist_path)


def main():
    parser = argparse.ArgumentParser(description="AU5 300K local learning system")
    parser.add_argument("--data-dir", default="", help="可选：历史数据库/文件目录；默认自动查找Pyto Documents")
    parser.add_argument("--db", default=DB_NAME, help="SQLite数据库文件名")
    parser.add_argument("--report", default=REPORT_NAME, help="训练报告文件名")
    parser.add_argument("--rebuild", action="store_true", help="明确要求重建数据库（会清除旧预测/反馈）")
    parser.add_argument("--predict", action="store_true", help="用最新模型生成并保存下一期五组五码快照")
    parser.add_argument("--settle", nargs=2, metavar=("ISSUE", "CODE"), help="结算已开奖期号和五位号码")
    # Pyto may append runtime arguments to sys.argv. Ignore unknown arguments
    # and detect only options explicitly supported by this script; otherwise
    # the configured PYTO_ACTION must still run when the user taps Run.
    args, unknown_args = parser.parse_known_args()
    supported_options = {"--data-dir", "--db", "--report", "--rebuild", "--predict", "--settle"}
    cli_requested = any(
        arg.split("=", 1)[0] in supported_options for arg in sys.argv[1:]
    )
    if not cli_requested:
        action = str(PYTO_ACTION).strip().lower()
        if action == "live":
            live_api68_run(resolve_data_dir(args.data_dir))
            return
        elif action == "predict":
            args.predict = True
        elif action == "settle":
            if not PYTO_SETTLE_ISSUE or not PYTO_SETTLE_CODE:
                raise SystemExit("PYTO_ACTION='settle' 时必须填写 PYTO_SETTLE_ISSUE 和 PYTO_SETTLE_CODE。")
            args.settle = [PYTO_SETTLE_ISSUE, PYTO_SETTLE_CODE]
        elif action != "train":
            raise SystemExit("PYTO_ACTION 只能是 live / train / predict / settle。")
    base = resolve_data_dir(args.data_dir)
    db_path = base / args.db
    report_path = base / args.report

    if args.predict:
        predict_and_snapshot(db_path, report_path)
        return
    if args.settle:
        settle_draw(db_path, int(args.settle[0]), args.settle[1])
        rows = load_database_rows(db_path)
        result = run_walkforward(rows, report_path)
        con = sqlite3.connect(str(db_path))
        con.execute("INSERT INTO model_runs(created_at,dataset_rows,train_end_issue,validation_end_issue,test_start_issue,test_end_issue,report_json) VALUES(?,?,?,?,?,?,?)",
                    (datetime.now().isoformat(timespec="seconds"), len(rows), result["train_end_issue"],
                     result["validation_end_issue"], result["test_start_issue"], result["test_end_issue"],
                     json.dumps(result, ensure_ascii=False)))
        con.commit(); con.close()
        print("结算后已完成全历史滚动再训练。")
        return

    rows, source_counts, invalid, conflicts = load_sources(base)
    if not rows and not db_path.exists():
        raise SystemExit("没有找到可用历史数据。请将历史文件放入Documents目录。")
    audit = create_database(db_path, rows, source_counts, invalid, conflicts, rebuild=args.rebuild)
    db_rows = load_database_rows(db_path)
    result = run_walkforward(db_rows, report_path)
    result["data_audit"] = audit
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    con = sqlite3.connect(str(db_path))
    con.execute("INSERT INTO model_runs(created_at,dataset_rows,train_end_issue,validation_end_issue,test_start_issue,test_end_issue,report_json) VALUES(?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), len(db_rows), result["train_end_issue"],
                 result["validation_end_issue"], result["test_start_issue"], result["test_end_issue"],
                 json.dumps(result, ensure_ascii=False)))
    con.commit(); con.close()
    print("AU5本地学习任务完成")
    print("数据库:", db_path)
    print("报告:", report_path)
    print("有效唯一记录:", audit["unique_rows"])
    print("期号范围:", audit["first_issue"], "至", audit["last_issue"])
    print("无效记录:", audit["invalid_rows"], "冲突重复期号:", len(audit["conflicting_duplicate_issues"]))
    print("历史缺口数:", len(audit["issue_gaps"]))
    print("训练/验证/测试:", result["train_rows"], result["validation_rows"], result["test_rows"])
    print("自适应混合Top5:", round(result["test_metrics"]["adaptive_ensemble"]["top5"] * 100, 3), "%")
    print("Freq100参考Top5:", round(result["test_metrics"]["freq100_reference"]["top5"] * 100, 3), "%")
    print("最长连续五码未命中(万千百十个):", result["test_metrics"]["adaptive_ensemble"]["longest_consecutive_top5_misses_by_position"])

if __name__ == "__main__":
    main()