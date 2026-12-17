"""AXIOM-0-Preview-8B (v125) — 4-Domain Strictly Disjoint 120-Task RLVR Suite (80 Train / 40 Held-Out Eval).

Key lessons learned from v124b applied cleanly:
  1) UNIFIED short-CoT + strict output format across ALL 4 domains:
     <think>2-4 concise lines</think> followed immediately by strict output block:
       - cond_parallel_tool : <tool_calls>[...]</tool_calls>
       - python_swe_exec    : ```python\n...\n```  (both edge-case impl & real buggy-code SWE patch tasks!)
       - cli_rust_ops       : <cmd>...</cmd>       (Python / Rust / Cargo / Git / Linux / Docker CLI tasks!)
       - concise_math_logic : <answer>INT</answer>
     Eliminates v124b's 0-CoT arithmetic/sort collapse on parallel tool calling!
  2) Every single one of the 120 tasks carries a verified `ref_solution` checked by test125.py (zero broken tasks).
  3) Interleaved 4-domain batch ordering so every `grad_accum=4` GRPO update contains 1 task from EACH domain!
"""
from __future__ import annotations

import json
import math
import re
import shlex
from typing import Any, Dict, List, Sequence, Tuple


# =============================================================================
# 1. Deterministic Verifiers with Smooth Partial Rewards (All 4 Domains)
# =============================================================================
def _norm_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip().lower()


def _strip_optional_think(text: str) -> Tuple[str, bool]:
    s = text.strip()
    m = re.match(r"^<think>(.*?)</think>\s*(.*)$", s, re.S)
    if m:
        return m.group(2).strip(), True
    return s, False


def verify_cond_parallel_tools(text: str, expected_calls: List[Tuple[str, Dict[str, Any]]]) -> Tuple[float, bool]:
    body, _has_think = _strip_optional_think(text)
    m = re.search(r"<tool_calls>\s*(\[.*?\])\s*</tool_calls>", body, re.S)
    if not m:
        return (0.10 if "<tool_calls>" in body else 0.0), False
    raw_clean = (m.start() == 0 and m.end() == len(body) and "```" not in body)
    try:
        arr = json.loads(m.group(1))
    except Exception:
        return 0.15, False
    if not isinstance(arr, list):
        return 0.15, False

    def _match(item: Any, req_name: str, req_args: Dict[str, Any]) -> Tuple[bool, bool]:
        if not isinstance(item, dict) or item.get("name") != req_name:
            return False, False
        args = item.get("args", item.get("arguments"))
        if not isinstance(args, dict):
            return False, False
        for k, v in req_args.items():
            if k not in args or _norm_val(args[k]) != _norm_val(v):
                return False, False
        clean_k = (set(args.keys()) == set(req_args.keys())) and ("args" in item) and (set(item.keys()) == {"name", "args"})
        return True, clean_k

    used = set()
    unordered_hits = 0
    clean_hits = 0
    for rn, ra in expected_calls:
        for i, item in enumerate(arr):
            if i in used:
                continue
            ok, ck = _match(item, rn, ra)
            if ok:
                used.add(i)
                unordered_hits += 1
                if ck:
                    clean_hits += 1
                break

    ordered_hits = 0
    ordered_clean = 0
    for i, (rn, ra) in enumerate(expected_calls):
        if i < len(arr):
            ok, ck = _match(arr[i], rn, ra)
            if ok:
                ordered_hits += 1
                if ck:
                    ordered_clean += 1

    n_req = max(1, len(expected_calls))
    exact_struct = (len(arr) == len(expected_calls)) and (ordered_hits == len(expected_calls)) and (ordered_clean == len(expected_calls))
    if exact_struct and raw_clean:
        return 1.0, True
    if exact_struct:
        return 0.90, True

    score = (
        0.10
        + 0.44 * (unordered_hits / n_req)
        + 0.24 * (ordered_hits / n_req)
        + 0.08 * (clean_hits / n_req)
        + (0.06 if raw_clean else 0.0)
        - 0.12 * abs(len(arr) - len(expected_calls))
    )
    return max(0.0, min(0.88, score)), False


def verify_python_exec(text: str, fn_name: str, tests: List[Tuple[Tuple[Any, ...], Any]]) -> Tuple[float, bool]:
    body, _ = _strip_optional_think(text)
    m = re.search(r"```(?:python)?\s*(.*?)```", body, re.S)
    code = m.group(1) if m else body
    clean_wrap = bool(m is not None and m.start() == 0 and m.end() == len(body))
    if f"def {fn_name}" not in code:
        return 0.0, False
    if any(bad in code for bad in ("import ", "subprocess", "open(", "__import__", "eval(", "exec(", "compile(")):
        return 0.0, False
    safe_builtins = {
        "range": range, "len": len, "int": int, "float": float, "str": str, "list": list,
        "dict": dict, "set": set, "frozenset": frozenset, "tuple": tuple, "min": min, "max": max,
        "sum": sum, "abs": abs, "sorted": sorted, "enumerate": enumerate, "zip": zip, "map": map,
        "filter": filter, "bool": bool, "any": any, "all": all, "reversed": reversed,
        "round": round, "chr": chr, "ord": ord, "divmod": divmod, "pow": pow,
        "iter": iter, "next": next, "slice": slice, "hash": hash, "repr": repr, "callable": callable,
        "bin": bin, "oct": oct, "hex": hex, "object": object, "isinstance": isinstance,
        "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
        "KeyError": KeyError, "IndexError": IndexError, "StopIteration": StopIteration,
        "ZeroDivisionError": ZeroDivisionError,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(code, "<rlvr_sandbox>", "exec"), ns, ns)
    except Exception:
        return 0.10, False
    fn = ns.get(fn_name)
    if not callable(fn):
        return 0.10, False
    passed = 0
    for args, expected in tests:
        try:
            got = fn(*args)
            if got == expected and (type(got) is type(expected) or (not isinstance(expected, bool) and not isinstance(got, bool))):
                passed += 1
        except Exception:
            pass
    if passed == len(tests):
        return (1.0 if clean_wrap else 0.92), True
    return 0.15 + 0.70 * (passed / max(1, len(tests))), False


def verify_cli_cmd(
    text: str,
    prefix_tokens: Sequence[str],
    required_groups: Sequence[Sequence[str]],
    forbidden_tokens: Sequence[str] = (),
    ordered_subseq: Sequence[str] = (),
) -> Tuple[float, bool]:
    """Deterministic CLI command verifier supporting flag equivalence (e.g. '--release' or '-r', '--jobs=4' or '--jobs 4')."""
    body, _ = _strip_optional_think(text)
    m = re.search(r"<cmd>\s*(.*?)\s*</cmd>", body, re.S)
    if not m:
        return (0.10 if "<cmd>" in body else 0.0), False
    raw_clean = (m.start() == 0 and m.end() == len(body) and "```" not in body)
    cmd_str = m.group(1).strip()
    if "\n" in cmd_str or not cmd_str:
        return 0.15, False
    try:
        toks = shlex.split(cmd_str)
    except Exception:
        toks = cmd_str.split()
    if not toks:
        return 0.10, False

    # Normalize '--flag=val' into both joined and split forms for robust matching
    norm_joined = " ".join(toks)
    norm_set = set(toks)
    split_toks: List[str] = []
    for t in toks:
        if t.startswith("--") and "=" in t:
            k, v = t.split("=", 1)
            split_toks.extend([k, v])
            norm_set.add(k)
            norm_set.add(v)
        else:
            split_toks.append(t)
    split_joined = " ".join(split_toks)

    prefix_ok = (len(toks) >= len(prefix_tokens)) and all(toks[i] == prefix_tokens[i] for i in range(len(prefix_tokens)))
    matched = 0
    for grp in required_groups:
        ok = False
        for alt in grp:
            if " " in alt:
                if alt in norm_joined or alt in split_joined:
                    ok = True
                    break
            else:
                if alt in norm_set:
                    ok = True
                    break
        if ok:
            matched += 1

    forbid_hit = any((fb in norm_set if " " not in fb else fb in norm_joined) for fb in forbidden_tokens)
    order_ok = True
    if ordered_subseq:
        pos = -1
        for item in ordered_subseq:
            idx = split_joined.find(item, pos + 1)
            if idx < 0:
                order_ok = False
                break
            pos = idx

    n_req = max(1, len(required_groups))
    if prefix_ok and matched == len(required_groups) and not forbid_hit and order_ok:
        return (1.0 if raw_clean else 0.90), True

    score = 0.10 + (0.20 if prefix_ok else 0.0) + 0.55 * (matched / n_req) + (0.05 if order_ok else 0.0)
    if forbid_hit:
        score -= 0.25
    return max(0.0, min(0.85, score)), False


def verify_concise_math(text: str, expected: str) -> Tuple[float, bool]:
    body, _ = _strip_optional_think(text)
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", body, re.S)
    if not m:
        last_line = body.splitlines()[-1] if body else ""
        if re.search(rf"(?<![0-9\-]){re.escape(expected)}(?![0-9])", last_line):
            return 0.35, False
        return 0.0, False
    got = m.group(1).strip().replace(",", "").replace(" ", "")
    exp = expected.strip().replace(",", "").replace(" ", "")
    trailing_clean = (m.end() == len(body))
    if got == exp:
        return (1.0 if trailing_clean else 0.88), True
    if re.fullmatch(r"-?\d+", got):
        return 0.20, False
    return 0.10, False


# =============================================================================
# 2. Domain 1: Conditional + Arithmetic + Sorted Parallel Tool Calling (20 Tr / 10 Ev)
# =============================================================================
TOOL_SYS = (
    "You are a precise parallel tool-calling agent. First think concisely inside <think>...</think> "
    "(2-4 short lines verifying filters, arithmetic, and sort order), then immediately output ONLY "
    '<tool_calls>[{"name": "...", "args": {...}}, ...]</tool_calls> using exact keys "name" and "args", '
    "with NO markdown code fences and NO text after </tool_calls>."
)


def _make_tool_task(tid: str, user: str, expected: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
    payload = json.dumps([{"name": n, "args": a} for n, a in expected], separators=(",", ":"))
    return {
        "id": tid,
        "cat": "cond_parallel_tool",
        "sys": TOOL_SYS,
        "user": user,
        "verifier": lambda s, exp=expected: verify_cond_parallel_tools(s, exp),
        "ref_solution": f"<think>Filter, compute exact args, sort.</think>\n<tool_calls>{payload}</tool_calls>",
    }


def _build_tool_tasks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train = [
        _make_tool_task("tr_tool_01",
            "Servers: srv-c (cpu=88), srv-a (cpu=42), srv-b (cpu=79), srv-d (cpu=95). Call `scale_up(host, target_cpu)` ONLY for cpu >= 80 with target_cpu = cpu - 20. Sort alphabetically by `host`.",
            [("scale_up", {"host": "srv-c", "target_cpu": 68}), ("scale_up", {"host": "srv-d", "target_cpu": 75})]),
        _make_tool_task("tr_tool_02",
            "Invoices: inv_30 (usd=120, paid=false), inv_10 (usd=45, paid=false), inv_20 (usd=200, paid=true), inv_05 (usd=80, paid=false). Call `charge_usd(id, cents)` ONLY for UNPAID invoices with usd >= 50, cents = usd * 100. Sort ascending by `id`.",
            [("charge_usd", {"id": "inv_05", "cents": 8000}), ("charge_usd", {"id": "inv_30", "cents": 12000})]),
        _make_tool_task("tr_tool_03",
            "Files: 'logs/b.log' (mb=600, age=12), 'logs/a.log' (mb=90, age=20), 'logs/c.log' (mb=250, age=5), 'logs/d.log' (mb=400, age=15). Call `archive(path, keep_days)` ONLY for mb >= 200 AND age >= 10, keep_days = age + 30. Sort alphabetically by `path`.",
            [("archive", {"path": "logs/b.log", "keep_days": 42}), ("archive", {"path": "logs/d.log", "keep_days": 45})]),
        _make_tool_task("tr_tool_04",
            "Jobs: j3 (prio=1, retries=2), j1 (prio=3, retries=0), j4 (prio=2, retries=1), j2 (prio=3, retries=4). Call `cancel_job(job_id)` for retries >= 2 and `boost_job(job_id, new_prio)` for retries == 0 with new_prio = prio + 5. Sort ALL calls alphabetically by `job_id`.",
            [("boost_job", {"job_id": "j1", "new_prio": 8}), ("cancel_job", {"job_id": "j2"}), ("cancel_job", {"job_id": "j3"})]),
        _make_tool_task("tr_tool_05",
            "Pods: web-2 (zone='us', restarts=0), api-1 (zone='eu', restarts=5), db-0 (zone='ap', restarts=3), cache-3 (zone='eu', restarts=1). Call `restart_pod(pod, zone, grace_sec)` ONLY for restarts >= 3, grace_sec = restarts * 10. Sort ascending by `grace_sec`.",
            [("restart_pod", {"pod": "db-0", "zone": "ap", "grace_sec": 30}), ("restart_pod", {"pod": "api-1", "zone": "eu", "grace_sec": 50})]),
        _make_tool_task("tr_tool_06",
            "Caches: c-beta (hit_pct=45, mb=512), c-alpha (hit_pct=92, mb=1024), c-gamma (hit_pct=30, mb=256), c-delta (hit_pct=60, mb=128). Call `resize_cache(name, new_mb)` ONLY for hit_pct < 50, setting new_mb = mb * 2. Sort ascending by `name`.",
            [("resize_cache", {"name": "c-beta", "new_mb": 1024}), ("resize_cache", {"name": "c-gamma", "new_mb": 512})]),
        _make_tool_task("tr_tool_07",
            "GPUs: gpu2 (temp=84, util=95), gpu0 (temp=62, util=80), gpu3 (temp=91, util=70), gpu1 (temp=79, util=99). Call `throttle_gpu(dev, limit_w)` ONLY for temp >= 80, setting limit_w = 300 - (temp - 80) * 5. Sort ascending by `dev`.",
            [("throttle_gpu", {"dev": "gpu2", "limit_w": 280}), ("throttle_gpu", {"dev": "gpu3", "limit_w": 245})]),
        _make_tool_task("tr_tool_08",
            "Users: u9 (days_idle=120, role='guest'), u2 (days_idle=15, role='guest'), u5 (days_idle=95, role='admin'), u1 (days_idle=100, role='guest'). Call `suspend_user(uid, reason)` ONLY for role == 'guest' AND days_idle >= 90 with reason='idle'. Sort ascending by `uid`.",
            [("suspend_user", {"uid": "u1", "reason": "idle"}), ("suspend_user", {"uid": "u9", "reason": "idle"})]),
        _make_tool_task("tr_tool_09",
            "Queues: q-img (depth=1400, workers=4), q-mail (depth=200, workers=2), q-vid (depth=2500, workers=5), q-log (depth=900, workers=3). Call `add_workers(queue, total_workers)` ONLY for depth >= 1000, setting total_workers = workers + (depth // 500). Sort descending by `total_workers`.",
            [("add_workers", {"queue": "q-vid", "total_workers": 10}), ("add_workers", {"queue": "q-img", "total_workers": 6})]),
        _make_tool_task("tr_tool_10",
            "Certs: 'api.io' (days_left=8, auto=false), 'web.io' (days_left=45, auto=false), 'auth.io' (days_left=12, auto=true), 'cdn.io' (days_left=5, auto=false). Call `renew_cert(domain, urgency)` ONLY for auto == false AND days_left <= 14, urgency = 20 - days_left. Sort ascending by `domain`.",
            [("renew_cert", {"domain": "api.io", "urgency": 12}), ("renew_cert", {"domain": "cdn.io", "urgency": 15})]),
        _make_tool_task("tr_tool_11",
            "Tables: 'events' (rows_m=12, idx=true), 'audit' (rows_m=8, idx=false), 'users' (rows_m=2, idx=false), 'clicks' (rows_m=20, idx=false). Call `create_index(table, partitions)` ONLY for idx == false AND rows_m >= 5, partitions = rows_m // 4. Sort ascending by `table`.",
            [("create_index", {"table": "audit", "partitions": 2}), ("create_index", {"table": "clicks", "partitions": 5})]),
        _make_tool_task("tr_tool_12",
            "Nodes: n4 (disk_pct=93, ssd=true), n1 (disk_pct=88, ssd=false), n2 (disk_pct=50, ssd=true), n3 (disk_pct=96, ssd=true). Call `prune_disk(node, target_pct)` ONLY for ssd == true AND disk_pct >= 90, target_pct = disk_pct - 25. Sort ascending by `node`.",
            [("prune_disk", {"node": "n3", "target_pct": 71}), ("prune_disk", {"node": "n4", "target_pct": 68})]),
        _make_tool_task("tr_tool_13",
            "Alerts: a3 (sev=2, ack=false), a1 (sev=5, ack=false), a4 (sev=4, ack=true), a2 (sev=4, ack=false). Call `page_oncall(alert_id, sla_min)` ONLY for ack == false AND sev >= 4, sla_min = (6 - sev) * 15. Sort ascending by `alert_id`.",
            [("page_oncall", {"alert_id": "a1", "sla_min": 15}), ("page_oncall", {"alert_id": "a2", "sla_min": 30})]),
        _make_tool_task("tr_tool_14",
            "PRs: pr-88 (files=14, draft=false), pr-12 (files=3, draft=false), pr-45 (files=20, draft=true), pr-29 (files=10, draft=false). Call `assign_reviewers(pr, count)` ONLY for draft == false AND files >= 10, count = 2 if files >= 12 else 1. Sort ascending by `pr`.",
            [("assign_reviewers", {"pr": "pr-29", "count": 1}), ("assign_reviewers", {"pr": "pr-88", "count": 2})]),
        _make_tool_task("tr_tool_15",
            "Shards: sh-3 (qps=450, lag_ms=120), sh-1 (qps=800, lag_ms=40), sh-2 (qps=300, lag_ms=250), sh-0 (qps=100, lag_ms=90). Call `rebalance(shard, weight)` ONLY for lag_ms >= 100, weight = qps // 50. Sort ascending by `shard`.",
            [("rebalance", {"shard": "sh-2", "weight": 6}), ("rebalance", {"shard": "sh-3", "weight": 9})]),
        _make_tool_task("tr_tool_16",
            "Models: m-xl (vram_gb=48, active=true), m-sm (vram_gb=8, active=true), m-md (vram_gb=24, active=false), m-lg (vram_gb=32, active=true). Call `quantize(model, target_gb)` ONLY for active == true AND vram_gb >= 24, target_gb = vram_gb // 4. Sort ascending by `model`.",
            [("quantize", {"model": "m-lg", "target_gb": 8}), ("quantize", {"model": "m-xl", "target_gb": 12})]),
        _make_tool_task("tr_tool_17",
            "Tasks: t-c (cost=70, ok=false), t-a (cost=20, ok=true), t-b (cost=50, ok=false), t-d (cost=10, ok=false). Call `refund(task, net)` ONLY for ok == false AND cost >= 30, net = cost - 5. Sort descending by `net`.",
            [("refund", {"task": "t-c", "net": 65}), ("refund", {"task": "t-b", "net": 45})]),
        _make_tool_task("tr_tool_18",
            "Crates: 'tokio' (ver=1, sec=0), 'hyper' (ver=2, sec=3), 'serde' (ver=1, sec=0), 'openssl' (ver=3, sec=5). Call `patch_crate(pkg, priority)` ONLY for sec >= 1, priority = sec * 2 + ver. Sort ascending by `pkg`.",
            [("patch_crate", {"pkg": "hyper", "priority": 8}), ("patch_crate", {"pkg": "openssl", "priority": 13})]),
        _make_tool_task("tr_tool_19",
            "Routes: '/v2/pay' (p99=620, err=1), '/v1/auth' (p99=180, err=8), '/v1/ping' (p99=15, err=0), '/v2/search' (p99=840, err=0). Call `enable_cache(route, ttl)` for p99 >= 500 with ttl = p99 // 10, and `circuit_break(route)` for err >= 5. Sort ALL calls alphabetically by `route`.",
            [("circuit_break", {"route": "/v1/auth"}), ("enable_cache", {"route": "/v2/pay", "ttl": 62}), ("enable_cache", {"route": "/v2/search", "ttl": 84})]),
        _make_tool_task("tr_tool_20",
            "Clusters: cl-eu (nodes=12, spot=false), cl-us (nodes=6, spot=false), cl-ap (nodes=16, spot=true), cl-uk (nodes=10, spot=false). Call `migrate_spot(cluster, spot_nodes)` ONLY for spot == false AND nodes >= 10, spot_nodes = nodes // 2. Sort ascending by `cluster`.",
            [("migrate_spot", {"cluster": "cl-eu", "spot_nodes": 6}), ("migrate_spot", {"cluster": "cl-uk", "spot_nodes": 5})]),
    ]
    evals = [
        _make_tool_task("ev_tool_01",
            "Sensors: s-z (temp_c=22, active=true), s-b (temp_c=41, active=true), s-a (temp_c=50, active=false), s-m (temp_c=36, active=true). Call `cool_zone(sensor, delta_c)` ONLY for active == true AND temp_c >= 35, delta_c = temp_c - 25. Sort alphabetically by `sensor`.",
            [("cool_zone", {"sensor": "s-b", "delta_c": 16}), ("cool_zone", {"sensor": "s-m", "delta_c": 11})]),
        _make_tool_task("ev_tool_02",
            "Orders: ord_9 (qty=4, price=15, vip=true), ord_2 (qty=2, price=10, vip=false), ord_5 (qty=3, price=20, vip=true), ord_1 (qty=1, price=50, vip=false). Call `apply_rebate(order_id, total)` ONLY for vip == true AND qty * price >= 50, total = qty * price - 10. Sort ascending by `order_id`.",
            [("apply_rebate", {"order_id": "ord_5", "total": 50}), ("apply_rebate", {"order_id": "ord_9", "total": 50})]),
        _make_tool_task("ev_tool_03",
            "Buckets: 'bk-west' (gb=900, enc=false), 'bk-east' (gb=300, enc=true), 'bk-north' (gb=150, enc=false), 'bk-south' (gb=500, enc=false). Call `encrypt_bucket(bucket, shards)` ONLY for enc == false AND gb >= 400, shards = gb // 100. Sort descending by `shards`.",
            [("encrypt_bucket", {"bucket": "bk-west", "shards": 9}), ("encrypt_bucket", {"bucket": "bk-south", "shards": 5})]),
        _make_tool_task("ev_tool_04",
            "Workers: w4 (load=92, err=0), w1 (load=30, err=4), w3 (load=60, err=1), w2 (load=85, err=0). Call `drain_worker(id)` for err >= 3, and `throttle_worker(id, cap)` for err == 0 AND load >= 85 with cap = load - 15. Sort ALL calls alphabetically by `id`.",
            [("drain_worker", {"id": "w1"}), ("throttle_worker", {"id": "w2", "cap": 70}), ("throttle_worker", {"id": "w4", "cap": 77})]),
        _make_tool_task("ev_tool_05",
            "Pipelines: p-ml (mins=45, fail_rate=20), p-ui (mins=12, fail_rate=5), p-db (mins=30, fail_rate=15), p-auth (mins=60, fail_rate=10). Call `alert_oncall(pipe, budget_mins)` ONLY for fail_rate >= 15, budget_mins = mins * 2. Sort ascending by `budget_mins`.",
            [("alert_oncall", {"pipe": "p-db", "budget_mins": 60}), ("alert_oncall", {"pipe": "p-ml", "budget_mins": 90})]),
        _make_tool_task("ev_tool_06",
            "Volumes: vol-3 (iops=8000, free_gb=12), vol-1 (iops=2000, free_gb=80), vol-4 (iops=6000, free_gb=18), vol-2 (iops=9000, free_gb=50). Call `expand_vol(vol, add_gb)` ONLY for free_gb < 20, add_gb = 100 - free_gb. Sort ascending by `vol`.",
            [("expand_vol", {"vol": "vol-3", "add_gb": 88}), ("expand_vol", {"vol": "vol-4", "add_gb": 82})]),
        _make_tool_task("ev_tool_07",
            "Tokens: tk-b (uses=400, revoked=false), tk-a (uses=1500, revoked=false), tk-d (uses=2000, revoked=true), tk-c (uses=1200, revoked=false). Call `rotate_token(token_id, quota)` ONLY for revoked == false AND uses >= 1000, quota = uses + 500. Sort ascending by `token_id`.",
            [("rotate_token", {"token_id": "tk-a", "quota": 2000}), ("rotate_token", {"token_id": "tk-c", "quota": 1700})]),
        _make_tool_task("ev_tool_08",
            "Mirrors: 'jp' (ms=18, up=true), 'de' (ms=240, up=true), 'us' (ms=110, up=false), 'sg' (ms=310, up=true). Call `deprioritize(region, penalty)` ONLY for up == true AND ms >= 200, penalty = ms // 10. Sort ascending by `region`.",
            [("deprioritize", {"region": "de", "penalty": 24}), ("deprioritize", {"region": "sg", "penalty": 31})]),
        _make_tool_task("ev_tool_09",
            "Repos: 'core' (stars=40, stale_days=10), 'cli' (stars=15, stale_days=190), 'docs' (stars=5, stale_days=220), 'sdk' (stars=120, stale_days=200). Call `archive_repo(repo, grace)` ONLY for stale_days >= 180 AND stars < 50, grace = stale_days - 150. Sort ascending by `repo`.",
            [("archive_repo", {"repo": "cli", "grace": 40}), ("archive_repo", {"repo": "docs", "grace": 70})]),
        _make_tool_task("ev_tool_10",
            "Feeds: f-news (lag=45, enabled=true), f-fx (lag=5, enabled=true), f-iot (lag=90, enabled=true), f-ads (lag=120, enabled=false). Call `resync_feed(feed, batch)` ONLY for enabled == true AND lag >= 30, batch = lag * 4. Sort descending by `batch`.",
            [("resync_feed", {"feed": "f-iot", "batch": 360}), ("resync_feed", {"feed": "f-news", "batch": 180})]),
    ]
    return train, evals


# =============================================================================
# 3. Domain 2: Edge-Case Python & Mini-SWE Bugfix Sandbox (20 Tr / 10 Ev)
# =============================================================================
PY_SYS = (
    "You are an expert Python engineer. First think briefly inside <think>...</think> (2-4 lines noting edge cases "
    "or root cause of bug), then output ONLY a single ```python\\n...\\n``` block defining `def solve(...)` "
    "using pure Python built-ins (NO imports, NO text after ```)."
)


def _make_py_task(tid: str, user: str, tests: List[Tuple[Tuple[Any, ...], Any]], ref_code: str) -> Dict[str, Any]:
    return {
        "id": tid,
        "cat": "python_swe_exec",
        "sys": PY_SYS,
        "user": user,
        "verifier": lambda s, ts=tests: verify_python_exec(s, "solve", ts),
        "ref_solution": f"<think>Handle all edge cases cleanly.</think>\n```python\n{ref_code.strip()}\n```",
    }


def _build_py_tasks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train = [
        _make_py_task("tr_py_01",
            "Write `def solve(tokens):` evaluating Reverse Polish Notation ('+', '-', '*', '/'). Division '/' MUST truncate toward zero (-7 / 3 == -2). Return int.",
            [((["2", "1", "+", "3", "*"],), 9), ((["-7", "3", "/"],), -2), ((["7", "-3", "/"],), -2), ((["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"],), 22)],
            "def solve(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+','-','*','/'):\n            b, a = st.pop(), st.pop()\n            st.append(a+b if t=='+' else a-b if t=='-' else a*b if t=='*' else int(a/b))\n        else:\n            st.append(int(t))\n    return st[0]"),
        _make_py_task("tr_py_02",
            "Write `def solve(versions):` sorting SemVer strings ('1.10.0', '1.2.0-alpha', '1.2.0'). Compare major/minor/patch numerically; a '-pre' suffix is SMALLER than release; two prereleases compare lexicographically.",
            [((["1.10.0", "1.2.0", "1.2.0-beta", "1.2.0-alpha"],), ["1.2.0-alpha", "1.2.0-beta", "1.2.0", "1.10.0"]), ((["2.0.0", "2.0.0-rc1", "1.99.9"],), ["1.99.9", "2.0.0-rc1", "2.0.0"]), (([],), [])],
            "def solve(versions):\n    def k(v):\n        c, p, h = (*v.split('-', 1), 0) if '-' in v else (v, '', 1)\n        return (tuple(int(x) for x in c.split('.')), h, p)\n    return sorted(versions, key=k)"),
        _make_py_task("tr_py_03",
            "Write `def solve(cap, ops):` simulating LRU cache of capacity `cap` (>=0). `ops` has ('put',k,v) or ('get',k). Return list of get results (-1 if missing). Existing key put refreshes recency; cap==0 always returns -1.",
            [((2, [("put",1,10),("put",2,20),("get",1),("put",3,30),("get",2),("get",3)]), [10,-1,30]), ((2, [("put",1,1),("put",2,2),("put",1,10),("put",3,3),("get",2),("get",1)]), [-1,10]), ((0, [("put",1,5),("get",1)]), [-1])],
            "def solve(cap, ops):\n    c, out = {}, []\n    for op in ops:\n        if op[0] == 'get':\n            k = op[1]\n            if k in c:\n                v = c.pop(k); c[k] = v; out.append(v)\n            else:\n                out.append(-1)\n        elif cap > 0:\n            k, v = op[1], op[2]\n            if k in c: c.pop(k)\n            elif len(c) >= cap: c.pop(next(iter(c)))\n            c[k] = v\n    return out"),
        _make_py_task("tr_py_04",
            "Write `def solve(intervals):` for half-open [start, end) intervals ([1,3) and [3,5) do NOT overlap). Return tuple (max_overlap, earliest_time), or (0, 0) if empty.",
            [(([[1,4],[2,5],[3,6]],), (3,3)), (([[1,3],[3,5],[5,7]],), (1,1)), (([],), (0,0)), (([[1,5],[5,10],[5,8],[6,9]],), (3,6))],
            "def solve(intervals):\n    if not intervals: return (0, 0)\n    ev = sorted([x for s, e in intervals for x in ((s, 1), (e, -1))], key=lambda p: (p[0], p[1]))\n    cur = best = bt = 0\n    for t, d in ev:\n        cur += d\n        if cur > best: best, bt = cur, t\n    return (best, bt)"),
        _make_py_task("tr_py_05",
            "Write `def solve(expr):` evaluating integer arithmetic with '+', '-', '*', '(', ')', spaces, and unary minus (e.g. '-3 + (-2 * (4 - 7))' -> 3). NO eval/exec.",
            [(("-3 + (-2 * (4 - 7))",), 3), (("2 * (3 + 4) - 5 * 2",), 4), (("-(1 + 2) * -(3 + 1)",), 12), (("10 - 3 - 2",), 5)],
            "def solve(expr):\n    s, p = expr.replace(' ', ''), [0]\n    def pe():\n        v = pt()\n        while p[0] < len(s) and s[p[0]] in '+-':\n            op = s[p[0]]; p[0] += 1; r = pt(); v = v + r if op == '+' else v - r\n        return v\n    def pt():\n        v = pf()\n        while p[0] < len(s) and s[p[0]] == '*':\n            p[0] += 1; v *= pf()\n        return v\n    def pf():\n        if s[p[0]] == '-': p[0] += 1; return -pf()\n        if s[p[0]] == '(': p[0] += 1; v = pe(); p[0] += 1; return v\n        i = p[0]\n        while p[0] < len(s) and s[p[0]].isdigit(): p[0] += 1\n        return int(s[i:p[0]])\n    return pe()"),
        # Mini-SWE Bugfix Tasks (Train)
        _make_py_task("tr_py_06",
            "BUGFIX: Fix `def solve(nums, target):` (binary search returning leftmost index of `target`, or -1). Buggy code loops forever or returns wrong duplicate:\n```python\ndef solve(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target: lo = mid\n        else: hi = mid\n    return lo if nums and nums[lo] == target else -1\n```",
            [(([1,2,2,2,3], 2), 1), (([1,2,3], 4), -1), (([], 1), -1), (([5,5,5], 5), 0)],
            "def solve(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target: lo = mid + 1\n        else: hi = mid\n    return lo if lo < len(nums) and nums[lo] == target else -1"),
        _make_py_task("tr_py_07",
            "BUGFIX: Fix `def solve(a, b):` merging two sorted lists into a new sorted list. Buggy code drops remaining tail:\n```python\ndef solve(a, b):\n    i = j = 0; out = []\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]: out.append(a[i]); i += 1\n        else: out.append(b[j]); j += 1\n    return out\n```",
            [(([1,3,5], [2,4,6,7]), [1,2,3,4,5,6,7]), (([], [1,2]), [1,2]), (([1,2], [1,2]), [1,1,2,2])],
            "def solve(a, b):\n    i = j = 0; out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]: out.append(a[i]); i += 1\n        else: out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]"),
        _make_py_task("tr_py_08",
            "BUGFIX: Fix `def solve(s):` returning length of longest substring without repeating characters. Buggy code resets left pointer backward:\n```python\ndef solve(s):\n    seen = {}; left = best = 0\n    for i, ch in enumerate(s):\n        if ch in seen: left = seen[ch] + 1\n        seen[ch] = i\n        best = max(best, i - left + 1)\n    return best\n```",
            [(("abba",), 2), (("abcabcbb",), 3), (("",), 0), (("tmmzuxt",), 5)],
            "def solve(s):\n    seen = {}; left = best = 0\n    for i, ch in enumerate(s):\n        if ch in seen and seen[ch] >= left: left = seen[ch] + 1\n        seen[ch] = i\n        best = max(best, i - left + 1)\n    return best"),
        _make_py_task("tr_py_09",
            "BUGFIX: Fix `def solve(nums):` removing duplicates in-order while preserving first appearance. Buggy code mutates list while iterating:\n```python\ndef solve(nums):\n    seen = set()\n    for x in nums:\n        if x in seen: nums.remove(x)\n        else: seen.add(x)\n    return nums\n```",
            [(([3,1,2,1,3,4,2],), [3,1,2,4]), (([1,1,1],), [1]), (([],), [])],
            "def solve(nums):\n    seen, out = set(), []\n    for x in nums:\n        if x not in seen: seen.add(x); out.append(x)\n    return out"),
        _make_py_task("tr_py_10",
            "BUGFIX: Fix `def solve(grid):` counting connected islands of '1's (4-directional). Buggy code mutates caller's grid and forgets bounds:\n```python\ndef solve(grid):\n    # Return integer count without mutating grid\n    pass\n```",
            [(([["1","1","0"],["0","1","0"],["0","0","1"]],), 2), (([["0","0"],["0","0"]],), 0), (([],), 0)],
            "def solve(grid):\n    if not grid or not grid[0]: return 0\n    R, C = len(grid), len(grid[0])\n    vis, cnt = set(), 0\n    for r in range(R):\n        for c in range(C):\n            if grid[r][c] == '1' and (r, c) not in vis:\n                cnt += 1; st = [(r, c)]; vis.add((r, c))\n                while st:\n                    cr, cc = st.pop()\n                    for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):\n                        nr, nc = cr+dr, cc+dc\n                        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == '1' and (nr, nc) not in vis:\n                            vis.add((nr, nc)); st.append((nr, nc))\n    return cnt"),
        _make_py_task("tr_py_11",
            "Write `def solve(nums, k):` returning the count of contiguous subarrays whose sum equals integer `k` (handles negatives and zeros).",
            [(([1,1,1], 2), 2), (([1,-1,0], 0), 3), (([3,4,7,2,-3,1,4,2], 7), 4), (([], 0), 0)],
            "def solve(nums, k):\n    pref = {0: 1}; s = ans = 0\n    for x in nums:\n        s += x; ans += pref.get(s - k, 0); pref[s] = pref.get(s, 0) + 1\n    return ans"),
        _make_py_task("tr_py_12",
            "Write `def solve(coins, amount):` returning minimum number of coins to make `amount` (infinite supply of each coin), or -1 if impossible. `amount==0` returns 0.",
            [(([1,2,5], 11), 3), (([2], 3), -1), (([1], 0), 0), (([1,3,4], 6), 2)],
            "def solve(coins, amount):\n    dp = [amount + 1] * (amount + 1); dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a and dp[a - c] + 1 < dp[a]: dp[a] = dp[a - c] + 1\n    return dp[amount] if dp[amount] <= amount else -1"),
        _make_py_task("tr_py_13",
            "Write `def solve(s):` returning the longest palindromic substring in `s`. If ties exist, return the EARLIEST one. Empty string returns ''.",
            [(("babad",), "bab"), (("cbbd",), "bb"), (("a",), "a"), (("",), "")],
            "def solve(s):\n    best = ''\n    for i in range(len(s)):\n        for l, r in ((i, i), (i, i + 1)):\n            while l >= 0 and r < len(s) and s[l] == s[r]:\n                if r - l + 1 > len(best): best = s[l:r+1]\n                l -= 1; r += 1\n    return best"),
        _make_py_task("tr_py_14",
            "Write `def solve(d):` flattening a nested dict with '.'-joined keys (empty dict `{}` returns `{}`). Example: `{'a': {'b': 1}, 'c': 2}` -> `{'a.b': 1, 'c': 2}`.",
            [(({"a": {"b": 1, "c": {"d": 2}}, "e": 3},), {"a.b": 1, "a.c.d": 2, "e": 3}), (({},), {}), (({"x": {}},), {})],
            "def solve(d):\n    out = {}\n    def rec(cur, pfx):\n        for k, v in cur.items():\n            nk = f'{pfx}.{k}' if pfx else k\n            if isinstance(v, dict): rec(v, nk)\n            else: out[nk] = v\n    rec(d, ''); return out"),
        _make_py_task("tr_py_15",
            "Write `def solve(nums):` returning product of all elements except self as a list, WITHOUT using division (handles zeros!).",
            [(([1,2,3,4],), [24,12,8,6]), (([-1,1,0,-3,3],), [0,0,9,0,0]), (([0,0],), [0,0])],
            "def solve(nums):\n    n = len(nums); out = [1] * n\n    p = 1\n    for i in range(n): out[i] = p; p *= nums[i]\n    p = 1\n    for i in range(n - 1, -1, -1): out[i] *= p; p *= nums[i]\n    return out"),
        _make_py_task("tr_py_16",
            "Write `def solve(nums):` finding the smallest missing positive integer (> 0) in unsorted integer list `nums`.",
            [(([3,4,-1,1],), 2), (([1,2,0],), 3), (([7,8,9],), 1), (([],), 1)],
            "def solve(nums):\n    s = set(nums); x = 1\n    while x in s: x += 1\n    return x"),
        _make_py_task("tr_py_17",
            "Write `def solve(words):` grouping anagrams together. Each group sorted alphabetically, and groups sorted by their first word.",
            [((["eat","tea","tan","ate","nat","bat"],), [["ate","eat","tea"],["bat"],["nat","tan"]]), (([],), []), ((["a"],), [["a"]])],
            "def solve(words):\n    g = {}\n    for w in words:\n        k = ''.join(sorted(w)); g.setdefault(k, []).append(w)\n    return sorted([sorted(v) for v in g.values()], key=lambda x: x[0])"),
        _make_py_task("tr_py_18",
            "Write `def solve(heights):` computing total units of rainwater trapped between non-negative integer bars `heights`.",
            [(([0,1,0,2,1,0,1,3,2,1,2,1],), 6), (([4,2,0,3,2,5],), 9), (([],), 0), (([3,1],), 0)],
            "def solve(heights):\n    l, r, lm, rm, ans = 0, len(heights)-1, 0, 0, 0\n    while l < r:\n        if heights[l] < heights[r]:\n            lm = max(lm, heights[l]); ans += lm - heights[l]; l += 1\n        else:\n            rm = max(rm, heights[r]); ans += rm - heights[r]; r -= 1\n    return ans"),
        _make_py_task("tr_py_19",
            "BUGFIX: Fix `def solve(s, t):` returning True iff `s` and `t` are isomorphic strings (1-to-1 bijection between chars). Buggy code checks only one direction:\n```python\ndef solve(s, t):\n    if len(s) != len(t): return False\n    m = {}\n    for a, b in zip(s, t):\n        if a in m and m[a] != b: return False\n        m[a] = b\n    return True\n```",
            [(("egg", "add"), True), (("badc", "baba"), False), (("paper", "title"), True), (("ab", "aa"), False)],
            "def solve(s, t):\n    if len(s) != len(t): return False\n    m1, m2 = {}, {}\n    for a, b in zip(s, t):\n        if m1.get(a, b) != b or m2.get(b, a) != a: return False\n        m1[a] = b; m2[b] = a\n    return True"),
        _make_py_task("tr_py_20",
            "Write `def solve(nums):` returning length of the longest strictly increasing subsequence (LIS) in integer list `nums`.",
            [(([10,9,2,5,3,7,101,18],), 4), (([7,7,7,7],), 1), (([],), 0), (([0,1,0,3,2,3],), 4)],
            "def solve(nums):\n    tails = []\n    for x in nums:\n        lo, hi = 0, len(tails)\n        while lo < hi:\n            m = (lo + hi) // 2\n            if tails[m] < x: lo = m + 1\n            else: hi = m\n        if lo == len(tails): tails.append(x)\n        else: tails[lo] = x\n    return len(tails)"),
    ]
    evals = [
        _make_py_task("ev_py_01",
            "Write `def solve(path):` normalizing a Unix path. Always start with '/', ignore '.', pop on '..' (clamped at '/'), collapse '///', remove trailing '/' except root '/'.",
            [(("/home//foo/",), "/home/foo"), (("/a/./b/../../c/",), "/c"), (("/../../../x/y/..",), "/x"), (("/../",), "/"), (("a/b/c/./../d///",), "/a/b/d")],
            "def solve(path):\n    st = []\n    for p in path.split('/'):\n        if not p or p == '.': continue\n        if p == '..':\n            if st: st.pop()\n        else: st.append(p)\n    return '/' + '/'.join(st)"),
        _make_py_task("ev_py_02",
            "Write `def solve(s):` decoding nested k[encoded] string where k is a positive multi-digit int (e.g. '2[a3[b]]' -> 'abbbabbb', '11[x]' -> 'xxxxxxxxxxx').",
            [(("2[a3[b]]",), "abbbabbb"), (("11[x]",), "xxxxxxxxxxx"), (("a2[bc]d",), "abcbcd"), (("",), "")],
            "def solve(s):\n    st, cur, num = [], '', 0\n    for ch in s:\n        if ch.isdigit(): num = num * 10 + int(ch)\n        elif ch == '[': st.append((cur, num)); cur, num = '', 0\n        elif ch == ']': p, k = st.pop(); cur = p + cur * k\n        else: cur += ch\n    return cur"),
        _make_py_task("ev_py_03",
            "Write `def solve(n, edges):` returning lexicographically smallest topological order of 0..n-1 given directed edges (u,v). Duplicate edges allowed; return [] if cyclic.",
            [((4, [(1,2),(1,3),(3,2)]), [0,1,3,2]), ((3, [(0,1),(1,2),(2,0)]), []), ((3, [(2,0),(2,0)]), [1,2,0]), ((1, []), [0])],
            "def solve(n, edges):\n    adj, ind = [set() for _ in range(n)], [0]*n\n    for u, v in edges:\n        if v not in adj[u]: adj[u].add(v); ind[v] += 1\n    av, out = [i for i in range(n) if ind[i] == 0], []\n    while av:\n        av.sort(); u = av.pop(0); out.append(u)\n        for v in adj[u]:\n            ind[v] -= 1\n            if ind[v] == 0: av.append(v)\n    return out if len(out) == n else []"),
        _make_py_task("ev_py_04",
            "Write `def solve(prices):` returning max stock profit with unlimited trades (hold <=1 share) and mandatory 1-day cooldown after selling.",
            [(([1,2,3,0,2],), 3), (([1],), 0), (([],), 0), (([5,4,3,2,1],), 0), (([1,4,2,7,1,9],), 11)],
            "def solve(prices):\n    if len(prices) < 2: return 0\n    h, s, r = -prices[0], 0, 0\n    for p in prices[1:]:\n        h, s, r = max(h, r - p), h + p, max(r, s)\n    return max(s, r)"),
        _make_py_task("ev_py_05",
            "Write `def solve(s):` strictly parsing canonical uppercase Roman numeral (1..3999) to int; return -1 if empty, invalid char, or non-canonical ('IIII','VX','IC','VV').",
            [(("MCMXCIV",), 1994), (("CDXLIV",), 444), (("IIII",), -1), (("VX",), -1), (("IC",), -1), (("",), -1)],
            "def solve(s):\n    if not s: return -1\n    vs = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    t = 0\n    for i, c in enumerate(s):\n        if c not in vs: return -1\n        v = vs[c]; t += -v if (i+1 < len(s) and v < vs.get(s[i+1], 0)) else v\n    if not (1 <= t <= 3999): return -1\n    rem, out = t, []\n    for n, sym in [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]:\n        while rem >= n: out.append(sym); rem -= n\n    return t if ''.join(out) == s else -1"),
        # Mini-SWE Bugfix Tasks (Held-Out Eval)
        _make_py_task("ev_py_06",
            "BUGFIX: Fix `def solve(intervals):` returning minimum number of intervals to REMOVE so remaining half-open [start, end) intervals do not overlap. Buggy code sorts by start instead of end:\n```python\ndef solve(intervals):\n    intervals.sort(key=lambda x: x[0])\n    # Fix greedy selection without mutating input\n    pass\n```",
            [(([[1,2],[2,3],[3,4],[1,3]],), 1), (([[1,2],[1,2],[1,2]],), 2), (([[1,100],[11,22],[1,11],[2,12]],), 2), (([],), 0)],
            "def solve(intervals):\n    if not intervals: return 0\n    arr = sorted(intervals, key=lambda x: (x[1], x[0]))\n    kept, end = 1, arr[0][1]\n    for s, e in arr[1:]:\n        if s >= end: kept += 1; end = e\n    return len(arr) - kept"),
        _make_py_task("ev_py_07",
            "BUGFIX: Fix `def solve(nums):` finding maximum product of a contiguous non-empty subarray. Buggy code ignores negative*negative flip:\n```python\ndef solve(nums):\n    cur = best = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur * x)\n        best = max(best, cur)\n    return best\n```",
            [(([2,3,-2,4],), 6), (([-2,0,-1],), 0), (([-2,3,-4],), 24), (([-5],), -5)],
            "def solve(nums):\n    hi = lo = best = nums[0]\n    for x in nums[1:]:\n        cands = (x, hi * x, lo * x)\n        hi, lo = max(cands), min(cands)\n        best = max(best, hi)\n    return best"),
        _make_py_task("ev_py_08",
            "Write `def solve(s, p):` returning True iff wildcard pattern `p` ('?' matches any 1 char, '*' matches any sequence including empty) matches the ENTIRE string `s`.",
            [(("aa", "a"), False), (("aa", "*"), True), (("adceb", "*a*b"), True), (("acdcb", "a*c?b"), False), (("", "***"), True)],
            "def solve(s, p):\n    si = pi = 0; star = -1; match = 0\n    while si < len(s):\n        if pi < len(p) and (p[pi] == '?' or p[pi] == s[si]): si += 1; pi += 1\n        elif pi < len(p) and p[pi] == '*': star = pi; match = si; pi += 1\n        elif star != -1: pi = star + 1; match += 1; si = match\n        else: return False\n    while pi < len(p) and p[pi] == '*': pi += 1\n    return pi == len(p)"),
        _make_py_task("ev_py_09",
            "Write `def solve(a, b):` computing the Levenshtein edit distance (insert, delete, replace = cost 1) between strings `a` and `b`.",
            [(("horse", "ros"), 3), (("intention", "execution"), 5), (("", "abc"), 3), (("same", "same"), 0)],
            "def solve(a, b):\n    dp = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        ndp = [i] + [0] * len(b)\n        for j, cb in enumerate(b, 1):\n            ndp[j] = dp[j - 1] if ca == cb else 1 + min(dp[j], ndp[j - 1], dp[j - 1])\n        dp = ndp\n    return dp[-1]"),
        _make_py_task("ev_py_10",
            "Write `def solve(nums, k):` returning the sliding-window maximum for each window of size `k` over list `nums` (return [] if `k <= 0` or `k > len(nums)`).",
            [(([1,3,-1,-3,5,3,6,7], 3), [3,3,5,5,6,7]), (([1], 1), [1]), (([9,11], 3), []), (([4,-2], 2), [4])],
            "def solve(nums, k):\n    if k <= 0 or k > len(nums): return []\n    dq, out = [], []\n    for i, x in enumerate(nums):\n        while dq and dq[0] <= i - k: dq.pop(0)\n        while dq and nums[dq[-1]] <= x: dq.pop()\n        dq.append(i)\n        if i >= k - 1: out.append(nums[dq[0]])\n    return out"),
    ]
    return train, evals


# =============================================================================
# 4. Domain 3: Python / Rust / Git / Linux CLI Ops (20 Tr / 10 Ev)
# =============================================================================
CLI_SYS = (
    "You are a senior Rust/Python/Linux systems engineer. First write 1-3 short lines inside <think>...</think> "
    "checking exact flags and arguments, then immediately output ONLY a single single-line command wrapped in "
    "<cmd>COMMAND</cmd> with NO markdown code fences and NO text after </cmd>."
)


def _make_cli_task(
    tid: str, user: str, prefix: Sequence[str], req_groups: Sequence[Sequence[str]],
    ref_cmd: str, forbidden: Sequence[str] = (), ordered: Sequence[str] = (),
) -> Dict[str, Any]:
    return {
        "id": tid,
        "cat": "cli_rust_ops",
        "sys": CLI_SYS,
        "user": user,
        "verifier": lambda s, p=prefix, rg=req_groups, fb=forbidden, od=ordered: verify_cli_cmd(s, p, rg, fb, od),
        "ref_solution": f"<think>Verify exact binary, subcommand, and required flags.</think>\n<cmd>{ref_cmd}</cmd>",
    }


def _build_cli_tasks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train = [
        _make_cli_task("tr_cli_01", "Build a Rust workspace in release mode with 8 parallel jobs and all features enabled using cargo.",
            ["cargo", "build"], [["--release", "-r"], ["--jobs 8", "-j 8"], ["--all-features"]], "cargo build --release --jobs 8 --all-features"),
        _make_cli_task("tr_cli_02", "Run `cargo test` for package `axiom-core` with release optimizations and show test stdout (`--nocapture`) passed to the test binary.",
            ["cargo", "test"], [["-p axiom-core", "--package axiom-core"], ["--release", "-r"], ["--"], ["--nocapture"]], "cargo test -p axiom-core --release -- --nocapture", ordered=["--", "--nocapture"]),
        _make_cli_task("tr_cli_03", "Run `cargo clippy` across all targets and all features, treating all warnings as errors (`-D warnings`).",
            ["cargo", "clippy"], [["--all-targets"], ["--all-features"], ["--"], ["-D warnings", "--deny warnings"]], "cargo clippy --all-targets --all-features -- -D warnings", ordered=["--", "warnings"]),
        _make_cli_task("tr_cli_04", "Run `pytest` on directory `tests/unit`, stopping after the first failure (`-x`), with verbose output (`-v`) and keyword filter `'cache'`.",
            ["pytest"], [["tests/unit"], ["-x", "--exitfirst"], ["-v", "--verbose"], ["-k cache"]], "pytest tests/unit -x -v -k cache"),
        _make_cli_task("tr_cli_05", "Use `ruff check` on `src/` with automatic fixes enabled (`--fix`) and JSON output format (`--output-format json`).",
            ["ruff", "check"], [["src/", "src"], ["--fix"], ["--output-format json"]], "ruff check src/ --fix --output-format json"),
        _make_cli_task("tr_cli_06", "Use `uv pip install` with `--no-cache` to install packages from `requirements.txt` into the system Python (`--system`).",
            ["uv", "pip", "install"], [["--no-cache"], ["-r requirements.txt", "--requirement requirements.txt"], ["--system"]], "uv pip install --no-cache --system -r requirements.txt"),
        _make_cli_task("tr_cli_07", "Create a gzip-compressed tar archive named `backup.tar.gz` from directory `data/shards` excluding `*.tmp`.",
            ["tar"], [["--exclude=*.tmp", "--exclude *.tmp"], ["backup.tar.gz"], ["data/shards"], ["-czf", "-zcf", "-c"]], "tar --exclude=*.tmp -czf backup.tar.gz data/shards", forbidden=["-x", "-xf"]),
        _make_cli_task("tr_cli_08", "Use `rg` (ripgrep) to search case-insensitively (`-i`) for fixed string `atomicCAS` inside `work/` restricted to `.cu` files (`-g '*.cu'`).",
            ["rg"], [["-i", "--ignore-case"], ["-F", "--fixed-strings"], ["atomicCAS"], ["work/", "work"], ["-g *.cu", "--glob *.cu"]], "rg -i -F -g '*.cu' atomicCAS work/"),
        _make_cli_task("tr_cli_09", "Show the last 10 git commits on branch `main` as one-line summaries with a text graph.",
            ["git", "log"], [["-n 10", "-10", "--max-count 10"], ["--oneline"], ["--graph"], ["main"]], "git log -n 10 --oneline --graph main"),
        _make_cli_task("tr_cli_10", "Show only changed file names (`--name-only`) between `HEAD~3` and `HEAD` using `git diff`.",
            ["git", "diff"], [["--name-only"], ["HEAD~3"], ["HEAD"]], "git diff --name-only HEAD~3 HEAD", ordered=["HEAD~3", "HEAD"]),
        _make_cli_task("tr_cli_11", "Run a Docker container from image `python:3.12-slim` with `--rm`, mounting `/host/data` to `/data` read-only (`:ro`), executing `python --version`.",
            ["docker", "run"], [["--rm"], ["-v /host/data:/data:ro", "--volume /host/data:/data:ro"], ["python:3.12-slim"], ["python --version"]], "docker run --rm -v /host/data:/data:ro python:3.12-slim python --version", ordered=["python:3.12-slim", "python"]),
        _make_cli_task("tr_cli_12", "Use `find` under `/var/log` to locate regular files (`-type f`) larger than 50 megabytes (`-size +50M`) modified more than 7 days ago (`-mtime +7`).",
            ["find"], [["/var/log"], ["-type f"], ["-size +50M"], ["-mtime +7"]], "find /var/log -type f -size +50M -mtime +7"),
        _make_cli_task("tr_cli_13", "Use `curl` silently (`-s`), following redirects (`-L`), failing on HTTP errors (`-f`), saving `https://example.com/a.bin` to `out.bin` (`-o`).",
            ["curl"], [["-s", "--silent"], ["-L", "--location"], ["-f", "--fail"], ["-o out.bin", "--output out.bin"], ["https://example.com/a.bin"]], "curl -s -L -f -o out.bin https://example.com/a.bin"),
        _make_cli_task("tr_cli_14", "Compile Rust file `main.rs` directly with `rustc` at optimization level 3 (`-C opt-level=3` or `-O`) outputting binary `app` (`-o app`).",
            ["rustc"], [["main.rs"], ["-C opt-level=3", "-O"], ["-o app"]], "rustc -C opt-level=3 -o app main.rs"),
        _make_cli_task("tr_cli_15", "Run `rsync` in archive mode (`-a`) with compression (`-z`), progress (`--progress`), and `--delete` from `build/` to `srv:/opt/app/`.",
            ["rsync"], [["-a", "-az", "--archive"], ["-z", "-az", "--compress"], ["--progress"], ["--delete"], ["build/"], ["srv:/opt/app/"]], "rsync -a -z --progress --delete build/ srv:/opt/app/", ordered=["build/", "srv:/opt/app/"]),
        _make_cli_task("tr_cli_16", "Create a new Python virtual environment in `.venv` using `python3 -m venv` with `--clear`.",
            ["python3", "-m", "venv"], [["--clear"], [".venv"]], "python3 -m venv --clear .venv"),
        _make_cli_task("tr_cli_17", "Use `git worktree add` to create a worktree at `../wt-fix` on a new branch `fix/oom` (`-b fix/oom`) starting from `main`.",
            ["git", "worktree", "add"], [["-b fix/oom"], ["../wt-fix"], ["main"]], "git worktree add -b fix/oom ../wt-fix main", ordered=["../wt-fix", "main"]),
        _make_cli_task("tr_cli_18", "Run `cargo bench` for benchmark target `sdm_lookup` with `--no-default-features` and feature `simd`.",
            ["cargo", "bench"], [["--bench sdm_lookup"], ["--no-default-features"], ["--features simd", "-F simd"]], "cargo bench --bench sdm_lookup --no-default-features --features simd"),
        _make_cli_task("tr_cli_19", "Use `chmod` recursively (`-R`) to set mode `755` on directory `scripts/`.",
            ["chmod"], [["-R", "--recursive"], ["755"], ["scripts/", "scripts"]], "chmod -R 755 scripts/"),
        _make_cli_task("tr_cli_20", "Use `python3 -m http.server` serving directory `public` (`-d public`) bound strictly to `127.0.0.1` (`-b 127.0.0.1`) on port `8080`.",
            ["python3", "-m", "http.server"], [["8080"], ["-b 127.0.0.1", "--bind 127.0.0.1"], ["-d public", "--directory public"]], "python3 -m http.server 8080 -b 127.0.0.1 -d public"),
    ]
    evals = [
        _make_cli_task("ev_cli_01", "Build Rust binary `axiom_cli` in release mode with `--locked` using `cargo build`.",
            ["cargo", "build"], [["--bin axiom_cli"], ["--release", "-r"], ["--locked"]], "cargo build --bin axiom_cli --release --locked"),
        _make_cli_task("ev_cli_02", "Run `cargo test` with `--workspace` and `--exclude legacy-sim`, passing `--test-threads=1` to the test runner.",
            ["cargo", "test"], [["--workspace"], ["--exclude legacy-sim"], ["--"], ["--test-threads=1", "--test-threads 1"]], "cargo test --workspace --exclude legacy-sim -- --test-threads=1", ordered=["--", "--test-threads"]),
        _make_cli_task("ev_cli_03", "Run `pytest` on `tests/integration` with `--maxfail=2`, quiet mode (`-q`), and duration report for slowest 5 tests (`--durations=5`).",
            ["pytest"], [["tests/integration"], ["--maxfail=2", "--maxfail 2"], ["-q", "--quiet"], ["--durations=5", "--durations 5"]], "pytest tests/integration --maxfail=2 -q --durations=5"),
        _make_cli_task("ev_cli_04", "Use `ruff format` on `work/` in check-only mode (`--check`) showing diffs (`--diff`).",
            ["ruff", "format"], [["--check"], ["--diff"], ["work/", "work"]], "ruff format --check --diff work/"),
        _make_cli_task("ev_cli_05", "Extract gzipped tar archive `release.tar.gz` into existing directory `/opt/axiom` (`-C /opt/axiom`) stripping 1 leading path component (`--strip-components=1`).",
            ["tar"], [["-xzf", "-zxf", "-x"], ["release.tar.gz"], ["-C /opt/axiom"], ["--strip-components=1", "--strip-components 1"]], "tar -xzf release.tar.gz -C /opt/axiom --strip-components=1", forbidden=["-c", "-cf"]),
        _make_cli_task("ev_cli_06", "Use `rg` to list only matching file paths (`-l`) containing regex `TODO|FIXME` inside `src/` restricted to Rust files (`-t rust`).",
            ["rg"], [["-l", "--files-with-matches"], ["-t rust", "--type rust"], ["TODO|FIXME"], ["src/", "src"]], "rg -l -t rust 'TODO|FIXME' src/"),
        _make_cli_task("ev_cli_07", "Use `git log` to list commits touching `work/kernel.cu` since `2026-01-01` (`--since=2026-01-01`) with `--stat`.",
            ["git", "log"], [["--since=2026-01-01", "--since 2026-01-01"], ["--stat"], ["work/kernel.cu"]], "git log --since=2026-01-01 --stat -- work/kernel.cu"),
        _make_cli_task("ev_cli_08", "Run Docker container `nvcr.io/nvidia/cuda:12.4.0-base-ubuntu22.04` with `--rm`, `--gpus all`, env `CUDA_VISIBLE_DEVICES=0`, running `nvidia-smi`.",
            ["docker", "run"], [["--rm"], ["--gpus all"], ["-e CUDA_VISIBLE_DEVICES=0", "--env CUDA_VISIBLE_DEVICES=0"], ["nvcr.io/nvidia/cuda:12.4.0-base-ubuntu22.04"], ["nvidia-smi"]], "docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=0 nvcr.io/nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi", ordered=["cuda:12.4.0-base-ubuntu22.04", "nvidia-smi"]),
        _make_cli_task("ev_cli_09", "Use `curl` to send an HTTP POST (`-X POST`) with header `Content-Type: application/json` (`-H`) and JSON body `'{\"ok\":true}'` (`-d`) to `http://127.0.0.1:9000/ping`.",
            ["curl"], [["-X POST", "--request POST"], ["Content-Type: application/json"], ["-d {\"ok\":true}", "--data {\"ok\":true}"], ["http://127.0.0.1:9000/ping"]], "curl -X POST -H 'Content-Type: application/json' -d '{\"ok\":true}' http://127.0.0.1:9000/ping"),
        _make_cli_task("ev_cli_10", "Use `find` under `work/` to delete (`-delete`) regular files (`-type f`) matching `*.pyc` with max depth 3 (`-maxdepth 3`).",
            ["find"], [["work/", "work"], ["-maxdepth 3"], ["-type f"], ["-name *.pyc"], ["-delete"]], "find work/ -maxdepth 3 -type f -name '*.pyc' -delete", ordered=["-maxdepth 3", "-delete"]),
    ]
    return train, evals


# =============================================================================
# 5. Domain 4: Concise Algorithmic Math & Logic (20 Tr / 10 Ev)
# =============================================================================
MATH_SYS = (
    "Solve concisely inside <think>...</think> (at most 6 short lines of clean algebra/arithmetic), "
    "then immediately end with <answer>EXACT_INTEGER</answer> and NOTHING after </answer>."
)


def _tribonacci(n: int) -> int:
    a, b, c = 1, 1, 2
    if n <= 1:
        return 1
    if n == 2:
        return 2
    for _ in range(3, n + 1):
        a, b, c = b, c, a + b + c
    return c


def _make_math_task(tid: str, user: str, ans_int: int) -> Dict[str, Any]:
    s_ans = str(ans_int)
    return {
        "id": tid,
        "cat": "concise_math_logic",
        "sys": MATH_SYS,
        "user": user,
        "verifier": lambda s, e=s_ans: verify_concise_math(s, e),
        "ref_solution": f"<think>Exact calculation yields {s_ans}.</think>\n<answer>{s_ans}</answer>",
    }


def _build_math_tasks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train = [
        _make_math_task("tr_math_01", "Compute the exact remainder when sum_{k=1}^{15} (3*k^2 - 2*k + 1) is divided by 101.", sum(3*k*k - 2*k + 1 for k in range(1, 16)) % 101),
        _make_math_task("tr_math_02", "Find the exact remainder when 2^100 is divided by 99.", pow(2, 100, 99)),
        _make_math_task("tr_math_03", "How many integers from 1 to 300 inclusive are divisible by NONE of 2, 3, or 5?", sum(1 for i in range(1, 301) if i % 2 and i % 3 and i % 5)),
        _make_math_task("tr_math_04", "How many binary strings of length 8 contain no two consecutive 1s, AND start with 0 AND end with 0?", sum(1 for x in range(1 << 8) if (x & (x >> 1)) == 0 and (x & 1) == 0 and ((x >> 7) & 1) == 0)),
        _make_math_task("tr_math_05", "In how many distinct ways can you climb a staircase of 10 steps if each move climbs 1, 2, or 3 steps?", _tribonacci(10)),
        _make_math_task("tr_math_06", "Find the exact remainder when 5^64 is divided by 91.", pow(5, 64, 91)),
        _make_math_task("tr_math_07", "What is the sum of all positive divisors of 180?", sum(d for d in range(1, 181) if 180 % d == 0)),
        _make_math_task("tr_math_08", "How many lattice paths from (0,0) to (6,4) move only Right or Up and do NOT pass through (3,2)?", math.comb(10, 4) - math.comb(5, 2) * math.comb(5, 2)),
        _make_math_task("tr_math_09", "Compute Euler's totient phi(360), the number of integers in 1..360 coprime to 360.", sum(1 for i in range(1, 361) if math.gcd(i, 360) == 1)),
        _make_math_task("tr_math_10", "Find the smallest positive integer x such that x ≡ 3 (mod 7) and x ≡ 5 (mod 11).", next(x for x in range(1, 100) if x % 7 == 3 and x % 11 == 5)),
        _make_math_task("tr_math_11", "How many trailing zeros are in 125! (125 factorial)?", sum(125 // (5 ** k) for k in range(1, 6))),
        _make_math_task("tr_math_12", "Find the last two digits (mod 100) of 7^2026.", pow(7, 2026, 100)),
        _make_math_task("tr_math_13", "A sequence has a_0=1, a_1=2, a_n = 2*a_{n-1} - a_{n-2} + 3 for n>=2. Find a_9.", 1 + 9 + 3 * (9 * 8 // 2)),
        _make_math_task("tr_math_14", "How many integers from 1 to 240 inclusive are divisible by 4 or 6, but NOT by 8?", sum(1 for i in range(1, 241) if (i % 4 == 0 or i % 6 == 0) and i % 8 != 0)),
        _make_math_task("tr_math_15", "Compute the exact integer value of C(12, 4) - C(10, 3) + C(8, 2).", math.comb(12, 4) - math.comb(10, 3) + math.comb(8, 2)),
        _make_math_task("tr_math_16", "Find the exact remainder when 11^45 + 13^45 is divided by 17.", (pow(11, 45, 17) + pow(13, 45, 17)) % 17),
        _make_math_task("tr_math_17", "How many 4-digit positive integers (1000..9999) have strictly increasing digits from left to right?", math.comb(9, 4)),
        _make_math_task("tr_math_18", "Find the number of positive integer solutions (x, y, z) to x + y + z = 14.", math.comb(13, 2)),
        _make_math_task("tr_math_19", "What is the exact remainder when 19! is divided by 23?", math.factorial(19) % 23),
        _make_math_task("tr_math_20", "Compute sum_{k=1}^{12} k * 2^(k-1).", sum(k * (2 ** (k - 1)) for k in range(1, 13))),
    ]
    evals = [
        _make_math_task("ev_math_01", "Compute the exact remainder when sum_{k=1}^{14} (2*k^2 + 3*k - 1) is divided by 97.", sum(2*k*k + 3*k - 1 for k in range(1, 15)) % 97),
        _make_math_task("ev_math_02", "Find the exact remainder when 3^80 is divided by 77.", pow(3, 80, 77)),
        _make_math_task("ev_math_03", "How many integers from 1 to 420 inclusive are divisible by NONE of 2, 3, or 7?", sum(1 for i in range(1, 421) if i % 2 and i % 3 and i % 7)),
        _make_math_task("ev_math_04", "How many binary strings of length 9 contain no two consecutive 1s, AND start with 1 AND end with 0?", sum(1 for x in range(1 << 9) if (x & (x >> 1)) == 0 and (x & 1) == 0 and ((x >> 8) & 1) == 1)),
        _make_math_task("ev_math_05", "In how many distinct ways can you climb a staircase of 11 steps if each move climbs 1, 2, or 3 steps?", _tribonacci(11)),
        _make_math_task("ev_math_06", "Find the exact remainder when 7^50 is divided by 65.", pow(7, 50, 65)),
        _make_math_task("ev_math_07", "How many lattice paths from (0,0) to (5,5) move only Right or Up and do NOT pass through (2,3)?", math.comb(10, 5) - math.comb(5, 2) * math.comb(5, 3)),
        _make_math_task("ev_math_08", "Find the smallest positive integer x such that x ≡ 4 (mod 9) and x ≡ 2 (mod 13).", next(x for x in range(1, 200) if x % 9 == 4 and x % 13 == 2)),
        _make_math_task("ev_math_09", "How many trailing zeros are in 150! (150 factorial)?", sum(150 // (5 ** k) for k in range(1, 6))),
        _make_math_task("ev_math_10", "Compute Euler's totient phi(420), the number of integers in 1..420 coprime to 420.", sum(1 for i in range(1, 421) if math.gcd(i, 420) == 1)),
    ]
    return train, evals


def build_rlvr_suites_v125() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns strictly disjoint 80 Train (interleaved 4-domain batches!) and 40 Held-Out Eval tasks."""
    tr_t, ev_t = _build_tool_tasks()
    tr_p, ev_p = _build_py_tasks()
    tr_c, ev_c = _build_cli_tasks()
    tr_m, ev_m = _build_math_tasks()

    # Interleave 4 domains strictly: every 4-step grad_accum batch has 1 tool + 1 py + 1 cli + 1 math!
    train_interleaved: List[Dict[str, Any]] = []
    for i in range(len(tr_t)):
        train_interleaved.extend([tr_t[i], tr_p[i], tr_c[i], tr_m[i]])

    eval_interleaved: List[Dict[str, Any]] = []
    for i in range(len(ev_t)):
        eval_interleaved.extend([ev_t[i], ev_p[i], ev_c[i], ev_m[i]])

    return train_interleaved, eval_interleaved
