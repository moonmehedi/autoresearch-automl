"""Live monitoring board for the Moon-Tune experiment (both PCs). Standard library only.

    .venv/bin/python scripts/dashboard.py            then open http://127.0.0.1:8765
    (options: --port 8765 --host 127.0.0.1; for the network: --host 0.0.0.0 --public)

Shows: both GPUs (memory per process, utilisation, who uses them), the training worker, every run's progress
(trials, budget, best, failures, sources, agent activity), the current trial, a best-so-far chart, the run plan
C -> D -> A with time estimates, alerts, the LLM server and disk. Refreshes every 15 s; the NanoChat PC is
queried over SSH every 30 s.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
RUNS = DATA / "runs"
PLAN = [("agent_fixed", "Arm C"), ("agent_decide", "Arm D"), ("cma_es", "Arm A")]
REMOTE_PS = "moontune_board.ps1"          # in the SSH user's home folder on the NanoChat PC
PS = r"""
$o = @{}
$g = (nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits) -split ','
$o.name=$g[0].Trim(); $o.used_mb=[int]$g[1]; $o.total_mb=[int]$g[2]; $o.util=[int]$g[3]; $o.temp=[int]$g[4]; $o.power=[double]$g[5]
$m = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty CounterSamples | Where-Object CookedValue -gt 150MB
$u = Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty CounterSamples
$procs = @()
foreach ($s in $m) { if ($s.InstanceName -match 'pid_(\d+)') { $k=[int]$matches[1]; $p = Get-CimInstance Win32_Process -Filter "ProcessId=$k" -ErrorAction SilentlyContinue
  $own = '?'; if ($p) { try { $own = (Invoke-CimMethod -InputObject $p -MethodName GetOwner).User } catch {} }
  $ut = ($u | Where-Object { $_.InstanceName -match "pid_$k" } | Measure-Object CookedValue -Sum).Sum
  $ours = $false; if ($p -and ($p.CommandLine -like '*gpu_guard*' -or $p.CommandLine -like '*moon-tune*' -or $p.CommandLine -like '*moon_tune*')) { $ours = $true }
  $procs += @{pid=$k; name=$(if ($p) {$p.Name} else {'?'}); user=$own; mem_gb=[math]::Round($s.CookedValue/1GB,2); util=[math]::Round($ut,0); ours=$ours} } }
$o.procs = $procs
$os = Get-CimInstance Win32_OperatingSystem
$o.ram_free_gb=[math]::Round($os.FreePhysicalMemory/1MB,1); $o.ram_total_gb=[math]::Round($os.TotalVisibleMemorySize/1MB,1)
$o.cpu = [int](Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
$o.disk_e_gb = [int]((Get-PSDrive E).Free/1GB)
$o.task = (Get-ScheduledTask -TaskName moontune-worker -ErrorAction SilentlyContinue).State.ToString()
$o.now = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
$act = (Get-ScheduledTask -TaskName moontune-worker -ErrorAction SilentlyContinue).Actions[0].Arguments
if ($act -match '"+([^"]+)\\data\\worker\\run_worker\.cmd') {
  $cur = Get-ChildItem (Join-Path $matches[1] 'data\remote_trials\*\*') -Directory -ErrorAction SilentlyContinue | Sort-Object CreationTime -Descending | Select-Object -First 1
  if ($cur) {
    $o.trial_dir = $cur.Parent.Name + '/' + $cur.Name
    $o.trial_started = [DateTimeOffset]::new($cur.CreationTimeUtc).ToUnixTimeMilliseconds() / 1000.0
    $sf = Join-Path $cur.FullName 'steps.jsonl'
    if (Test-Path $sf) { $o.last_step = [string](Get-Content $sf -Tail 1) }
    $o.has_ckpt_final = [bool](Get-ChildItem (Join-Path $cur.FullName 'checkpoints\final_*') -ErrorAction SilentlyContinue)
  } } 
$o | ConvertTo-Json -Depth 4 -Compress
"""

STATE = {"remote": {"error": "not queried yet"}, "remote_t": 0}


def env() -> dict:
    out = {}
    f = REPO / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def ssh_base() -> list[str]:
    """Host and key come from the git-ignored .env (ADMIN_SSH_HOST, ADMIN_SSH_KEY): nothing personal in git."""
    e = env()
    return ["ssh", "-i", e.get("ADMIN_SSH_KEY", ""), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            e.get("ADMIN_SSH_HOST", "")]


def poll_remote():
    import tempfile
    SSH = ssh_base()
    if not SSH[-1]:
        STATE["remote"] = {"error": "set ADMIN_SSH_HOST and ADMIN_SSH_KEY in moon-tune/.env"}
        return
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False) as t:
        t.write(PS)
    subprocess.run(["scp", "-q", "-i", SSH[2], "-o", "BatchMode=yes", t.name, f"{SSH[-1]}:{REMOTE_PS}"], timeout=60)
    Path(t.name).unlink(missing_ok=True)
    while True:
        try:
            p = subprocess.run(SSH + [f"powershell -NoProfile -ExecutionPolicy Bypass -File {REMOTE_PS}"],
                               capture_output=True, text=True, timeout=60)
            line = next((l for l in p.stdout.splitlines() if l.startswith("{")), None)
            STATE["remote"] = json.loads(line) if line else {"error": (p.stderr or p.stdout)[-300:] or "no answer"}
        except Exception as e:  # noqa: BLE001
            STATE["remote"] = {"error": str(e)}
        STATE["remote_t"] = time.time()
        time.sleep(15)


def local_gpu() -> dict:
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split(",")
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        procs = []
        for a in apps:
            pid, mem = [x.strip() for x in a.split(",")]
            ps = subprocess.run(["ps", "-o", "user=,comm=,args=", "-p", pid], capture_output=True, text=True).stdout.split(None, 2)
            user, comm = (ps[0], ps[1]) if len(ps) >= 2 else ("?", "?")
            procs.append({"pid": int(pid), "name": comm, "user": user, "mem_gb": round(int(mem) / 1024, 2),
                          "ours": user == "moon" and ("VLLM" in comm or "python" in comm)})
        return {"name": g[0].strip(), "used_mb": int(g[1]), "total_mb": int(g[2]), "util": int(g[3]), "temp": int(g[4]),
                "power": float(g[5]), "procs": sorted(procs, key=lambda p: -p["mem_gb"])}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def run_info(arm: str) -> dict:
    run = RUNS / arm / "seed_0"
    f = run / "trials.jsonl"
    rec = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    ok = [r for r in rec if r["status"] == "ok"]
    best, curve, b, used = None, [], None, 0.0
    for r in rec:
        used += (r.get("budget_cost") or 0) / 3600
        if r["status"] == "ok" and (b is None or r["val_bpb"] < b):
            b = r["val_bpb"]
        if b is not None:
            curve.append([round(used, 3), b])
    if ok:
        best = min(ok, key=lambda r: r["val_bpb"])
    statuses, sources = {}, {}
    agent = {"analyst_sessions": 0, "strategist_sessions": 0, "tool_calls": 0, "prompt_tokens": 0,
             "agent_seconds": 0.0, "run_python": 0, "notes_writes": 0, "errors": 0}
    for r in rec:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        sources[r["source"]] = sources.get(r["source"], 0) + 1
        for role, s in (r.get("agents") or {}).items():
            if not isinstance(s, dict) or "n_tool_calls" not in s:
                continue
            agent[f"{role}_sessions"] = agent.get(f"{role}_sessions", 0) + 1
            agent["tool_calls"] += s.get("n_tool_calls") or 0
            agent["prompt_tokens"] += s.get("prompt_tokens") or 0
            agent["agent_seconds"] += s.get("seconds") or 0
            agent["errors"] += 1 if s.get("error") else 0
    logs = run / "agent_logs"
    if logs.exists():
        for lf in logs.glob("*.json"):
            t = lf.read_text(errors="replace")
            agent["run_python"] += t.count('"name": "run_python"')
            agent["notes_writes"] += t.count('"name": "write_notes"')
    claimed = list((DATA / "queue" / "claimed").glob(f"{arm}_seed0__*.json"))
    pending = list((DATA / "queue" / "pending").glob(f"{arm}_seed0__*.json"))
    current = None
    if claimed:
        j = json.loads(claimed[0].read_text())
        current = {"trial": j["trial"], "state": "training on worker", "since_s": round(time.time() - claimed[0].stat().st_mtime),
                   "config": j["config"]}
    elif pending:
        current = {"trial": pending[0].stem.split("__")[1], "state": "waiting for worker",
                   "since_s": round(time.time() - pending[0].stat().st_mtime)}
    elif (run / "supervisor.pid").exists():
        current = {"trial": f"trial_{len(rec):04d}", "state": "agents thinking / preparing", "since_s": None}
    wall = sum(r.get("wall_seconds") or 0 for r in rec) + agent["agent_seconds"]
    rate = (wall / 3600) / used if used > 0 else None          # wall hours per budget hour
    findings = run / "notes" / "findings.md"
    last = [{k: r.get(k) for k in ("trial_id", "source", "status", "val_bpb", "num_steps", "peak_vram_gb", "reason",
                                   "tok_per_sec", "wall_seconds")}
            | {"free_gb": (r.get("machine") or {}).get("gpu_free_at_start_gb"), "cfg": r["config"]} for r in rec]
    return {"arm": arm, "exists": run.exists(), "done": (run / "DONE").exists(), "running": (run / "supervisor.pid").exists(),
            "trials": len(rec), "budget_h": round(used, 2), "best": best["val_bpb"] if best else None,
            "best_trial": best["trial_id"] if best else None, "statuses": statuses, "sources": sources,
            "agent": agent, "current": current, "curve": curve, "last": last[::-1],
            "eta_h": round((10 - used) * rate, 1) if rate and not (run / "DONE").exists() else None,
            "findings": findings.read_text()[:2500] if findings.exists() else "",
            "walls": [r.get("wall_seconds") or 0 for r in rec]}


def live_trial(rem: dict, runs: list[dict]) -> dict:
    """Phase and timer of the trial on the worker, and when the agents (vLLM PC) run next."""
    out = {"budget_s": 300}
    run = next((r for r in runs if r["running"]), None)
    if run is None:
        return out | {"phase": "no run active"}
    out["arm"], out["label"] = run["arm"], run["label"]
    cur = run["current"] or {}
    out["trial"] = cur.get("trial")
    try:
        n = int(str(cur.get("trial") or "").split("_")[-1])   # index of the trial in progress
    except ValueError:
        n = run["trials"]
    if cur.get("state") == "agents thinking / preparing":
        out["phase"] = "agents working on the vLLM PC (Analyst / Strategist)"
    elif cur.get("state") == "waiting for worker":
        out["phase"] = "queued, waiting for the worker"
    elif cur.get("state") == "training on worker":
        td = rem.get("trial_dir") or ""
        same = td.endswith(cur.get("trial") or "?")
        step = None
        ls = rem.get("last_step")
        if isinstance(ls, dict):                          # PowerShell 5.1 may wrap strings as objects
            ls = ls.get("value")
        if same and ls:
            try:
                step = json.loads(ls)
            except ValueError:
                step = None
        if not same or step is None:
            out["phase"] = "starting: loading data, building and compiling the model"
            if same and rem.get("trial_started"):
                out["phase_s"] = round(rem["now"] - rem["trial_started"])
        else:
            tt = float(step.get("train_time") or 0)
            stale = rem["now"] - float(step.get("wall") or rem["now"])
            if step.get("progress", 0) >= 0.999 or tt >= 299:
                out["phase"] = ("uploading checkpoints to this PC" if rem.get("has_ckpt_final") else
                                "training done: final evaluation (val_bpb) and saving")
                out["train_s"] = 300
            else:
                out["phase"] = "training"
                out["train_s"] = round(min(300, tt + max(0, stale)), 1)
            out["step"], out["loss"] = step.get("step"), step.get("smooth_loss")
    # when do the agents run next?
    walls = [t for t in run.get("walls", []) if t > 60][-8:]
    per_trial = sum(walls) / len(walls) if walls else 380
    left_now = per_trial - (out.get("train_s") or 0) - 60 if out.get("phase") == "training" else per_trial / 2
    if run["arm"] == "cma_es":
        out["agents"] = "Arm A has no agents: the vLLM PC is not used"
    elif n < 10:
        k = 9 - n                                        # trials still to finish after this one
        eta = max(0, left_now) + k * per_trial
        out["agents"] = (f"warm-up: agents start after trial 9 finishes ({k} more trial(s) after this one), "
                         f"in about {eta / 60:.0f} min")
    else:
        nxt = n + 1
        if run["arm"] == "agent_fixed":
            while (nxt - 10) % 3:
                nxt += 1
            strat = f"Strategist next chooses trial {nxt}"
        else:
            strat = f"Strategist decides trial {nxt}"
        out["agents"] = (f"Analyst runs as soon as this trial finishes (in about {max(0, left_now) / 60:.0f} min); "
                         f"{strat}")
    return out


def llm() -> dict:
    e = env()
    t0 = time.time()
    try:
        req = urllib.request.Request(e.get("VLLM_BASE_URL", "") + "/models",
                                     headers={"Authorization": "Bearer " + e.get("VLLM_API_KEY", "")})
        d = json.loads(urllib.request.urlopen(req, timeout=10).read())
        return {"ok": True, "model": d["data"][0]["id"], "ms": round((time.time() - t0) * 1000)}
    except Exception as ex:  # noqa: BLE001
        return {"ok": False, "error": str(ex)[:200]}


def status() -> dict:
    runs = [run_info(a) | {"label": l} for a, l in PLAN]
    w = DATA / "queue" / "worker.json"
    worker = json.loads(w.read_text()) if w.exists() else {}
    if worker:
        worker["age_s"] = round(time.time() - worker.get("seen", 0))
    alerts = []
    if worker and worker["age_s"] > 1200:
        alerts.append(f"Worker silent for {worker['age_s'] // 60} min")
    for r in runs:
        st = r["last"][:3]
        if len(st) == 3 and all(x["status"] != "ok" for x in st):
            alerts.append(f"{r['label']}: last 3 trials failed")
        if r["current"] and r["current"].get("since_s") and r["current"]["state"] == "training on worker" and r["current"]["since_s"] > 1500:
            alerts.append(f"{r['label']}: trial running > 25 min")
        if r["agent"]["errors"]:
            alerts.append(f"{r['label']}: {r['agent']['errors']} agent session(s) with errors")
    rem = STATE["remote"]
    for p in rem.get("procs", []) or []:
        if not p.get("ours") and p.get("util", 0) > 20:
            alerts.append(f"NanoChat PC: another program ({p['name']}, {p['user']}) uses {p['util']}% GPU and {p['mem_gb']} GB: trials slower/noisier")
    l = llm()
    if not l["ok"] and any(r["running"] and r["arm"] != "cma_es" for r in runs):
        alerts.append("LLM server not answering (agent arm running)")
    sup = subprocess.run(["pgrep", "-f", "moon_tune.cli start"], capture_output=True).returncode == 0
    if not sup and not all(r["done"] for r in runs):
        alerts.append("No run supervisor active")
    free = shutil.disk_usage(REPO).free / 2**30
    if free < 100:
        alerts.append(f"Disk low: {free:.0f} GB")
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "local_gpu": local_gpu(), "remote": rem,
            "live": live_trial(rem, runs),
            "remote_age_s": round(time.time() - STATE["remote_t"]), "worker": worker, "runs": runs, "llm": l,
            "disk_free_gb": round(free), "supervisor": sup, "alerts": alerts}


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Moon-Tune board</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:#f6f7f9;color:#222}
h1{font-size:20px;margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:12px 14px}
.card h2{font-size:15px;margin:0 0 8px} table{border-collapse:collapse;width:100%;font-size:12.5px}
td,th{padding:3px 6px;border-bottom:1px solid #eee;text-align:left;vertical-align:top} th{color:#555;font-weight:600}
.bar{height:16px;background:#e9ecef;border-radius:4px;position:relative;overflow:hidden;margin:4px 0}
.seg{height:100%;position:absolute;top:0} .ours{background:#2f6db5} .other{background:#e07b39} .tiny{font-size:12px;color:#555}
.ok{color:#2e7d32;font-weight:600} .bad{color:#c62828;font-weight:600} .warn{color:#b26a00;font-weight:600}
.alert{background:#fdecea;border:1px solid #f5c2c0;color:#8a1c1c;padding:6px 10px;border-radius:6px;margin:4px 0;font-size:13px}
.good{background:#e8f5e9;border:1px solid #b9dfbb;color:#1b5e20;padding:6px 10px;border-radius:6px;font-size:13px}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:#eee;margin-right:4px}
pre{white-space:pre-wrap;font-size:12px;max-height:220px;overflow:auto;background:#fafafa;padding:6px;border-radius:6px}
</style></head><body>
<h1>Moon-Tune monitoring board</h1><div class="sub" id="sub">loading...</div>
<div id="alerts"></div>
<div class="grid" id="top"></div>
<div id="runs" style="margin-top:12px;display:grid;gap:12px"></div>
<script>
const f=(x,d=4)=>x==null?'-':(typeof x=='number'?x.toFixed(d):x);
const dur=s=>s==null?'-':(s<90?s+' s':(s<5400?Math.round(s/60)+' min':(s/3600).toFixed(1)+' h'));
function gpuCard(title,g,extra){
  if(!g||g.error) return `<div class="card"><h2>${title}</h2><span class="bad">${g?g.error:'no data'}</span></div>`;
  const tot=g.total_mb/1024; let ours=0, other=0;
  (g.procs||[]).forEach(p=>{ if(p.ours) ours+=p.mem_gb; else other+=p.mem_gb; });
  const used=g.used_mb/1024, unattributed=Math.max(0,used-ours-other); other+=unattributed;
  const rows=(g.procs||[]).slice(0,8).map(p=>`<tr><td>${p.ours?'<b>ours</b>':'other'}</td><td>${p.name}</td><td>${p.user}</td><td>${p.mem_gb.toFixed(1)} GB</td><td>${p.util!=null?p.util+'%':''}</td></tr>`).join('');
  return `<div class="card"><h2>${title}</h2><div class="tiny">${g.name} &middot; ${g.temp} &deg;C &middot; ${Math.round(g.power)} W</div>
  <div>Memory: <b>${used.toFixed(1)}</b> / ${tot.toFixed(1)} GB &nbsp; Utilisation: <b>${g.util}%</b></div>
  <div class="bar"><div class="seg ours" style="left:0;width:${100*ours/tot}%"></div><div class="seg other" style="left:${100*ours/tot}%;width:${100*other/tot}%"></div></div>
  <div class="tiny"><span style="color:#2f6db5">&#9632;</span> ours ${ours.toFixed(1)} GB &nbsp; <span style="color:#e07b39">&#9632;</span> other users / system ${other.toFixed(1)} GB &nbsp; free ${(tot-used).toFixed(1)} GB</div>
  ${extra||''}<table><tr><th></th><th>process</th><th>user</th><th>GPU mem</th><th>GPU %</th></tr>${rows}</table></div>`;
}
function chart(runs){
  const cols={agent_fixed:'#C76B12',agent_decide:'#6A3D9A',cma_es:'#2E7D32'};
  let pts=runs.flatMap(r=>r.curve.map(c=>c[1])); if(!pts.length) return '<div class="tiny">no successful trial yet</div>';
  const lo=Math.min(...pts)-0.005, hi=Math.max(...pts)+0.005, W=520,H=200,P=40;
  const X=h=>P+(W-P-10)*h/10, Y=v=>10+(H-30)*(v-lo)/(hi-lo);
  let s=`<svg width="${W}" height="${H}" style="background:#fff"><line x1="${P}" y1="${H-20}" x2="${W-10}" y2="${H-20}" stroke="#999"/><line x1="${P}" y1="10" x2="${P}" y2="${H-20}" stroke="#999"/>`;
  for(let h=0;h<=10;h+=2) s+=`<text x="${X(h)}" y="${H-5}" font-size="10" text-anchor="middle">${h}h</text>`;
  [lo,(lo+hi)/2,hi].forEach(v=>s+=`<text x="${P-4}" y="${Y(v)+3}" font-size="10" text-anchor="end">${v.toFixed(3)}</text>`);
  runs.forEach(r=>{ if(!r.curve.length) return; let d=r.curve.map((c,i)=>(i?'L':'M')+X(c[0])+','+Y(c[1])).join(' ');
    s+=`<path d="${d}" fill="none" stroke="${cols[r.arm]}" stroke-width="2"/><text x="${X(r.curve.at(-1)[0])+4}" y="${Y(r.curve.at(-1)[1])}" font-size="11" fill="${cols[r.arm]}">${r.label}</text>`; });
  return s+'</svg><div class="tiny">best val_bpb so far (lower = better) vs. training budget used</div>';
}
const HP=[['DEPTH','depth'],['ASPECT_RATIO','aspect'],['HEAD_DIM','head_dim'],['WINDOW_PATTERN','window'],
  ['TOTAL_BATCH_SIZE','total_batch'],['DEVICE_BATCH_SIZE','dev_batch'],['MATRIX_LR','matrix_lr'],['EMBEDDING_LR','emb_lr'],
  ['UNEMBEDDING_LR','unemb_lr'],['SCALAR_LR','scalar_lr'],['WEIGHT_DECAY','wd'],['WARMUP_RATIO','warmup'],
  ['WARMDOWN_RATIO','warmdown'],['FINAL_LR_FRAC','final_lr']];
const SORT={};
function cell(v){ if(v==null) return '-'; if(typeof v!='number') return v; if(Number.isInteger(v)) return v>=65536?(v/1024)+'k':v; return Math.abs(v)<0.01?v.toExponential(2):v.toFixed(4).replace(/0+$/,'').replace(/\.$/,''); }
function trialTable(r){
  const key=SORT[r.arm]||['trial_id',1]; let t=[...r.last];
  const get=(x,k)=>k.startsWith('cfg.')?x.cfg[k.slice(4)]:x[k];
  t.sort((a,b)=>{const A=get(a,key[0]),B=get(b,key[0]); if(A==null) return 1; if(B==null) return -1; return (A>B?1:A<B?-1:0)*key[1];});
  const cols=[['trial_id','#'],['source','source'],['status','status'],['val_bpb','val_bpb'],['num_steps','steps'],['peak_vram_gb','VRAM GB'],['free_gb','GPU free at start'],...HP.map(h=>['cfg.'+h[0],h[1]])];
  const head=cols.map(c=>`<th style="cursor:pointer;white-space:nowrap" onclick="sortBy('${r.arm}','${c[0]}')">${c[1]}${key[0]==c[0]?(key[1]>0?' &#9650;':' &#9660;'):''}</th>`).join('');
  const body=t.map(x=>{const bg=x.trial_id===r.best_trial?'#e8f5e9':(x.status!='ok'?'#fdecea':'');
    return `<tr style="background:${bg}"><td>${x.trial_id}</td><td>${x.source}</td><td class="${x.status=='ok'?'ok':'bad'}">${x.status}</td><td>${f(x.val_bpb)}</td><td>${f(x.num_steps,0)}</td><td>${f(x.peak_vram_gb,1)}</td><td>${f(x.free_gb,1)}</td>${HP.map(h=>`<td>${cell(x.cfg[h[0]])}</td>`).join('')}</tr>`;}).join('');
  return `<div style="overflow:auto;max-height:420px;margin-top:6px"><table style="font-size:12px;white-space:nowrap"><tr>${head}</tr>${body}</table></div>
   <div class="tiny">all ${t.length} trials &middot; click a column to sort &middot; green = best, red = failed (oom = model did not fit in GPU memory)</div>`;
}
function sortBy(arm,k){ const c=SORT[arm]; SORT[arm]=[k, c&&c[0]==k?-c[1]:(k=='val_bpb'||k=='trial_id'?1:-1)]; render(); }
let LAST=null;
function runCard(r){
  const st=r.done?'<span class="ok">done</span>':(r.running?'<span class="warn">running</span>':(r.exists?'stopped':'<span class="tiny">waiting in plan</span>'));
  const stat=Object.entries(r.statuses).map(([k,v])=>`<span class="pill">${k} ${v}</span>`).join('');
  const src=Object.entries(r.sources).map(([k,v])=>`<span class="pill">${k} ${v}</span>`).join('');
  const a=r.agent; const cur=r.current?`<div>Now: <b>${r.current.trial}</b> ${r.current.state} ${r.current.since_s!=null?'('+dur(r.current.since_s)+')':''}</div>`:'';
  const rows=trialTable(r);
  return `<div class="card"><h2>${r.label} (${r.arm}, seed 0): ${st}</h2>
  <div>Trials <b>${r.trials}</b> &middot; budget <b>${r.budget_h}</b> / 10 h &middot; best <b>${f(r.best)}</b> (trial ${r.best_trial??"-"}) ${r.eta_h!=null?'&middot; ~'+r.eta_h+' h left':''}</div>
  <div class="bar"><div class="seg ours" style="left:0;width:${Math.min(100,r.budget_h*10)}%"></div></div>${cur}
  <div class="tiny">status: ${stat||'-'} &nbsp; source: ${src||'-'}</div>
  ${r.arm!='cma_es'?`<div class="tiny">agents: Analyst ${a.analyst_sessions} sessions, Strategist ${a.strategist_sessions}; ${a.tool_calls} tool calls, ${a.run_python} run_python, ${a.notes_writes} note writes, ${(a.prompt_tokens/1e6).toFixed(2)} M prompt tokens, ${dur(Math.round(a.agent_seconds))} agent time, ${a.errors} errors</div>`:''}
  ${rows}
  ${r.findings?`<details><summary class="tiny">Analyst findings.md</summary><pre>${r.findings.replace(/</g,'&lt;')}</pre></details>`:''}</div>`;
}
async function tick(){
  let s; try{ s=await (await fetch('/api/status')).json(); }catch(e){ document.getElementById('sub').textContent='board server not reachable'; return; }
  LAST=s; render();
}
function render(){
  const s=LAST; if(!s) return;
  document.getElementById('sub').textContent=`updated ${s.time} · NanoChat PC data ${s.remote_age_s}s old · disk free here ${s.disk_free_gb} GB · supervisor ${s.supervisor?'active':'NOT active'}`;
  document.getElementById('alerts').innerHTML=s.alerts.length?s.alerts.map(a=>`<div class="alert">&#9888; ${a}</div>`).join(''):'<div class="good">&#10003; no alerts</div>';
  const w=s.worker||{}, rem=s.remote||{};
  const wk=`<div class="tiny">worker task: <b>${rem.task||'?'}</b> · last asked for work ${dur(w.age_s)} ago · RAM free ${rem.ram_free_gb}/${rem.ram_total_gb} GB · CPU ${rem.cpu}% · disk E: ${rem.disk_e_gb} GB free</div>`;
  const l=s.llm; const lk=`<div class="tiny">LLM server: ${l.ok?'<span class="ok">up</span> '+l.model+' ('+l.ms+' ms)':'<span class="tiny">stopped</span> (it runs only during Arms C/D and frees its GPU memory otherwise)'}</div>`;
  const plan=s.runs.map(r=>`<span class="pill">${r.label}: ${r.done?'done':(r.running?'running':(r.exists?'stopped':'next'))}</span>`).join(' &rarr; ');
  const L=s.live||{}; const pct=L.train_s!=null?Math.min(100,100*L.train_s/300):0;
  const live=`<div class="card"><h2>Now on the training PC</h2>
   <div><b>${L.label||''} ${L.trial||''}</b> &middot; ${L.phase||'-'} ${L.phase_s!=null?'('+dur(L.phase_s)+')':''}</div>
   ${L.train_s!=null?`<div style="font-size:22px;margin:6px 0"><b>${Math.floor(L.train_s/60)}:${String(Math.round(L.train_s%60)).padStart(2,'0')}</b> / 5:00 training &nbsp;<span class="tiny">${Math.max(0,Math.round(300-L.train_s))} s left</span></div>
   <div class="bar" style="height:22px"><div class="seg ours" style="left:0;width:${pct}%"></div></div>
   <div class="tiny">step ${L.step??'-'} &middot; training loss ${f(L.loss,3)}</div>`:''}
   <div style="margin-top:8px"><b>vLLM PC (agents):</b> ${L.agents||'-'}</div>
   <div class="tiny" style="margin-top:4px">A trial: start-up and compile (~30-60 s) &rarr; 5:00 training &rarr; evaluation (~20 s) &rarr; upload. Too-big models stop with out-of-memory in seconds.</div></div>`;
  document.getElementById('top').innerHTML=live+gpuCard('NanoChat PC: training GPU',rem,wk)+gpuCard('vLLM PC (this PC): LLM GPU',s.local_gpu,lk)
    +`<div class="card"><h2>Plan and progress</h2><div>${plan}</div><div style="margin-top:8px">${chart(s.runs)}</div></div>`;
  document.getElementById('runs').innerHTML=s.runs.map(runCard).join('');
}
tick(); setInterval(tick,5000);
</script></body></html>"""


PUBLIC = False                      # --public: anonymise other people's processes (board visible on the network)
_cache = {"t": 0.0, "body": b""}
_cache_lock = threading.Lock()


def _anonymise(s: dict) -> dict:
    """Public view: no user names, account names or program names of anyone else on either PC."""
    for g in (s.get("local_gpu") or {}, s.get("remote") or {}):
        for p in g.get("procs") or []:
            p["user"] = "our run" if p.get("ours") else "other user"
            if not p.get("ours"):
                p["name"] = "other program"
            p.pop("pid", None)
    if isinstance(s.get("worker"), dict):
        s["worker"].pop("hostname", None)
    s["alerts"] = [re.sub(r"another program \([^)]*\)", "another program", a) for a in s.get("alerts") or []]
    return s


def status_json() -> bytes:
    with _cache_lock:                  # at most one status() every 3 s, however many people watch
        if time.time() - _cache["t"] > 3:
            st = status()
            _cache["body"] = json.dumps(_anonymise(st) if PUBLIC else st).encode()
            _cache["t"] = time.time()
        return _cache["body"]


class H(BaseHTTPRequestHandler):
    """Read-only: answers GET / and GET /api/status, nothing else (other methods get 501 from the base class)."""
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/status":
            body, ctype = status_json(), "application/json"
        elif path in ("/", "/index.html"):
            body, ctype = HTML.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from the network")
    ap.add_argument("--public", action="store_true", help="hide other people's user/program names")
    a = ap.parse_args()
    PUBLIC = a.public
    threading.Thread(target=poll_remote, daemon=True).start()
    print(f"Moon-Tune board on http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
