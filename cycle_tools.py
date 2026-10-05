#!/usr/bin/env python3
"""cycle_tools.py — 세대 닫기 · 다음 세대 계획. main_submit.sh cycle 이 부른다 (로그인 노드).

  python cycle_tools.py close --gen K --alive FILE      # 세대 K 를 닫는다 (FILE = 살아 있는 내 잡 번호, 한 줄에 하나)
  python cycle_tools.py plan  --gen K                   # 세대 K 의 계획 → $Q/gen/K/plan.tsv, $Q/max_inflight
  python cycle_tools.py attempts T00001                 # 한 반응의 시도 기록 해석
  python cycle_tools.py stale --gen K --alive FILE      # SPEC_D1_FIX1 §2 잔재 규칙 (설정·스크립트·환경이 바뀌었으면)
  python cycle_tools.py adopt-pilot                     # SPEC_D1_FIX1 §2 끝난 파일럿 D1 행을 그대로 채택 (done + 정리 대기)

세대 닫기 (돌고 있는 d1w/d1c 잡이 없을 때만 — 셸이 qstat 으로, 여기서 하트비트로 다시 확인)
  claim 이 남은 반응 = 벽시계(48시간)에 잘렸거나 노드가 죽은 반응. 반응마다:
    - 시도 기록(attempts/<T>)에 끝 줄을 쓴다: 마지막 하트비트 시각, 그 시도 동안 새 계산 출력이 생겼는지
    - claim 을 지운다 (다음 세대가 바로 이어 받는다). 살아 있는 잡(long 큐 등)의 claim 은 건드리지 않는다
    - 정리 잠금(.packlock)이 남았으면 지운다 (잡이 다 끝났으니 정리하던 프로세스도 없다)
    - 진전 없는 시도가 연달아 PARK_AFTER 번(각 PARK_MIN_H 시간 이상)이면 parked/<T> — 계산 하나가
      48시간보다 길다는 뜻이다. 다음 세대에서 빼고 long 큐(120시간) 후보로 보고한다.
  worker 등록부(workers/)는 gen/K/workers.tsv 한 파일로 요약하고 지운다 (파일 수 절약).

다음 세대 계획
  남은 반응 = tasks.csv − done − failed − parked − 거둔 것. 크기 구간(config run.bands)마다
  노드 수 = ⌈남은 반응 / 칸 수⌉. /scratch 파일 수가 모두를 한꺼번에 받을 수 없으면 동시 상한 M 을 정하고
  노드를 구간별 남은 반응 비율로 나눈다(칸이 비면 같은 구간의 다음 반응을 잡는다).
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, re, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger as LG  # noqa: E402

STALE_AGE_S = int(os.environ.get("STALE_AGE_S", 900))   # worker 와 같은 값 (시험에서 줄인다)
ALIVE_AGE_S = int(os.environ.get("ALIVE_AGE_S", 300))   # worker 는 하트비트(workers/<잡>.alive)를 2분마다 갱신한다
PARK_AFTER = 2          # 진전 없는 시도가 이만큼 연달아 나오면 park
PARK_MIN_H = float(os.environ.get("D1_PARK_MIN_H", 24))   # 그 시도들이 각각 이 시간 이상 돌았어야 한다 (짧게 돌다 잘린 것은 세지 않는다)
NO_PROGRESS_SLACK_S = 60
MAX_RUN = 800           # normal 큐 사용자 한도 (qstat -Qf normal: max_run u:800, max_queued u:1000)
MAX_QUEUED = 1000


def kv(line: str) -> dict:
    return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p) | {"_ev": line.split()[0] if line.split() else ""}


def parse_attempts(path: Path) -> list[dict]:
    """시도 목록: [{start, deadline, job, end, reason, rc, progress}] (시간 순)."""
    out: list[dict] = []
    if not path.is_file():
        return out
    cur = None
    for line in path.read_text().splitlines():
        d = kv(line)
        if d["_ev"] == "start":
            cur = {"start": int(d.get("t", 0)), "deadline": int(d.get("deadline", 0) or 0), "job": d.get("job", ""),
                   "gen": d.get("gen", ""), "end": None, "reason": None, "rc": None, "progress": None}
            out.append(cur)
        elif d["_ev"] == "end":
            # 끝 줄은 가장 최근의 열린 시도에 붙인다 (같은 잡의 것이 있으면 그것)
            tgt = None
            for a in reversed(out):
                if a["end"] is None and (not d.get("job") or a["job"] == d.get("job")):
                    tgt = a; break
            if tgt is None:
                tgt = next((a for a in reversed(out) if a["end"] is None), None)
            if tgt is None:
                continue
            tgt["end"] = int(d.get("t", 0))
            tgt["reason"] = d.get("reason") or ("rc=" + d["rc"] if "rc" in d else "")
            tgt["rc"] = d.get("rc")
    return out


def progress_log(jd: Path) -> list[tuple[int, int]]:
    """worker 의 heartbeat 가 덧붙인 진척 기록 ($JD/.progress: "시각 끝난계산수" 한 줄씩)."""
    out = []
    p = jd / ".progress"
    if p.is_file():
        for line in p.read_text(errors="replace").splitlines():
            q = line.split()
            if len(q) == 2 and q[0].isdigit() and q[1].isdigit():
                out.append((int(q[0]), int(q[1])))
    return out


def attempt_progress(a: dict, log: list[tuple[int, int]]) -> int | None:
    """그 시도 동안 늘어난 끝난 계산 수. 시도 안에 기록이 둘 미만이면 모른다(None)."""
    if a["end"] is None:
        return None
    pts = [v for t, v in log if a["start"] <= t <= a["end"] + 120]
    if len(pts) < 2:
        return None
    return pts[-1] - pts[0]


def no_progress(a: dict) -> bool:
    return a.get("progress") == 0


def park_decision(attempts: list[dict], log: list[tuple[int, int]] | None = None) -> str | None:
    """마지막 PARK_AFTER 개의 시도가 모두 '잘림 · 진전 없음(끝난 계산 0) · PARK_MIN_H 이상' 이면 사유."""
    for a in attempts:
        if log is not None:
            a["progress"] = attempt_progress(a, log)
    done = [a for a in attempts if a["end"] is not None]
    if len(done) < PARK_AFTER:
        return None
    last = done[-PARK_AFTER:]
    if all(a["reason"] in ("killed", "dead_owner") and no_progress(a) and (a["end"] - a["start"]) >= PARK_MIN_H * 3600
           for a in last):
        hrs = ", ".join(f"{(a['end'] - a['start']) / 3600:.0f}h" for a in last)
        return f"진전 없이 {PARK_AFTER}번 잘림 ({hrs}) — 계산 하나가 벽시계보다 길다"
    return None


def cmd_close(a, cfg, qdir: Path) -> int:
    alive = set()
    if a.alive and Path(a.alive).is_file():
        alive = {x.strip().split(".")[0] for x in Path(a.alive).read_text().split() if x.strip()}
    now = time.time()
    # qstat 이 잡을 빠뜨리는 일이 있어도 살아 있는 worker 의 claim 을 지우지 않게, 하트비트(2분마다)도 본다.
    fresh = [(p.name[:-6], int(now - p.stat().st_mtime)) for p in (qdir / "workers").glob("*.alive")
             if now - p.stat().st_mtime < ALIVE_AGE_S and p.name[:-6] not in alive] if (qdir / "workers").is_dir() else []
    if fresh and not a.force:
        wait = max(ALIVE_AGE_S - age for _, age in fresh)
        print(f"qstat 에는 없지만 하트비트가 {ALIVE_AGE_S // 60}분 안에 갱신된 worker 가 있다 "
              f"({' '.join(f'{j}({age}s 전)' for j, age in fresh[:5])}) — 아무것도 바꾸지 않았다. 약 {wait // 60 + 1}분 뒤 다시 칠 것"); return 2
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    jobs = scratch / "jobs"
    tasks = {t["task_id"]: t for t in csv.DictReader(open(a.tasks))}
    cl = qdir / "claims"
    killed, kept, parked = [], [], []
    for c in sorted(cl.iterdir()) if cl.is_dir() else []:
        if ".takeover." in c.name:
            continue
        tid = c.name
        own_line = (c / "owner").read_text().split() if (c / "owner").is_file() else []
        own = own_line[0].split(".")[0] if own_line else ""
        if own and own in alive:
            kept.append(tid); continue
        t_end = int((c / "owner").stat().st_mtime) if (c / "owner").is_file() else int(c.stat().st_mtime)
        job = tasks.get(tid, {}).get("job_id", tid)
        jd = jobs / job
        att = qdir / "attempts" / tid
        att.parent.mkdir(parents=True, exist_ok=True)
        with open(att, "a") as f:
            f.write(f"end gen={a.gen} job={own} t={t_end} reason=killed closed_by=cycle\n")
        if (jd / ".packlock").exists():
            shutil.rmtree(jd / ".packlock", ignore_errors=True)
        shutil.rmtree(c, ignore_errors=True)
        killed.append(tid)
        why = park_decision(parse_attempts(att), progress_log(jd))
        if why and not (qdir / "done" / tid).exists():
            (qdir / "parked").mkdir(exist_ok=True)
            (qdir / "parked" / tid).write_text(f"{why} (세대 {a.gen}, {time.strftime('%F %T')})\n")
            with open(att, "a") as f:
                f.write(f"parked gen={a.gen} t={int(now)} why={why.replace(' ', '_')}\n")
            parked.append(tid)
    for m in cl.glob("*.takeover.*") if cl.is_dir() else []:
        tid = m.name.split(".")[0]
        if tid not in kept:
            shutil.rmtree(m, ignore_errors=True)
    # worker 등록부 → gen/K/workers.tsv (한 파일) 로 요약
    wd = qdir / "workers"; gd = qdir / "gen" / str(a.gen); gd.mkdir(parents=True, exist_ok=True)
    rows = []
    if wd.is_dir():
        for p in sorted(wd.iterdir()):
            if p.suffix or "." in p.name:
                continue
            if p.name in alive:
                continue
            info = dict(x.split("=", 1) for x in p.read_text().split() if "=" in x)
            end = wd / f"{p.name}.end"
            info |= dict(x.split("=", 1) for x in end.read_text().split() if "=" in x) if end.is_file() else {"reason": "잘림(하트비트 끊김)"}
            cl_f = wd / f"{p.name}.claims"
            info["n_claims"] = str(len(cl_f.read_text().split())) if cl_f.is_file() else "0"
            info["job"] = p.name
            rows.append(info)
        with open(gd / "workers.tsv", "a") as f:
            for r in rows:
                f.write("\t".join(f"{k}={v}" for k, v in sorted(r.items())) + "\n")
        gone = {r["job"] for r in rows}
        for p in list(wd.iterdir()):
            base = p.name.split(".")[0]
            if base in gone and (p.name == base or p.name.startswith(base + ".")):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
    reasons = Counter(r.get("reason", "?") for r in rows)
    print(f"세대 {a.gen} 닫기: 잘린 반응 {len(killed)}건 (claim 지움) · 살아 있는 잡의 claim {len(kept)}건은 남김 · "
          f"새로 parked {len(parked)}건 · worker {len(rows)}개 ({', '.join(f'{k} {v}' for k, v in reasons.items())})")
    if parked:
        print("  parked: " + " ".join(parked[:20]) + (" …" if len(parked) > 20 else ""))
    (gd / "closed").write_text(time.strftime("%F %T") + f" killed={len(killed)} parked={len(parked)}\n")
    return 0


def read_list(p: Path) -> set[str]:
    return {x.strip() for x in p.read_text().split()} if p.is_file() else set()


def max_priority(qdir: Path) -> int | None:
    """$Q/max_priority (SPEC_D1_FIX1 §9): 이보다 큰 우선순위는 아직 돌리지 않는다. 파일이 없으면 제한 없음."""
    try:
        return int((qdir / "max_priority").read_text().strip())
    except (OSError, ValueError):
        return None


def long_priority(qdir: Path) -> int | None:
    """$Q/long_prio (config run.long_priority, cycle 이 적는다): 이 우선순위는 long 풀만 잡는다."""
    try:
        return int((qdir / "long_prio").read_text().strip())
    except (OSError, ValueError):
        return None


def remaining(cfg, qdir: Path, tasks_path: Path, ld: Path, include_long: bool = False) -> list[dict]:
    """끝나지 않은 반응 (done · failed · parked · 거둔 것 제외). include_long=False 면 long 목록도 뺀다 (normal 풀용).
    $Q/max_priority 가 있으면 그보다 큰 우선순위도 뺀다 (FIX1 §9 보류 판정 전의 카르보닐 일라이드)."""
    harvested = LG.load_harvested(ld) if ld.is_dir() else {}
    skip = set()
    for d in ("done", "failed", "parked"):
        if (qdir / d).is_dir():
            skip |= set(os.listdir(qdir / d))
    skip |= set(harvested)
    if not include_long:
        skip |= read_list(qdir / "long.list")
        skip |= read_list(qdir / "skl.list")                      # SKL 풀이 맡은 가장 큰 행 (normal 계획에서 뺀다)
    mp = max_priority(qdir)
    lpr = None if include_long else long_priority(qdir)
    return [t for t in csv.DictReader(open(tasks_path)) if t["task_id"] not in skip
            and (mp is None or int(t.get("priority") or 0) <= mp)
            and (lpr is None or int(t.get("priority") or 0) != lpr)]


def claimed(qdir: Path) -> set[str]:
    return {x for x in os.listdir(qdir / "claims") if ".takeover." not in x} if (qdir / "claims").is_dir() else set()


def cmd_topplan(a, cfg, qdir: Path) -> int:
    """세대 도중 보충 (main_submit.sh topup): 풀린 행 중 아직 아무도 잡지 않은 것 → gen/<세대>/topup.tsv (plan.tsv 와 같은 열).
    long 목록 · SKL 목록 · long 전용 우선순위는 뺀다 (remaining). 이미 claim 된 행도 뺀다."""
    run = cfg.get("run") or {}
    bands = run.get("bands") or [{"min": 0, "max": 999, "slots": 16}]
    nc = int(run.get("nc", 8))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    held = claimed(qdir)
    rem = [t for t in remaining(cfg, qdir, Path(a.tasks), ld) if t["task_id"] not in held]
    gd = qdir / "gen" / str(a.gen); gd.mkdir(parents=True, exist_ok=True)
    rows, total = [], 0
    for b in bands:
        n = sum(1 for t in rem if b["min"] <= int(man[t["job_id"]]["n_heavy"]) <= b["max"])
        w = math.ceil(n / b["slots"]) if n else 0
        rows.append(f"{b['min']}\t{b['max']}\t{b['slots']}\t{nc}\t{n}\t{w}"); total += w
    (gd / "topup.tsv.tmp").write_text("size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n" + "\n".join(rows) + "\n")
    os.replace(gd / "topup.tsv.tmp", gd / "topup.tsv")
    print(f"보충 계획 (세대 {a.gen}): 아직 아무도 잡지 않은 풀린 행 {len(rem):,}건 → 노드 {total}개")
    for r in rows:
        lo, hi, sl, _, n, w = r.split("\t")
        if int(n):
            print(f"  무거운 원자 {lo:>2}–{hi:<3} {int(n):>6,}건 · 노드 {int(w):>4} × 칸 {sl}")
    return 0


def cmd_sklreclaim(a, cfg, qdir: Path) -> int:
    """SKL 잡이 시작하지 못할 때: SKL 목록에서 아직 아무도 잡지 않은 행을 빼서 normal 로 돌린다 (끝난 것 · 잡힌 것은 남긴다)."""
    sl = qdir / "skl.list"
    if not sl.is_file():
        print("SKL 목록이 없다"); return 0
    lst = [x.strip() for x in sl.read_text().split() if x.strip()]
    fin = set()
    for d in ("done", "failed"):
        if (qdir / d).is_dir():
            fin |= set(os.listdir(qdir / d))
    keep = [t for t in lst if t in fin or t in claimed(qdir)]
    back = [t for t in lst if t not in set(keep)]
    (qdir / "skl.list.tmp").write_text("".join(t + "\n" for t in keep)); os.replace(qdir / "skl.list.tmp", sl)
    tf = qdir / "skl" / "tasks.csv"
    if tf.is_file():
        rd = list(csv.DictReader(open(tf)))
        cols = list(rd[0].keys()) if rd else ["task_id", "exp", "priority", "type", "job_id", "stages", "arg"]
        with open(tf.with_suffix(".tmp"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows([r for r in rd if r["task_id"] in set(keep)])
        os.replace(tf.with_suffix(".tmp"), tf)
    print(f"SKL 회수: {len(back)}행을 normal 로 돌렸다 (SKL 에 남긴 것 {len(keep)} — 끝났거나 잡힌 것)")
    return 0


# ---------------------------------------------------------------- SPEC_D1_FIX1 §2
# 잔재 규칙: 환경 · config_run.yaml · 실행 스크립트 중 하나라도 바뀌면, 그 전에 시작했지만 끝나지 않은 job 폴더
# (.done_label 도 .fail_* 도 없는 것)는 $SCRATCH/jobs_stale/<job_id>_<날짜>/ 로 옮기고 빈 폴더에서 다시 시작한다 (지우지 않는다).
# 같은 설정 안에서의 이어 가기(세대 교대 · §9.3 재실행)는 그대로 autodE checkpoint 에서 이어 간다.
# "바뀌었다" = 아래 파일들 · 저장소 commit · venv 패키지 목록의 지문이 지난 세대와 다르다 (지난 세대 지문이 없어도 바뀐 것으로 본다).
FP_FILES = ("config_run.yaml", "run_task.sh", "run_env.sh", "worker_pool.sh", "pack_job.sh", "stereo_check.py",
            "nurion/env.sh", "nurion/worker.pbs", "nurion/mpi_btl.txt", "nurion/mpi_status.txt")
STALE_EXEMPT = {"T02935": "FIX1 §2: 파일럿에서 도는 중 — 끝까지 두고 원 spec 대로 분류"}


def _repo_commit(cfg) -> str:
    g = Path(cfg["repo_root"]) / ".git"
    try:
        h = (g / "HEAD").read_text().strip()
        if h.startswith("ref:"):
            ref = h.split(None, 1)[1]
            f = g / ref
            if f.is_file():
                return f.read_text().strip()
            pk = g / "packed-refs"
            return next((l.split()[0] for l in pk.read_text().splitlines() if l.endswith(ref)), "?") if pk.is_file() else "?"
        return h
    except OSError:
        return "?"


def fingerprint(cfg) -> dict:
    parts = {}
    for f in FP_FILES:
        p = HERE / f
        parts[f] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else "없음"
    parts["repo_commit"] = _repo_commit(cfg)
    try:
        fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=300).stdout
        parts["venv_pip_freeze"] = hashlib.sha256(fr.encode()).hexdigest()[:16]
    except Exception as e:
        parts["venv_pip_freeze"] = f"읽지 못함 ({type(e).__name__})"
    parts["python"] = sys.version.split()[0]
    sha = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]
    return {"sha": sha, "parts": parts, "time": time.strftime("%F %T")}


def row_finished(jd: Path) -> bool:
    return (jd / ".done_label").is_file() or any(jd.glob(".fail_*"))


def cmd_stale(a, cfg, qdir: Path) -> int:
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    jobs, gd = scratch / "jobs", qdir / "gen" / str(a.gen)
    gd.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg)
    prev = None
    for g in sorted((int(p.name) for p in (qdir / "gen").iterdir() if p.name.isdigit() and int(p.name) < a.gen), reverse=True):
        f = qdir / "gen" / str(g) / "fingerprint.json"
        if f.is_file():
            prev = json.loads(f.read_text()); break
    if prev is not None and prev["sha"] == fp["sha"]:
        print(f"잔재 규칙: 설정·스크립트·환경이 지난 세대와 같다 (지문 {fp['sha']}) — 옮길 것 없음, 이어 간다")
        (gd / "fingerprint.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False))
        return 0
    changed = [k for k in fp["parts"] if prev is None or prev["parts"].get(k) != fp["parts"][k]]
    alive = set(read_list(Path(a.alive))) if a.alive else set()
    held = {}
    cdir = qdir / "claims"
    if cdir.is_dir():
        for c in cdir.iterdir():
            if ".takeover." in c.name:
                continue
            own = (c / "owner").read_text().split()[0].split(".")[0] if (c / "owner").is_file() else ""
            if own in alive:
                held[c.name] = own
    tid_of = {}
    for tf in (HERE / "tasks.csv", HERE / "pilot_tasks.csv"):
        if tf.is_file():
            for t in csv.DictReader(open(tf)):
                tid_of.setdefault(t["job_id"], t["task_id"])
    moved, kept = [], []
    day = time.strftime("%Y%m%d")
    dest_root = scratch / "jobs_stale"
    if jobs.is_dir():
        for jd in sorted(p for p in jobs.iterdir() if p.is_dir()):
            job = jd.name; tid = tid_of.get(job, job)
            if row_finished(jd):
                continue
            if job in STALE_EXEMPT:
                kept.append(f"{job} ({STALE_EXEMPT[job]})"); continue
            if tid in held:
                kept.append(f"{job} (살아 있는 잡 {held[tid]} 이 쥐고 있다)"); continue
            dest_root.mkdir(parents=True, exist_ok=True)
            d = dest_root / f"{job}_{day}"
            if d.exists():
                d = dest_root / f"{job}_{day}T{time.strftime('%H%M%S')}"
            shutil.move(str(jd), str(d))
            for sub in ("parked", "pack_failed"):
                (qdir / sub / tid).unlink(missing_ok=True)
            att = qdir / "attempts" / tid
            if att.is_file():
                (qdir / "attempts_stale").mkdir(exist_ok=True)
                shutil.move(str(att), str(qdir / "attempts_stale" / f"{tid}_{day}"))
            moved.append((job, d.name))
    (qdir / "log").mkdir(exist_ok=True)
    with open(qdir / "log" / "stale.log", "a") as f:
        f.write(f"{time.strftime('%F %T')} gen={a.gen} 지문 {prev['sha'] if prev else '없음'} → {fp['sha']} "
                f"바뀐 것 {','.join(changed)} · 옮김 {len(moved)} · 남김 {len(kept)}\n")
        for job, d in moved:
            f.write(f"  {job} → jobs_stale/{d}\n")
    (gd / "fingerprint.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False))
    print(f"잔재 규칙 (FIX1 §2): 지문 {prev['sha'] if prev else '(지난 세대 기록 없음)'} → {fp['sha']} · 바뀐 것: {', '.join(changed)}")
    print(f"  끝나지 않은 폴더 {len(moved)}개를 {dest_root}/ 로 옮겼다 (빈 폴더에서 다시 시작)"
          + (": " + " ".join(j for j, _ in moved[:20]) + (" …" if len(moved) > 20 else "") if moved else ""))
    for k in kept:
        print(f"  옮기지 않음: {k}")
    return 0


def cmd_adopt_pilot(a, cfg, qdir: Path) -> int:
    """끝난 파일럿 D1 행(.done_label 또는 .fail_*)을 다시 계산하지 않고 그대로 채택한다 (FIX1 §2).
    done/<T> 를 쓰고(worker 가 잡지 않는다), 정리 전이면 pack_failed/<T> 를 써서 cycle 이 정리 · 거두기를 한다.
    목록은 $Q/pilot_v1.list (d1_status.csv 의 pilot_v1 열, 10건 초기 점검에서 빼는 근거)."""
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    harvested = LG.load_harvested(ld) if ld.is_dir() else {}
    pl = qdir / "pilot_v1.list"
    have = read_list(pl)
    for d in ("done", "pack_failed"):
        (qdir / d).mkdir(parents=True, exist_ok=True)
    new, waiting = [], []
    for t in csv.DictReader(open(HERE / "pilot_tasks.csv")):
        tid, job = t["task_id"], t["job_id"]
        if not job.startswith("T"):
            continue                                   # D0 대조행(C…)은 데이터셋이 아니다 (FIX1 §4.2 에서 다시 계산)
        jd = scratch / "jobs" / job
        if tid in have and ((qdir / "done" / tid).exists() or tid in harvested):
            continue
        if not row_finished(jd):
            waiting.append(job); continue
        if not (qdir / "done" / tid).exists() and tid not in harvested:
            (qdir / "done" / tid).write_text(f"pilot_v1 adopted {time.strftime('%F %T')} (FIX1 §2)\n")
            if not (jd / ".packed").is_file():
                (qdir / "pack_failed" / tid).write_text("pilot_v1: 정리 전 — cycle 이 정리한다\n")
        if tid not in have:
            with open(pl, "a") as f:
                f.write(tid + "\n")
        new.append(job)
    print(f"파일럿 채택 (FIX1 §2): 새로 {len(new)}건" + (f" ({' '.join(new)})" if new else "")
          + (f" · 아직 안 끝남 {' '.join(waiting)}" if waiting else ""))
    return 0


def lfs_quota(user: str) -> tuple[int, int, int, int] | None:
    try:
        out = subprocess.run(["lfs", "quota", "-u", user, "/scratch"], capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return None
    for l in out.splitlines():
        p = l.replace("*", "").replace("[", "").replace("]", "").split()
        if p and p[0] == "/scratch" and len(p) >= 8 and all(x.isdigit() for x in (p[1], p[3], p[5], p[7])):
            return int(p[5]), int(p[7]), int(p[1]), int(p[3])      # files, files_limit, kb, kb_limit
    return None


def cmd_plan(a, cfg, qdir: Path) -> int:
    run = cfg.get("run") or {}
    bands = run.get("bands") or [{"min": 0, "max": 999, "slots": 16}]
    nc = int(run.get("nc", 4))
    growth = int(run.get("row_growth_files", 1300))
    frac = float(run.get("quota_files_frac", 0.85))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    rem = remaining(cfg, qdir, Path(a.tasks), ld)
    fill_h = float(run.get("fill_h") or 0)          # 2026-10-05: 잡마다 칸 × fill_h 시간의 예상 일을 채운다 (tasks 의 pred_h)
    per = []
    for b in bands:
        ids = [t for t in rem if b["min"] <= int(man[t["job_id"]]["n_heavy"]) <= b["max"]]
        work = sum(float(t.get("pred_h") or 0) for t in ids)
        per.append({**b, "n": len(ids), "work": work})
    n_rem = sum(p["n"] for p in per)
    lost = len(rem) - n_rem
    if lost:
        print(f"⚠ 어느 크기 구간에도 들지 않는 반응 {lost}건 — config run.bands 를 확인할 것"); return 1
    q = None if a.files_used is None else (a.files_used, a.files_limit, 0, 1)
    q = q or lfs_quota(os.environ.get("USER", ""))
    if q is None:
        print("lfs quota 를 읽지 못했다 — 계획하지 않는다"); return 1
    f_used, f_lim = q[0], q[1]
    budget = int((f_lim * frac - f_used) // growth)       # 파일 한도 안에서 동시에 돌릴 수 있는 반응 수
    if budget >= n_rem:
        mode, M = "all", 10 ** 6                             # 상한이 묶지 않는다 (worker 는 순번 확인도 건너뛴다)
        for p in per:
            p["workers"] = math.ceil(p["n"] / p["slots"]) if p["n"] else 0
            if fill_h > 0 and p["work"] > 0:                 # 칸마다 fill_h 시간어치 (칸이 큰 것부터 차례로 잡는다)
                p["workers"] = min(p["workers"], max(1, math.ceil(p["work"] / (p["slots"] * fill_h))))
    else:
        mode, M = "limited", max(budget, 0)
        # 노드를 구간별 남은 반응 비율로 나눈다. 구간마다 칸 합이 M 의 그 몫이 되게.
        for p in per:
            share = M * p["n"] / n_rem if n_rem else 0
            p["workers"] = min(math.ceil(p["n"] / p["slots"]), max(1 if p["n"] else 0, math.ceil(share / p["slots"])))
    total = sum(p["workers"] for p in per)
    room = MAX_QUEUED - a.other_jobs                         # 내 다른 잡도 normal 큐 한도에 들어간다
    if total > room:
        print(f"⚠ 노드 {total}개 > normal 큐 한도 {MAX_QUEUED} − 내 다른 잡 {a.other_jobs} — 줄인다")
        scale = room / total
        for p in per:
            p["workers"] = max(1 if p["n"] else 0, int(p["workers"] * scale))
        total = sum(p["workers"] for p in per)
    gd = qdir / "gen" / str(a.gen); gd.mkdir(parents=True, exist_ok=True)
    with open(gd / "plan.tsv.tmp", "w") as f:
        f.write("size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n")
        for p in per:
            f.write(f"{p['min']}\t{p['max']}\t{p['slots']}\t{nc}\t{p['n']}\t{p['workers']}\n")
    os.replace(gd / "plan.tsv.tmp", gd / "plan.tsv")
    (qdir / "max_inflight").write_text(f"{M}\n")
    print(f"세대 {a.gen} 계획: 남은 반응 {n_rem:,}건 · 방식 {mode} "
          f"({'모두 한꺼번에' if mode == 'all' else f'파일 한도로 동시 {M:,}건'}) · 노드 {total}개"
          f"{f' (동시 실행 한도 {MAX_RUN} 넘는 {total - MAX_RUN}개는 큐에서 기다렸다 시작)' if total > MAX_RUN else ''}")
    print(f"  /scratch 파일 {f_used:,} / {f_lim:,} · 반응당 최대 증가 {growth:,}개로 셈"
          + (f" · 칸마다 예상 {fill_h:g}시간을 채움 (pred_h)" if fill_h > 0 else ""))
    for p in per:
        per_slot = p["work"] / (p["workers"] * p["slots"]) if p["workers"] else 0
        print(f"  무거운 원자 {p['min']:>2}–{p['max']:<3} 남은 {p['n']:>6,}건 · 노드 {p['workers']:>4} × 칸 {p['slots']} × {nc}코어"
              + (f" · 예상 {p['work']:>8,.0f} 칸시간 (칸당 {per_slot:.1f} h)" if p["work"] else ""))
    return 0


def cmd_sklplan(a, cfg, qdir: Path) -> int:
    """SKL 풀 계획 (norm_skl): 남은 반응 중 무거운 원자 수가 큰 것부터 run.skl_pool.rows 건 → $Q/skl.list · $Q/skl/tasks.csv.
    이미 skl.list 에 있고 안 끝난 행은 그대로 둔다. normal 계획(remaining)은 이 목록을 뺀다."""
    sp = (cfg.get("run") or {}).get("skl_pool") or {}
    fill_h = float((cfg.get("run") or {}).get("fill_h") or 0)
    speed = float(sp.get("speed", 5.5))
    want = int(a.rows or sp.get("rows", 150))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    rem = remaining(cfg, qdir, Path(a.tasks), ld, include_long=True)
    long_l = read_list(qdir / "long.list")
    rem = [t for t in rem if t["task_id"] not in long_l]
    keep = read_list(qdir / "skl.list") & {t["task_id"] for t in rem}
    nh = lambda t: int(man[t["job_id"]]["n_heavy"])
    pr = lambda t: float(t.get("pred_h") or 0)
    if fill_h > 0 and any(pr(t) for t in rem):         # 용량: 잡 × 칸 × fill_h × 속도 (KNL 칸시간으로)
        cap = int(sp.get("jobs", 5)) * int(sp.get("slots", 5)) * fill_h * speed
        rest = sorted((t for t in rem if t["task_id"] not in keep), key=lambda t: -pr(t))
        chosen = [t for t in rem if t["task_id"] in keep]; acc = sum(pr(t) for t in chosen)
        for t in rest:
            if acc + pr(t) > cap:
                break
            chosen.append(t); acc += pr(t)
        chosen.sort(key=lambda t: -pr(t))
    else:
        rest = sorted((t for t in rem if t["task_id"] not in keep), key=lambda t: -nh(t))
        chosen = [t for t in rem if t["task_id"] in keep] + rest[:max(0, want - len(keep))]
        chosen.sort(key=lambda t: -nh(t))
    cset = {t["task_id"] for t in chosen}
    help_rows = sorted((t for t in rem if t["task_id"] not in cset), key=lambda t: -pr(t))   # 다 끝내면 남은 행을 돕는다
    sdir = qdir / "skl"; sdir.mkdir(parents=True, exist_ok=True)
    fields = list(chosen[0].keys()) if chosen else ["task_id", "exp", "priority", "type", "job_id", "stages", "arg"]
    with open(sdir / "tasks.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(chosen + help_rows)
    os.replace(sdir / "tasks.csv.tmp", sdir / "tasks.csv")
    (qdir / "skl.list.tmp").write_text("".join(t["task_id"] + "\n" for t in chosen))
    os.replace(qdir / "skl.list.tmp", qdir / "skl.list")
    slots, jobs = int(sp.get("slots", 5)), int(sp.get("jobs", 5))
    need = min(jobs, math.ceil(len(chosen) / slots)) if chosen else 0
    (sdir / "plan.tsv").write_text(f"rows\tslots\tjobs\n{len(chosen)}\t{slots}\t{need}\n")
    hv = [nh(t) for t in chosen]
    print(f"SKL 풀 계획: 예약 {len(chosen)}행 (이어 받는 것 {len(keep)}) · 무거운 원자 {min(hv) if hv else '-'}–{max(hv) if hv else '-'} · "
          f"예상 {sum(pr(t) for t in chosen):,.0f} KNL 칸시간 (SKL 로 ÷{speed:g}) · 잡 {need}개 × {slots}칸 (norm_skl) · 끝내면 남은 행 {len(help_rows):,}건을 돕는다")
    return 0


CY_D = {"D", "Dp", "DppC", "DppT"}


def longplan_cyd(a, cfg, qdir: Path) -> int:
    """long 풀 (2026-10-05 사용자 배치): 카르보닐 일라이드 D 골격(가장 오래 걸릴 위험) + parked + 예전 long 목록의 안 끝난 행을
    크기 구간별 long 잡으로 (칸 수는 run.bands 그대로 — 메모리). 잡 수 = ⌈구간 예상 × risk / (칸 × fill_h)⌉, 합은 jobs 한도 안.
    long/tasks.csv = 예약 행(큰 것부터) 뒤에 남은 행(SKL 목록 제외, 큰 것부터) — 예약분을 다 끝낸 long 잡이 남은 것을 거둔다."""
    run = cfg.get("run") or {}; lp = run.get("long_pool") or {}
    bands = run.get("bands") or [{"min": 0, "max": 999, "slots": 8}]
    nc = int(run.get("nc", 8)); jmax = int(lp.get("jobs", 30)) - int(a.alive_long or 0)
    fill = float(lp.get("fill_h", 100)); risk = float(lp.get("risk", 2.0))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    allt = {t["task_id"]: t for t in csv.DictReader(open(a.tasks))}
    rem = remaining(cfg, qdir, Path(a.tasks), ld, include_long=True)
    skl = read_list(qdir / "skl.list")
    fin = set(LG.load_harvested(ld)) if ld.is_dir() else set()
    for d in ("done", "failed"):
        if (qdir / d).is_dir():
            fin |= set(os.listdir(qdir / d))
    parked = [t for t in (sorted(os.listdir(qdir / "parked")) if (qdir / "parked").is_dir() else []) if t in allt and t not in fin]
    keep = [t for t in sorted(read_list(qdir / "long.list")) if t in allt and t not in fin]
    cyd = [t["task_id"] for t in rem if man[t["job_id"]].get("dipole") == "carbonyl ylide" and man[t["job_id"]].get("skeleton") in CY_D]
    sel = [t for t in dict.fromkeys(keep + parked + cyd) if t not in skl]
    pr = lambda tid: float(allt[tid].get("pred_h") or 0)
    sel.sort(key=lambda tid: -pr(tid))
    sset = set(sel)
    fallback = sorted((t["task_id"] for t in rem if t["task_id"] not in sset and t["task_id"] not in skl), key=lambda tid: -pr(tid))
    per = []
    for bd in bands:
        ids = [tid for tid in sel if bd["min"] <= int(man[allt[tid]["job_id"]]["n_heavy"]) <= bd["max"]]
        work = sum(pr(t) for t in ids) * risk
        per.append({**bd, "n": len(ids), "work": work, "workers": (max(1, math.ceil(work / (bd["slots"] * fill))) if ids else 0)})
    tot = sum(p["workers"] for p in per)
    if tot > jmax > 0:                                   # 한도 안으로 줄인다 (행이 있는 구간은 1개 이상)
        sc = jmax / tot
        for p in per:
            p["workers"] = max(1 if p["n"] else 0, int(p["workers"] * sc))
        while sum(p["workers"] for p in per) > jmax:
            max(per, key=lambda p: p["workers"])["workers"] -= 1
    if jmax <= 0:
        for p in per:
            p["workers"] = 0
    ldir = qdir / "long"; ldir.mkdir(parents=True, exist_ok=True)
    fields = list(next(iter(allt.values())).keys())
    with open(ldir / "tasks.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader()
        for tid in sel + fallback:
            w.writerow(allt[tid])
    os.replace(ldir / "tasks.csv.tmp", ldir / "tasks.csv")
    (qdir / "long.list.tmp").write_text("".join(f"{t}\n" for t in sel)); os.replace(qdir / "long.list.tmp", qdir / "long.list")
    (ldir / "plan.tsv").write_text("size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n" + "".join(
        f"{p['min']}\t{p['max']}\t{p['slots']}\t{nc}\t{p['n']}\t{p['workers']}\n" for p in per))
    print(f"long 풀 계획 (카르보닐 일라이드 D 골격 {len(cyd)} · parked {len(parked)} · 예전 목록 {len(keep)}): 예약 {len(sel)}행 · "
          f"long 잡 {sum(p['workers'] for p in per)}개 (한도 {jmax}) · 예약분을 끝내면 남은 행 {len(fallback):,}건을 거둔다")
    for p in per:
        if p["n"]:
            print(f"  무거운 원자 {p['min']:>2}–{p['max']:<3} {p['n']:>5}행 · 예상 ×{risk:g} {p['work']:>7,.0f} 칸시간 · long 잡 {p['workers']:>2} × 칸 {p['slots']}")
    return 0


def cmd_longplan(a, cfg, qdir: Path) -> int:
    """long 풀 계획: long 목록 = (예전 long 목록 중 안 끝난 것) + parked 전부 + 가장 큰 분자부터 남은 칸만큼.
    $Q/long/tasks.csv · $Q/long.list (원자적), $Q/long/plan.tsv (낼 잡 수). 살아 있는 long 잡이 쥔 반응도 목록에 남는다."""
    lp = (cfg.get("run") or {}).get("long_pool") or {}
    if lp.get("select") == "cy_d" and a.prio is None:
        return longplan_cyd(a, cfg, qdir)
    jobs, slots = int(a.jobs or lp.get("jobs", 30)), int(a.slots or lp.get("slots", 8))
    alive_long = int(a.alive_long or 0)
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    mp = max_priority(qdir)                      # FIX1 §9: 보류 판정 전의 우선순위 2·3 은 long 풀도 잡지 않는다
    allt = [t for t in csv.DictReader(open(a.tasks)) if mp is None or int(t.get("priority") or 0) <= mp]
    by_id = {t["task_id"]: t for t in allt}
    harvested = LG.load_harvested(ld) if ld.is_dir() else {}
    fin = set(harvested)
    for d in ("done", "failed"):
        if (qdir / d).is_dir():
            fin |= set(os.listdir(qdir / d))
    keep = [t for t in sorted(read_list(qdir / "long.list")) if t in by_id and t not in fin]
    parked = sorted(set(os.listdir(qdir / "parked")) - fin) if (qdir / "parked").is_dir() else []
    cap = jobs * slots
    chosen = list(dict.fromkeys(keep + parked))
    if len(chosen) < cap and not a.parked_only:
        rest = [t for t in allt if t["task_id"] not in fin and t["task_id"] not in set(chosen)]
        if a.prio is not None:                   # FIX1 §9: long 전용 우선순위(3)만 채운다 (topup)
            rest = [t for t in rest if int(t.get("priority") or 0) == a.prio]
        rest.sort(key=lambda t: (-int(man[t["job_id"]]["n_heavy"]), int(t["priority"]), t["task_id"]))
        chosen += [t["task_id"] for t in rest[:cap - len(chosen)]]
    ldir = qdir / "long"; ldir.mkdir(parents=True, exist_ok=True)
    fields = list(allt[0].keys())
    order = sorted(chosen, key=lambda t: (-int(man[by_id[t]["job_id"]]["n_heavy"]), int(by_id[t]["priority"]), t))
    with open(ldir / "tasks.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for t in order:
            w.writerow(by_id[t])
    os.replace(ldir / "tasks.csv.tmp", ldir / "tasks.csv")
    (qdir / "long.list.tmp").write_text("".join(f"{t}\n" for t in order))
    os.replace(qdir / "long.list.tmp", qdir / "long.list")
    held = set(x for x in os.listdir(qdir / "claims") if ".takeover." not in x) if (qdir / "claims").is_dir() else set()
    free = [t for t in order if t not in held]                  # 살아 있는 long 잡이 이미 쥔 것은 빼고 센다
    want = min(jobs - alive_long, math.ceil(len(free) / slots)) if free else 0
    want = max(want, 0)
    (ldir / "plan.tsv").write_text(f"size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n0\t999\t{slots}\t"
                                   f"{int((cfg.get('run') or {}).get('nc', 8))}\t{len(free)}\t{want}\n")
    nh = [int(man[by_id[t]["job_id"]]["n_heavy"]) for t in order]
    print(f"long 풀: 목록 {len(order)}건 (parked {len(parked)} · 예전 목록 {len(keep)}) · 무거운 원자 "
          f"{min(nh) if nh else '-'}–{max(nh) if nh else '-'} · 아직 안 잡힌 {len(free)}건 → long 잡 {want}개 "
          f"(살아 있는 long 잡 {alive_long} · 한도 {jobs} · 칸 {slots})")
    return 0


def cmd_attempts(a, cfg, qdir: Path) -> int:
    for tid in a.task:
        att = parse_attempts(qdir / "attempts" / tid)
        job = tid
        tf = Path(a.tasks)
        if tf.is_file():
            job = next((t["job_id"] for t in csv.DictReader(open(tf)) if t["task_id"] == tid), tid)
        scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
        why = park_decision(att, progress_log(scratch / "jobs" / job))
        print(f"{tid}: 시도 {len(att)}번 · park 판정: {why or '아님'}")
        for x in att:
            dur = (x["end"] - x["start"]) / 3600 if x["end"] else None
            print(f"  gen {x['gen']} job {x['job']} 시작 {time.strftime('%m-%d %H:%M', time.localtime(x['start']))} "
                  f"{'끝 ' + time.strftime('%m-%d %H:%M', time.localtime(x['end'])) if x['end'] else '(열림)'} "
                  f"{f'{dur:.1f}h' if dur is not None else ''} {x['reason'] or ''} "
                  f"{'진전 없음' if x['end'] and no_progress(x) else ('끝난 계산 +' + str(x.get('progress')) if x.get('progress') else '')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("close", "plan", "longplan", "sklplan", "topplan", "sklreclaim", "attempts", "stale", "adopt-pilot"))
    ap.add_argument("task", nargs="*")
    ap.add_argument("--config", default=os.environ.get("D1P_CONFIG", str(HERE / "config_run.yaml")))
    ap.add_argument("--tasks", default=None, help="기본: config run.tasks_file (FIX1: tasks_m1.csv)")
    ap.add_argument("--manifest", default=str(HERE / "d1_manifest.csv"))
    ap.add_argument("--queue", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--alive", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--other-jobs", type=int, default=0, help="normal 큐에 있는 내 다른 잡 수 (max_queued 몫)")
    ap.add_argument("--jobs", type=int, default=None, help="longplan: long 잡 한도 (기본 config run.long_pool.jobs)")
    ap.add_argument("--slots", type=int, default=None, help="longplan: long 잡당 칸")
    ap.add_argument("--alive-long", type=int, default=0, help="longplan: 지금 살아 있는 long 잡 수")
    ap.add_argument("--parked-only", action="store_true", help="longplan: 큰 분자로 채우지 않고 parked 만")
    ap.add_argument("--rows", type=int, default=None, help="sklplan: SKL 풀에 예약할 행 수 (기본 config run.skl_pool.rows)")
    ap.add_argument("--prio", type=int, default=None, help="longplan: 이 우선순위만으로 채운다 (topup 의 우선순위 3)")
    ap.add_argument("--files-used", type=int, default=None, help="시험용: lfs 대신 이 값")
    ap.add_argument("--files-limit", type=int, default=None)
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config))
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    qdir = Path(a.queue) if a.queue else scratch / "queue"
    if a.tasks is None:
        a.tasks = str(HERE / ((cfg.get("run") or {}).get("tasks_file") or "tasks.csv"))
    return {"close": cmd_close, "plan": cmd_plan, "longplan": cmd_longplan, "attempts": cmd_attempts,
            "stale": cmd_stale, "adopt-pilot": cmd_adopt_pilot, "sklplan": cmd_sklplan, "topplan": cmd_topplan,
            "sklreclaim": cmd_sklreclaim}[a.cmd](a, cfg, qdir)


if __name__ == "__main__":
    raise SystemExit(main())
