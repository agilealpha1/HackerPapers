"""Our own test (not Orca itself): why Orca gives each agent its own git worktree.

Real git, real processes, scripted "agents" (not LLMs). Four agents work at the same time on one small Python repo
with a unittest suite. Each agent's task mirrors how a coding agent works:
  1. edit its module (rename a function) -> the repo is briefly broken for that module
  2. think (sleep), run the WHOLE test suite, fix its own test, run the suite again
  3. append a line to CHANGELOG.md, `git add -A`, `git commit`
Modes:
  shared   : all four agents in one checkout on main
  worktree : each agent in its own `git worktree add -b agent-k`, then the branches are merged into main at the end
  sequential: one checkout, agents one after another (the baseline for wall time)
Counted per trial (same seeds in both modes):
  foreign_fail : suite runs that failed in a module the agent never touched (someone else's half-done edit)
  swept        : commits that contain another agent's file
  lock_err     : git commands refused because another git process held index.lock
  lost_log     : CHANGELOG lines lost (read-modify-write races)
  merge_conf   : conflicts that surface when the worktree branches are merged (worktree mode only)
  final_ok     : main passes its suite and has all four changes
Test B: cost of a new workspace: `git worktree add` vs `git clone --no-local` on synthetic repos of 1k/5k/20k files.
usage: python orca_exp.py OUTDIR WORKDIR [--trials 20]"""
import json, os, random, shutil, subprocess, sys, threading, time
from pathlib import Path

OUT, WORK = Path(sys.argv[1]), Path(sys.argv[2])
TRIALS = int(sys.argv[sys.argv.index("--trials") + 1]) if "--trials" in sys.argv else 20
PY = sys.executable
MODS = ["alpha", "beta", "gamma", "delta"]
ENV = dict(os.environ, GIT_AUTHOR_NAME="agent", GIT_AUTHOR_EMAIL="agent@example.invalid", GIT_COMMITTER_NAME="agent",
           GIT_COMMITTER_EMAIL="agent@example.invalid", GIT_TERMINAL_PROMPT="0")


def git(cwd, *a, check=True):
    r = subprocess.run(["git", *a], cwd=cwd, env=ENV, capture_output=True, text=True)
    if check and r.returncode: raise RuntimeError(f"git {a}: {r.stderr}")
    return r


def seed_repo(root):
    rm(root)
    (root / "calc").mkdir(parents=True); (root / "tests").mkdir()
    (root / "calc" / "__init__.py").write_text("")
    for i, m in enumerate(MODS):
        (root / "calc" / f"{m}.py").write_text(f"def old_{m}(x):\n    return x + {i + 1}\n")
        (root / "tests" / f"test_{m}.py").write_text(
            f"import unittest\nfrom calc.{m} import old_{m} as f\n\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertEqual(f(1), {i + 2})\n")
    (root / "tests" / "__init__.py").write_text("")
    (root / "CHANGELOG.md").write_text("# Changelog\n")
    git(root.parent, "init", "-q", "-b", "main", str(root)); git(root, "add", "-A"); git(root, "commit", "-q", "-m", "seed")


def run_suite(cwd):
    r = subprocess.run([PY, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=cwd, capture_output=True, text=True)
    failed = {m for m in MODS if f"test_{m}" in r.stderr and ("ERROR" in r.stderr or "FAIL" in r.stderr)}
    return r.returncode == 0, failed


TRACE, T0 = [], [0.0]
def ev(k, kind, **kw): TRACE.append(dict(a=k, t=round(time.time() - T0[0], 3), e=kind, **kw))


def agent(k, cwd, rng, log):
    m = MODS[k]; st = dict(foreign_fail=0, own_fail=0, lock_err=0, runs=0)
    time.sleep(rng.uniform(0, .4))
    p = Path(cwd) / "calc" / f"{m}.py"; p.write_text(p.read_text().replace(f"old_{m}", f"new_{m}")); ev(k, "edit")       # step 1: breaks its own test
    time.sleep(rng.uniform(.3, 1.0))
    ev(k, "test_start"); ok, failed = run_suite(cwd); st["runs"] += 1; st["foreign_fail"] += bool(failed - {m}); st["own_fail"] += m in failed
    ev(k, "test", failed=sorted(failed))
    t = Path(cwd) / "tests" / f"test_{m}.py"; t.write_text(t.read_text().replace(f"old_{m}", f"new_{m}")); ev(k, "fix")  # step 2: fix own test
    time.sleep(rng.uniform(.1, .5))
    ev(k, "test_start"); ok, failed = run_suite(cwd); st["runs"] += 1; st["foreign_fail"] += bool(failed - {m}); ev(k, "test", failed=sorted(failed))
    c = Path(cwd) / "CHANGELOG.md"; txt = c.read_text(); time.sleep(rng.uniform(0, .15)); c.write_text(txt + f"- rename {m}\n"); ev(k, "log")   # read-modify-write
    for cmd in (["add", "-A"], ["commit", "-q", "-m", f"rename {m}"]):
        for attempt in range(20):
            r = git(cwd, *cmd, check=False)
            if r.returncode == 0 or "nothing to commit" in r.stdout + r.stderr:
                if cmd[0] == "commit":
                    h = git(cwd, "show", "--name-only", "--format=", "HEAD").stdout.split(); ev(k, "commit", files=h, empty="nothing to commit" in r.stdout + r.stderr)
                break
            if "index.lock" in r.stderr: st["lock_err"] += 1; time.sleep(.1); continue
            break
    log[k] = st


def trial(mode, seed):
    root = WORK / f"{mode}_{seed}" / "repo"; seed_repo(root)
    cwds = []
    for k, m in enumerate(MODS):
        if mode in ("shared", "sequential"): cwds.append(root)
        else:
            wt = WORK / f"{mode}_{seed}" / f"wt_{m}"; git(root, "worktree", "add", "-q", "-b", f"agent-{m}", str(wt)); cwds.append(wt)
    log = {}; t0 = time.time(); TRACE.clear(); T0[0] = t0
    th = [threading.Thread(target=agent, args=(k, cwds[k], random.Random(seed * 10 + k), log)) for k in range(4)]
    if mode == "sequential":
        for x in th: x.start(); x.join()
    else:
        [x.start() for x in th]; [x.join() for x in th]
    wall = time.time() - t0
    merge_conf = 0
    if mode == "worktree":
        for m in MODS:
            r = git(root, "merge", "-q", "--no-edit", f"agent-{m}", check=False)
            if r.returncode:   # conflict: the only shared file is CHANGELOG.md; resolve by keeping both sides, as a person would
                merge_conf += 1
                c = (root / "CHANGELOG.md").read_text().splitlines()
                keep = [l for l in c if not l.startswith(("<<<<<<<", "=======", ">>>>>>>"))]
                (root / "CHANGELOG.md").write_text("\n".join(keep) + "\n"); git(root, "add", "-A"); git(root, "commit", "-q", "--no-edit")
    # swept commits: a commit on main whose files belong to another agent's module
    swept, commits = 0, git(root, "log", "--format=%H %s", "main").stdout.split("\n")
    for line in commits:
        if not line.startswith(tuple("0123456789abcdef")) or "rename" not in line or line.split(" ", 1)[1].startswith("Merge"): continue
        h, subj = line.split(" ", 1); own = subj.split()[-1]
        files = git(root, "show", "--name-only", "--format=", h).stdout.split()
        swept += any(f"/{m}.py" in f or f"test_{m}.py" in f for f in files for m in MODS if m != own)
    ok, _ = run_suite(root)
    src = "".join((root / "calc" / f"{m}.py").read_text() for m in MODS)
    log_lines = (root / "CHANGELOG.md").read_text().count("- rename")
    res = dict(mode=mode, seed=seed, wall=round(wall, 2), merge_conf=merge_conf, swept=swept,
               foreign_fail=sum(v["foreign_fail"] for v in log.values()), runs=sum(v["runs"] for v in log.values()),
               lock_err=sum(v["lock_err"] for v in log.values()), lost_log=4 - log_lines,
               final_ok=bool(ok and all(f"new_{m}" in src for m in MODS) and log_lines == 4))
    res["trace"] = list(TRACE)
    rm(WORK / f"{mode}_{seed}")
    return res


def rm(p):   # git objects are read-only on Windows: clear the flag, then delete
    import stat
    def onerr(f, path, _): os.chmod(path, stat.S_IWRITE); f(path)
    if Path(p).exists(): shutil.rmtree(p, onerror=onerr)


def du(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def cost(nfiles, commits=20):
    base = WORK / f"cost_{nfiles}"; rm(base); root = base / "repo"; (root / "src").mkdir(parents=True)
    rng = random.Random(nfiles)
    git(base, "init", "-q", "-b", "main", str(root))
    for c in range(commits):
        for i in range(nfiles if c == 0 else nfiles // 20):
            j = i if c == 0 else rng.randrange(nfiles)
            d = root / "src" / f"d{j % 50}"; d.mkdir(exist_ok=True)
            (d / f"f{j}.py").write_text(f"# file {j} rev {c}\n" + "x = %d\n" % rng.randrange(10 ** 9) * 40)
        git(root, "add", "-A"); git(root, "commit", "-q", "-m", f"c{c}")
    t = time.time(); git(root, "worktree", "add", "-q", "-b", "w", str(base / "wt")); tw = time.time() - t
    t = time.time(); git(base, "clone", "-q", "--no-local", str(root), str(base / "clone")); tc = time.time() - t
    r = dict(files=nfiles, worktree_s=round(tw, 2), clone_s=round(tc, 2), worktree_mb=round(du(base / "wt") / 1e6, 1),
             clone_mb=round(du(base / "clone") / 1e6, 1), objects_mb=round(du(root / ".git") / 1e6, 1))
    rm(base); return r


def main():
    OUT.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
    gv = git(WORK, "--version").stdout.strip()
    res = dict(git=gv, python=sys.version.split()[0], trials=TRIALS, A=[], B=[])
    if "--trace" in sys.argv:
        tr = {m: trial(m, 0) for m in ("shared", "worktree")}; (OUT / "trace.json").write_text(json.dumps(tr, indent=1))
        for m, x in tr.items(): print(m, {k: v for k, v in x.items() if k != "trace"})
        return
    if "--onlyB" in sys.argv:
        res = json.loads((OUT / "result.json").read_text()); res["B"] = []
    for s in range(0 if "--onlyB" in sys.argv else TRIALS):
        for mode in ("shared", "worktree", "sequential"):
            r = trial(mode, s); res["A"].append(r); print(json.dumps(r), flush=True)
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
    for n in (1000, 5000, 20000):
        r = cost(n); res["B"].append(r); print(json.dumps(r), flush=True); (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
