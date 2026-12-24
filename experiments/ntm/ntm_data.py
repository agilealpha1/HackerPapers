"""openfilm/ntm_data.js from sim/ntm.json (our own copy-task test). Without it, writes {pending: true}."""
import json, pathlib
R = pathlib.Path(__file__).resolve().parent.parent; p = R / "sim/ntm.json"; o = {"pending": not p.exists()}
if p.exists():
    S = json.loads(p.read_text(encoding="utf-8")); nb = S["ntm_best"]; N, Lr = S["runs"][nb], S["runs"]["lstm"]
    ds = lambda c: c[:: max(1, len(c) // 120)]
    o.update(gpu=S["gpu"], best=nb, seeds={k: dict(eval20=v["eval"]["20"]["bit_errors"], sequences=v["sequences"]) for k, v in S["runs"].items() if k.startswith("ntm")},
             ntm_params=N["params"], lstm_params=Lr["params"], ntm_seq=N["sequences"], lstm_seq=Lr["sequences"], ntm_min=N["minutes"], lstm_min=Lr["minutes"],
             curve_ntm=ds(N["curve"]), curve_lstm=ds(Lr["curve"]),
             lengths=[int(k) for k in N["eval"]], ntm={int(k): v["bit_errors"] for k, v in N["eval"].items()}, lstm={int(k): v["bit_errors"] for k, v in Lr["eval"].items()},
             ntm_perfect={int(k): v["perfect"] for k, v in N["eval"].items()}, lstm_perfect={int(k): v["perfect"] for k, v in Lr["eval"].items()})
    tr = S["trace"]; ww, rw = tr["write_w"], tr["read_w"]
    used = sorted({max(range(len(w)), key=w.__getitem__) for w in ww + rw if max(w) > .9})
    lo = max(0, min(used) - 3); hi = min(len(ww[0]), max(used) + 4)       # memory window the heads actually visit
    o["trace"] = dict(L=tr["L"], lo=lo, write=[w[lo:hi] for w in ww], read=[w[lo:hi] for w in rw], input=tr["input"], out=tr["out"])
(R / "openfilm/ntm_data.js").write_text("window.NTMD = " + json.dumps(o) + ";\n", encoding="utf-8"); print({k: o[k] for k in o if k in ("pending", "ntm", "lstm", "best")})
