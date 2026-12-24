"""Read curve data from the vector figures of the paper (Fig. 4 training error, Fig. 7 bottom layer responses)."""
import json, warnings; warnings.filterwarnings("ignore")
import pymupdf
d = pymupdf.open("source/paper.pdf")
def poly(g):
    P = []
    for it in g["items"]:
        if it[0] == "l":
            for q in it[1:3]:
                if not P or abs(P[-1][0] - q.x) + abs(P[-1][1] - q.y) > 1e-6: P.append((q.x, q.y))
    return P
out = {"fig4": {}, "fig7": {}}
Y4 = lambda y: 60 - (y - 261.51) / (373.28 - 261.51) * 40          # dashed grid lines: 60 % and 20 %
for g in d[4].get_drawings():
    if len(g["items"]) > 90:
        left = g["rect"].x0 < 300; x0 = 102.15 if left else 326.16
        k = ("plain" if left else "resnet") + ("18" if g["color"][0] == 0 else "34") + ("_train" if g["width"] < 0.5 else "_val")
        out["fig4"][k] = [[round((x - x0) / 166.0 * 50, 3), round(Y4(y), 2)] for x, y in poly(g)]
for g in d[7].get_drawings():                                       # bottom panel: layers sorted by size of response
    r = g["rect"]
    if 60 < r.x0 < 80 and 262 < r.y0 < 300 and r.width > 25 and len(g["items"]) > 5:
        P = [[round((x - 71.75) / 1.837, 2), round(1 + (309.36 - y) / (309.36 - 279.15) * 2, 3)] for x, y in poly(g)]
        key = (tuple(round(c) for c in g["color"]), "dash" if g["dashes"] and not g["dashes"].startswith("[]") else "solid"); out["fig7"][str(key)] = P
json.dump(out, open("sim/paper_curves.json", "w"))
for f in out:
    for k, v in out[f].items(): print(f, k, len(v), v[0], v[len(v) // 2], v[-1])
