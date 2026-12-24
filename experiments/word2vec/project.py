"""Coordinates for the pictures, all from our trained vectors (sim/sg.*)."""
import json, numpy as np
m = json.load(open('sim/sg.json')); W = np.fromfile('sim/sg.f32', np.float32).reshape(m['V'], m['D']); ID = {w: i for i, w in enumerate(m['vocab'])}
U = W / np.linalg.norm(W, axis=1, keepdims=True); u = lambda w: U[ID[w]]
def pca(X, k):
    c = X.mean(0); _, s, V = np.linalg.svd(X - c, full_matrices=False); return c, V[:k], (s[:k] ** 2).sum() / (s ** 2).sum()
out = {}
# 1. family map: axis x = average royal offset, axis y = average female offset (orthogonalised), then plain projection
P = [('man','woman'),('king','queen'),('prince','princess'),('boy','girl'),('brother','sister'),('father','mother'),('son','daughter'),('husband','wife'),('uncle','aunt')]
P = [p for p in P if p[0] in ID and p[1] in ID]
g = np.mean([u(b) - u(a) for a, b in P], 0); g /= np.linalg.norm(g); r = (u('king') + u('queen') - u('man') - u('woman')); r -= r @ g * g; r /= np.linalg.norm(r)
out['family'] = {w: [round(float(u(w) @ r), 3), round(float(u(w) @ g), 3)] for p in P for w in p}; print(out['family'])
print('cos of king->queen with man->woman', float((u('queen') - u('king')) @ (u('woman') - u('man')) / np.linalg.norm(u('queen') - u('king')) / np.linalg.norm(u('woman') - u('man'))))
x = u('king') - u('man') + u('woman'); print('target', x @ r, x @ g)
# 2. countries and capitals
Q = [q.split() for q in ('france paris','germany berlin','italy rome','spain madrid','russia moscow','japan tokyo','china beijing','england london','greece athens','poland warsaw','portugal lisbon','egypt cairo','austria vienna')]
X = np.array([u(w) for q in Q for w in q]); c, V, ev = pca(X, 2); Y = (X - c) @ V.T; out['cap'] = {w: [round(float(a), 3) for a in y] for w, y in zip([w for q in Q for w in q], Y)}; print('cap ev', ev, out['cap'])
# 3. training replay: fixed 3-D view = PCA of the final vectors of the chosen words
S = json.load(open('sim/sg_snaps.json')); G = {'countries': 'france germany italy spain russia japan china greece poland portugal egypt austria', 'numbers': 'one two three four five six seven eight nine ten', 'animals': 'dog cat horse cow sheep wolf bird fish lion mouse', 'music': 'piano guitar violin drums bass flute', 'calendar': 'monday tuesday wednesday friday sunday january march july october december', 'food': 'bread rice wine beer milk meat fruit', 'science': 'physics chemistry biology mathematics philosophy economics', 'family': 'king queen man woman boy girl brother sister father mother son daughter', 'colors': 'red blue green yellow black white orange purple'}
ws = [(w, k) for k, v in G.items() for w in v.split() if w in S['words']]; ix = [S['words'].index(w) for w, _ in ws]
A = np.array([[s['v'][i] for i in ix] for s in S['snaps']], np.float32); norm = lambda M: M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-9); F = norm(A[-1])
gc = np.array([F[[i for i, (_, k) in enumerate(ws) if k == g]].mean(0) for g in G]); c, V, ev = pca(gc, 3); print('3d ev of group centres', ev)
raw = A / np.linalg.norm(A[-1], axis=1).mean(); Y = (raw - c) @ V.T; print('snap progress', [round(s['p'], 3) for s in S['snaps']]); 
# group closeness: average cosine inside a group minus outside
def sep(M): C = norm(M) @ norm(M).T; k = np.array([k for _, k in ws]); same = k[:, None] == k[None]; o = ~np.eye(len(k), dtype=bool); return float(C[same & o].mean()), float(C[~same].mean())
out['cloud'] = {'words': [w for w, _ in ws], 'group': [k for _, k in ws], 'p': [round(s['p'], 4) for s in S['snaps']], 'xyz': np.round(Y, 3).tolist(), 'sep': [[round(v, 3) for v in sep(a)] for a in A]}; print(out['cloud']['sep'][::4], out['cloud']['sep'][-1])
json.dump(out, open('sim/visual.json', 'w')); open('openfilm/w2v_data.js', 'w').write('window.W2V=' + json.dumps(out, separators=(',', ':')) + ';')
import sys; sys.path.insert(0, '../tools/windows-production')
from PIL import Image, ImageDraw
im = Image.new('RGB', (1800, 620), '#0E1117'); d = ImageDraw.Draw(im)
def plot(pts, x0, col=lambda w: '#fff', lines=()):
    a = np.array(list(pts.values()))[:, :2]; lo, hi = a.min(0), a.max(0); f = lambda p: (x0 + 40 + (p[0] - lo[0]) / (hi[0] - lo[0]) * 480, 580 - (p[1] - lo[1]) / (hi[1] - lo[1]) * 520)
    for a_, b_ in lines: d.line([f(pts[a_]), f(pts[b_])], fill='#E8A33D', width=2)
    for w, p in pts.items(): d.text(f(p), w, fill=col(w))
plot(out['family'], 0, lines=P); plot(out['cap'], 600, lines=Q); C = dict(zip(G, ['#58C4DD','#E8A33D','#83C167','#FC6255','#F4D345','#ccc','#7E8CA8','#fff','#E88B5A'])); gg = dict(ws); plot({w: y for (w, _), y in zip(ws, Y[-1].tolist())}, 1200, col=lambda w: C[gg[w]])
im.save('proof/proj.png')
