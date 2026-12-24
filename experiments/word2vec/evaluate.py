"""usage: evaluate.py name. Paper protocol: closest word by cosine to b - a + c, the three question words excluded, exact match. Vocabulary cut to the 30k most frequent words (as in Table 2)."""
import json, sys, numpy as np
n = sys.argv[1]; m = json.load(open(f'sim/{n}.json')); K = 30000
W = np.fromfile(f'sim/{n}.f32', np.float32).reshape(m['V'], m['D'])[:K]; W = W / np.linalg.norm(W, axis=1, keepdims=True); ID = {w: i for i, w in enumerate(m['vocab'][:K])}; VO = m['vocab']
Q, cat = [], None; tot = {}
for l in open('source/data_dl/questions-words.txt', encoding='utf-8'):
    l = l.strip().lower()
    if l.startswith(':'): cat = l[2:]; continue
    q = l.split(); tot[cat] = tot.get(cat, 0) + 1
    if all(x in ID for x in q): Q.append((cat, *[ID[x] for x in q]))
R = {}
for s in range(0, len(Q), 1000):
    q = np.array([x[1:] for x in Q[s:s + 1000]]); X = W[q[:, 1]] - W[q[:, 0]] + W[q[:, 2]]; S = X @ W.T
    for j in range(3): S[np.arange(len(q)), q[:, j]] = -9
    a = S.argmax(1)
    for x, ok in zip(Q[s:s + 1000], a == q[:, 3]): r = R.setdefault(x[0], [0, 0]); r[0] += int(ok); r[1] += 1
for c, r in R.items(): print(f'{c:30s} {r[0]:5d}/{r[1]:5d} {100 * r[0] / r[1]:5.1f}%')
sem = np.sum([r for c, r in R.items() if not c.startswith('gram')], 0); syn = np.sum([r for c, r in R.items() if c.startswith('gram')], 0)
print('semantic', sem, round(100 * sem[0] / sem[1], 1), 'syntactic', syn, round(100 * syn[0] / syn[1], 1), 'total', round(100 * (sem + syn)[0] / (sem + syn)[1], 1), 'covered', len(Q), '/', sum(tot.values()))
def ana(a, b, c):
    x = W[ID[b]] - W[ID[a]] + W[ID[c]]; x /= np.linalg.norm(x); s = W @ x; o = [i for i in np.argsort(-s)[:9]]
    return [(VO[i] + ('*' if VO[i] in (a, b, c) else ''), round(float(s[i]), 3)) for i in o][:6]
for q in [('man','king','woman'),('france','paris','italy'),('france','paris','japan'),('france','paris','germany'),('big','biggest','small'),('big','bigger','small'),('walking','walked','swimming'),('man','brother','woman')]: print(q, ana(*q))
for w in ('dog','piano','france','king','seven'): s = W @ W[ID[w]]; print(w, [VO[i] for i in np.argsort(-s)[1:8]])
json.dump({'cat': R, 'sem': sem.tolist(), 'syn': syn.tolist(), 'covered': len(Q)}, open(f'sim/{n}_eval.json', 'w'))
