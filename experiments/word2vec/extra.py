"""More numbers for the pictures: other words on the family map, ranked answers, word ranks."""
import json, numpy as np
m = json.load(open('sim/sg.json')); VO = m['vocab']; W = np.fromfile('sim/sg.f32', np.float32).reshape(m['V'], m['D']); U = W / np.linalg.norm(W, axis=1, keepdims=True); I = {w: i for i, w in enumerate(VO)}; u = lambda w: U[I[w]]; K = 30000
P = [('man','woman'),('king','queen'),('prince','princess'),('boy','girl'),('brother','sister'),('father','mother'),('son','daughter'),('husband','wife'),('uncle','aunt')]
g = np.mean([u(b) - u(a) for a, b in P], 0); g /= np.linalg.norm(g); r = u('king') + u('queen') - u('man') - u('woman'); r -= r @ g * g; r /= np.linalg.norm(r)
def ana(a, b, c, n=6):
    x = u(b) - u(a) + u(c); x /= np.linalg.norm(x); s = U[:K] @ x; o = np.argsort(-s); return [[VO[i], round(float(s[i]), 3), VO[i] in (a, b, c)] for i in o[:n]], {w: int(np.where(o == I[w])[0][0]) + 1 for w in ('queen', 'rome')}
E = {'king': ana('man', 'king', 'woman'), 'italy': ana('france', 'paris', 'italy'), 'rank': {w: I[w] + 1 for w in ('dog', 'cat', 'piano', 'horse', 'king', 'queen', 'man', 'woman', 'france', 'paris')}, 'V': len(VO), 'dim': m['D'], 'vec': {w: [round(float(v), 2) for v in W[I[w]][:8]] for w in ('king', 'dog', 'cat')}, 'sim': {f'{a} {b}': round(float(u(a) @ u(b)), 2) for a, b in (('dog','cat'),('dog','horse'),('dog','piano'),('bank','river'),('bank','money'))}, 'target': [round(float((u('king') - u('man') + u('woman')) @ d), 3) for d in (r, g)]}
rng = np.random.default_rng(3); fam = {w for p in P for w in p}; key = {w: np.array([u(w) @ r, u(w) @ g]) for w in ('king', 'queen', 'man', 'woman')}; T = np.array(E['target']); pts = []
for i in rng.permutation(np.arange(150, 9000)):
    q = np.array([U[i] @ r, U[i] @ g]) 
    if VO[i] in fam or any(np.hypot(*(q - k)) < .1 for k in [*key.values(), T]) or any(np.hypot(*(q - k[1])) < .026 for k in pts): continue
    pts.append((VO[i], q))
    if len(pts) == 330: break
E['others'] = [[w, round(float(q[0]), 3), round(float(q[1]), 3)] for w, q in pts]; a = np.array([q for _, q in pts]); print(a.min(0), a.max(0), a.std(0), len(pts)); print({k: v for k, v in E.items() if k != 'others'})
json.dump(E, open('sim/extra.json', 'w')); open('openfilm/extra_data.js', 'w').write('window.EX=' + json.dumps(E) + ';')
