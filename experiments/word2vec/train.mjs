// Our own small word2vec run: skip-gram or CBOW with negative sampling, Hogwild threads. usage: node train.mjs sg|cbow outname [epochs] [dim] [threads]
import { Worker, isMainThread, workerData, parentPort } from "node:worker_threads"; import { readFileSync, writeFileSync } from "node:fs"; import { dirname, join } from "node:path"; import { fileURLToPath } from "node:url";
const HERE = dirname(fileURLToPath(import.meta.url)), WIN = 5, NEG = 5, SAMPLE = 1e-4, MIN = 5;
if (isMainThread) {
  const [mode = "sg", name = "sg", ep = "5", dm = "100", th = "10"] = process.argv.slice(2), EP = +ep, D = +dm, TH = +th;
  const toks = readFileSync(join(HERE, "../source/data_dl/text8"), "latin1").trim().split(" "), cnt = new Map(); for (const w of toks) cnt.set(w, (cnt.get(w) || 0) + 1);
  const vocab = [...cnt].filter((e) => e[1] >= MIN).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)), V = vocab.length, id = new Map(vocab.map((e, i) => [e[0], i]));
  const sab = (n, T) => new T(new SharedArrayBuffer(n * T.BYTES_PER_ELEMENT)); const tmp = []; for (const w of toks) { const i = id.get(w); if (i !== undefined) tmp.push(i); }
  const ids = sab(tmp.length, Int32Array); ids.set(tmp); const N = ids.length, keep = sab(V, Float32Array), W = sab(V * D, Float32Array), C = sab(V * D, Float32Array), prog = sab(1, Int32Array), table = sab(1 << 24, Int32Array);
  vocab.forEach((e, i) => { const f = e[1] / N; keep[i] = Math.min(1, Math.sqrt(SAMPLE / f) + SAMPLE / f); });
  let z = 0; for (const e of vocab) z += e[1] ** 0.75; let k = 0, acc = 0; for (let i = 0; i < V; i++) { acc += vocab[i][1] ** 0.75 / z; while (k < table.length && k / table.length < acc) table[k++] = i; } while (k < table.length) table[k++] = V - 1;
  let s = 12345; for (let i = 0; i < W.length; i++) { s = (Math.imul(s, 1103515245) + 12345) >>> 0; W[i] = (s / 4294967296 - 0.5) / D; }
  // words we follow during training
  const FOLLOW = readFileSync(join(HERE, "follow.txt"), "utf8").split(/\s+/).filter((w) => id.has(w)), snaps = []; const snap = () => snaps.push({ p: prog[0] / (N / 1000 * EP), v: FOLLOW.map((w) => Array.from(W.subarray(id.get(w) * D, id.get(w) * D + D), (x) => +x.toFixed(4))) });
  const t0 = Date.now(); console.log(mode, "vocab", V, "tokens", N); snap(); let next = 0.002;
  const timer = setInterval(() => { if (prog[0] / (N / 1000 * EP) >= next) { snap(); next = Math.max(next * 1.22, next + 0.004); } }, 60);
  await Promise.all(Array.from({ length: TH }, (_, t) => new Promise((ok, no) => { const w = new Worker(fileURLToPath(import.meta.url), { workerData: { t, TH, EP, D, V, N, mode, ids, keep, W, C, prog, table } }); w.on("exit", ok); w.on("error", no); })));
  clearInterval(timer); prog[0] = Math.round(N / 1000 * EP); snap(); const sec = (Date.now() - t0) / 1000;
  writeFileSync(join(HERE, name + ".f32"), Buffer.from(new Uint8Array(W.buffer))); writeFileSync(join(HERE, name + ".json"), JSON.stringify({ mode, V, D, N, EP, WIN, NEG, SAMPLE, sec, vocab: vocab.map((e) => e[0]), counts: vocab.map((e) => e[1]) })); writeFileSync(join(HERE, name + "_snaps.json"), JSON.stringify({ words: FOLLOW, snaps }));
  console.log("sec", sec, "snaps", snaps.length);
} else {
  const { t, TH, EP, D, N, mode, ids, keep, W, C, prog, table } = workerData, a = Math.floor(N * t / TH), b = Math.floor(N * (t + 1) / TH), M = table.length - 1; let x = (t + 1) * 2654435761 >>> 0;
  const rnd = () => { x ^= x << 13; x >>>= 0; x ^= x >>> 17; x ^= x << 5; x >>>= 0; return x; }, g = new Float32Array(D), h = new Float32Array(D), sen = new Int32Array(1000), LR = mode === "sg" ? 0.025 : 0.05;
  const upd = (src, off, tgt, lr) => { for (let n = 0; n <= NEG; n++) { let o = tgt, y = 1; if (n) { o = table[rnd() & M]; if (o === tgt) continue; y = 0; } o *= D; let f = 0; for (let i = 0; i < D; i++) f += src[off + i] * C[o + i]; const e = (y - 1 / (1 + Math.exp(-f))) * lr; for (let i = 0; i < D; i++) { g[i] += e * C[o + i]; C[o + i] += e * src[off + i]; } } };
  for (let ep = 0; ep < EP; ep++) for (let p = a; p < b;) {
    const p0 = p; let m = 0; while (m < 1000 && p < b) { const w = ids[p++]; if (keep[w] >= 1 || rnd() / 4294967296 < keep[w]) sen[m++] = w; }
    const lr = LR * Math.max(1e-4, 1 - prog[0] / (N / 1000 * EP));
    for (let i = 0; i < m; i++) { const R = 1 + rnd() % WIN, lo = Math.max(0, i - R), hi = Math.min(m - 1, i + R);
      if (mode === "sg") for (let j = lo; j <= hi; j++) { if (j === i) continue; const off = sen[j] * D; g.fill(0); upd(W, off, sen[i], lr); for (let q = 0; q < D; q++) W[off + q] += g[q]; }
      else { const n = hi - lo; if (n < 1) continue; h.fill(0); for (let j = lo; j <= hi; j++) if (j !== i) { const off = sen[j] * D; for (let q = 0; q < D; q++) h[q] += W[off + q] / n; } g.fill(0); upd(h, 0, sen[i], lr); for (let j = lo; j <= hi; j++) if (j !== i) { const off = sen[j] * D; for (let q = 0; q < D; q++) W[off + q] += g[q]; } } }
    Atomics.add(prog, 0, Math.round((p - p0) / 1000));
  }
}
