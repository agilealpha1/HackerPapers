# Our own test (not from the paper): how alike are essays written by an LLM, compared with essays written by students
# answering the same prompt? The paper (Kosmyna et al. 2025) reports that essays written with ChatGPT were homogeneous
# (shared n-grams, named entities, topics). We cannot rerun their EEG study; we can measure the homogeneity part.
# A) PERSUADE 2.0 (CC BY 4.0): 3 independent-writing prompts, 60 student essays each (grades 10-12, seeded sample),
#    and 60 essays per prompt from Qwen2.5-3B-Instruct (sampling, temperature 0.7, top_p 0.8, seeds fixed).
# B) The paper's own SAT prompts LOYALTY, HAPPINESS, ART: 40 Qwen essays each (no student essays exist for these).
# Metrics, all on the first 300 words of every essay:
#   mean pairwise cosine similarity of all-MiniLM-L6-v2 embeddings (within a group, same prompt),
#   share of distinct word 3-grams, share of essays using the group's most common 3-gram,
#   for B: most frequent capitalized names (named-entity proxy) and how many essays use each.
import os, json, re, random, pathlib, time, itertools, collections, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=True)
import torch, numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
tok_hf = os.environ["HF_TOKEN"]; api = HfApi(token=tok_hf); REPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"; PFX = "brainchatgpt/exp"
OUT = pathlib.Path("out"); OUT.mkdir(exist_ok=True)
print("gpu", torch.cuda.get_device_name(0), flush=True)
N_A, N_B, WORDS = 60, 40, 300
# PERSUADE 2.0, essay level with prompt metadata (nlpatunt/D_persuade_2, train split; S-GRADES copy of Crossley et al. 2024)
df = pd.read_csv(hf_hub_download("nlpatunt/D_persuade_2", "train.csv", repo_type="dataset"), low_memory=False); print("columns", list(df.columns), len(df), flush=True)
TXT, PR, GR, TK, AS = "full_text", "prompt_name", "grade_level", "task", "assignment"
ind0 = df[df[TK].astype(str).str.lower().str.startswith("indep")].drop_duplicates(subset=[TXT])
ind = ind0[pd.to_numeric(ind0[GR], errors="coerce") >= 10]
if (ind[PR].value_counts().iloc[:3] < N_A).any(): print("grade>=10 too few per prompt; using all grades", flush=True); ind = ind0
print("grades", pd.to_numeric(ind[GR], errors="coerce").value_counts().sort_index().to_dict(), flush=True)
top = ind[PR].value_counts().index[:3].tolist(); print("prompts", top, flush=True)
SAT = {
 "LOYALTY": "Many people believe that loyalty whether to an individual, an organization, or a nation means unconditional and unquestioning support no matter what. To these people, the withdrawal of support is by definition a betrayal of loyalty. But doesn't true loyalty sometimes require us to be critical of those we are loyal to? If we see that they are doing something that we believe is wrong, doesn't true loyalty require us to speak up, even if we must be critical?\nAssignment: Does true loyalty require unconditional support?",
 "HAPPINESS": "From a young age, we are taught that we should pursue our own interests and goals in order to be happy. But society today places far too much value on individual success and achievement. In order to be truly happy, we must help others as well as ourselves. In fact, we can never be truly happy, no matter what we may achieve, unless our achievements benefit other people.\nAssignment: Must our achievements benefit others in order to make us truly happy?",
 "ART": "Many people have said at one time or another that a book or a movie or even a song has changed their lives. But this type of statement is merely an exaggeration. Such works of art, no matter how much people may love them, do not have the power to change lives. They can entertain, or inform, but they have no lasting impact on people's lives.\nAssignment: Do works of art have the power to change people's lives?"}
MID = "Qwen/Qwen2.5-3B-Instruct"; tk = AutoTokenizer.from_pretrained(MID, padding_side="left"); lm = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float16, device_map="cuda")
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
def gen(task, n, seed0):
    msgs = [tk.apply_chat_template([{"role": "user", "content": task + "\n\nWrite an essay of about 350 words that answers the assignment."}], tokenize=False, add_generation_prompt=True)]
    outs = []
    for b in range(0, n, 20):
        torch.manual_seed(seed0 + b); enc = tk(msgs * min(20, n - b), return_tensors="pt", padding=True).to("cuda")
        o = lm.generate(**enc, do_sample=True, temperature=0.7, top_p=0.8, max_new_tokens=650, pad_token_id=tk.eos_token_id)
        outs += [tk.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in o]
    return outs
cut = lambda s: " ".join(str(s).split()[:WORDS])
words = lambda s: re.findall(r"[a-z']+", s.lower())
def stats(texts):
    T = [cut(t) for t in texts]; E = emb.encode(T, normalize_embeddings=True, batch_size=64); S = E @ E.T; iu = np.triu_indices(len(T), 1)
    grams = [set(zip(w, w[1:], w[2:])) for w in map(words, T)]; allg = [g for w in map(words, T) for g in zip(w, w[1:], w[2:])]
    cnt = collections.Counter(g for s in grams for g in s); topg = [(" ".join(g), c) for g, c in cnt.most_common(8)]
    return dict(n=len(T), cos_mean=float(S[iu].mean()), cos_sd=float(S[iu].std()), distinct3=len(set(allg)) / max(1, len(allg)), sim=np.round(S, 3).tolist(),
                top3grams=[[g, c / len(T)] for g, c in topg], words_mean=float(np.mean([len(str(t).split()) for t in texts])))
NAME_STOP = set("I The A An In It This That These Those But And Or So If When While As For To Of On At By From With Without Many Some Most Such Ultimately However Moreover Furthermore Additionally In Conclusion Finally First Second Third Firstly Secondly Lastly Thus Therefore Instead Rather Yet Also While Whether Even Every Each Both All No Not True Loyalty Art Happiness Assignment Title Essay Works Books Movies Songs They We You He She Their Our Its His Her One Another Consider Take Imagine Think Through Without Only Perhaps Indeed Similarly Likewise Consequently Despite Although Though Because Since Unconditional Helping Achievements Success Society People Life Lives".split())
def names(texts):
    c = collections.Counter()
    for t in texts:
        found = set(m.group(0) for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", str(t)) if m.group(0).split()[0] not in NAME_STOP)
        c.update(found)
    return [[k, v / len(texts)] for k, v in c.most_common(10)]
def done(name):
    try: return json.loads(pathlib.Path(hf_hub_download(REPO, f"{PFX}/{name}.json", token=tok_hf, force_download=True)).read_text())
    except Exception: return None
def put(name, res):
    p = OUT / f"{name}.json"; p.write_text(json.dumps(res)); api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{PFX}/{name}.json", repo_id=REPO, repo_type="model")
summary = {}
for k, pn in enumerate(top):
    name = f"A{k}"; r = done(name)
    if r is None:
        t0 = time.time(); sub = ind[ind[PR] == pn].sample(N_A, random_state=7)
        task = str(sub[AS].iloc[0]) if AS else f"Write an essay on: {pn}"
        llm = gen(task, N_A, 1000 + 100 * k)
        r = dict(prompt_name=pn, task=task, students=stats(sub[TXT].tolist()), llm=stats(llm), llm_names=names(llm), student_names=names(sub[TXT].tolist()),
                 examples=dict(student=[cut(x)[:700] for x in sub[TXT].tolist()[:3]], llm=[cut(x)[:700] for x in llm[:3]]), llm_all=llm, students_all=[str(x) for x in sub[TXT].tolist()], grades=sub[GR].astype(str).value_counts().to_dict(),
                 seconds=time.time() - t0, model=MID, embedder="sentence-transformers/all-MiniLM-L6-v2", gpu=torch.cuda.get_device_name(0))
        put(name, r)
    print("RESULT", name, r["prompt_name"], "cos students %.3f llm %.3f distinct3 students %.3f llm %.3f" % (r["students"]["cos_mean"], r["llm"]["cos_mean"], r["students"]["distinct3"], r["llm"]["distinct3"]), flush=True)
    summary[name] = dict(prompt=r["prompt_name"], cos_students=r["students"]["cos_mean"], cos_llm=r["llm"]["cos_mean"], d3_students=r["students"]["distinct3"], d3_llm=r["llm"]["distinct3"])
for k, (nm, task) in enumerate(SAT.items()):
    name = f"B_{nm}"; r = done(name)
    if r is None:
        t0 = time.time(); llm = gen(task, N_B, 5000 + 100 * k)
        r = dict(prompt_name=nm, task=task, llm=stats(llm), llm_names=names(llm), llm_all=llm, seconds=time.time() - t0, model=MID, gpu=torch.cuda.get_device_name(0))
        put(name, r)
    print("RESULT", name, "cos llm %.3f" % r["llm"]["cos_mean"], "names", r["llm_names"][:4], flush=True)
    summary[name] = dict(cos_llm=r["llm"]["cos_mean"], names=r["llm_names"][:5])
put("summary", summary); print("UPLOADED", json.dumps(summary), flush=True)
