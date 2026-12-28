"""Single-GPU (Colab) trainer for the CLM heads. Port of pipeline/train_heads.py from
VizuaraAI/system-one-from-scratch (Apache 2.0): same head, losses, learning rates, masking and held-out
chunks. What differs: no Modal,
a centred first layer and 100 warm-up steps in pre-training (the recipe stalled at chance without them), a subset of the data, and rows are read as shuffled segments from disk
so host RAM stays bounded."""
import json, math, os, queue, shutil, threading, time, warnings, zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

QA = "Contrastive-LM/CLM-v0.1-Pretrain-Nemotron"
QA_REV = "05ca7d05c043350326c5e86c589b9542962747b4"
NEG = "jackyk02/nemotron_dqa_qwen3_8b_neg_embeddings"
HEADS = "jackyk02/qwen3_8b_head"
DIM, WIDTH, PROJ, NNEG = 4096, 1536, 512, 10
QA_GB, NEG_GB = 1.64, 8.19          # size of one 100k-pair chunk
HOLD_GEN = [("shard_05", 83), ("shard_05", 84)]
HOLD_HN = [("shard_00", 28), ("shard_00", 29)]
warnings.filterwarnings("ignore", message=".*not writable.*")   # memory-mapped inputs are only read
dev = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, root):
        self.root = root

    def path(self, c, suffix, kind="qa"):
        return f"{self.root}/{kind}/{c[0]}/chunk_{c[1]:04d}_{suffix}"

    def fetch(self, qa, neg=(), workers=4):
        """Download the chunks that are missing."""
        from huggingface_hub import hf_hub_download
        jobs = [(QA, QA_REV, "qa", c, s) for c in qa for s in ("q.npy", "a.npy", "meta.parquet")]
        jobs += [(NEG, None, "neg", c, s) for c in neg for s in ("n.npy", "ncnt.npy")]
        jobs = [j for j in jobs if not os.path.exists(self.path(j[3], j[4], j[2]))]
        if not jobs:
            print("data already on disk"); return
        need = len(set(qa)) * QA_GB + len(set(neg)) * NEG_GB
        print(f"downloading {len(jobs)} files (selection is about {need:.0f} GB)", flush=True)
        t0, done = time.time(), [0, 0]

        def one(j):
            repo, rev, kind, c, s = j
            for attempt in range(5):
                try:
                    p = hf_hub_download(repo, f"{c[0]}/chunk_{c[1]:04d}_{s}", repo_type="dataset",
                                        revision=rev, local_dir=f"{self.root}/{kind}")
                    break
                except Exception as e:
                    if attempt == 4:
                        raise
                    print("retry", c, s, repr(e)[:120], flush=True); time.sleep(10 * (attempt + 1))
            done[0] += 1; done[1] += os.path.getsize(p)
            if done[0] % 10 == 0 or done[0] == len(jobs):
                el = time.time() - t0
                print(f"  {done[0]}/{len(jobs)} files, {done[1]/1e9:.0f} GB, {done[1]/1e6/el:.0f} MB/s", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, jobs))

    def drop(self, chunks):
        for c in chunks:
            for s in ("q.npy", "a.npy", "meta.parquet"):
                if os.path.exists(self.path(c, s)):
                    os.remove(self.path(c, s))

    def open(self, c, negs=False):
        """Memory-mapped arrays of one chunk; only the rows used are read."""
        d = {"q": np.load(self.path(c, "q.npy"), mmap_mode="r"), "a": np.load(self.path(c, "a.npy"), mmap_mode="r")}
        ids = pq.read_table(self.path(c, "meta.parquet"), columns=["doc_id"]).column("doc_id").to_pylist()
        d["doc"] = np.fromiter((zlib.crc32(x.encode()) for x in ids), dtype=np.int64, count=len(ids))
        if negs:
            d["n"] = np.load(self.path(c, "n.npy", "neg"), mmap_mode="r")
            d["c"] = np.load(self.path(c, "ncnt.npy", "neg")).astype(np.int64)
        if len({len(v) for v in d.values()}) != 1:
            raise ValueError(f"chunk {c}: row counts differ {({k: v.shape for k, v in d.items()})}")
        return d


def batches(chunks, batch, seed, pool_bytes, stop, repeats=1, seg=512):
    """Shuffle 512-row segments over all chunks, load a pool of them, shuffle its rows, deal batches."""
    rng = np.random.default_rng(seed)
    segs = [(i, s, min(s + seg, len(c["q"]))) for i, c in enumerate(chunks) for s in range(0, len(c["q"]), seg)]
    segs = [segs[i] for i in rng.permutation(len(segs))]
    row = sum(int(np.prod(v.shape[1:])) * v.dtype.itemsize for v in chunks[0].values())
    # whole number of batches per pool, plus spare segments for the short ones at chunk ends
    per = max(1, int(pool_bytes / row / batch)) * math.ceil(batch / seg)
    per += 1 + per // 64
    groups = [segs[i:i + per] for i in range(0, len(segs), per)]
    if len(groups) > 1 and sum(b - a for _, a, b in groups[-1]) < batch:
        groups[-2] += groups.pop()
    pools, out = queue.Queue(1), queue.Queue(2)

    def put(where, x):
        while not stop.is_set():
            try:
                where.put(x, timeout=1); return
            except queue.Full:
                pass

    def reader():
        try:
            with ThreadPoolExecutor(8) as ex:
                for g in groups:
                    if stop.is_set():
                        return
                    off = np.cumsum([0] + [b - a for _, a, b in g])
                    pool = {k: np.empty((off[-1],) + v.shape[1:], v.dtype) for k, v in chunks[0].items()}

                    def load(j):
                        i, a, b = g[j]
                        for k in pool:
                            pool[k][off[j]:off[j + 1]] = chunks[i][k][a:b]
                    list(ex.map(load, range(len(g))))
                    put(pools, pool); del pool
            put(pools, None)
        except Exception as e:
            put(pools, e)

    def dealer():
        try:
            while not stop.is_set():
                try:
                    pool = pools.get(timeout=1)
                except queue.Empty:
                    continue
                if pool is None or isinstance(pool, Exception):
                    put(out, pool); return
                n = len(pool["q"])
                for _ in range(repeats):
                    idx = rng.permutation(n)
                    for j in range(0, n - batch + 1, batch):
                        b = np.sort(idx[j:j + batch])
                        put(out, {k: v[b] for k, v in pool.items()})
                del pool
        except Exception as e:
            put(out, e)

    for f in (reader, dealer):
        threading.Thread(target=f, daemon=True).start()
    while True:
        x = out.get()
        if x is None:
            return
        if isinstance(x, Exception):
            raise x
        yield x


# ---------------------------------------------------------------- model
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(DIM, WIDTH)
        self.hidden = nn.ModuleList([nn.Linear(WIDTH, WIDTH)])
        self.norms = nn.ModuleList([nn.LayerNorm(WIDTH)])
        self.out = nn.Linear(WIDTH, PROJ)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.act(self.inp(x))
        return self.out(self.act(self.norms[0](self.hidden[0](x))))


def load_heads(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sh, ah = Head().to(dev), Head().to(dev)
    sh.load_state_dict(ck["state_head"]); ah.load_state_dict(ck["action_head"])
    return sh, ah, torch.as_tensor(ck["logit_scale"]).float().to(dev)


@torch.no_grad()
def center_input(head, x):
    """Start the first layer as if its input were centred and unit-variance. The vectors share a large common
    direction, which otherwise makes every output look alike and stalls training. The shift and scale are
    folded into the ordinary weight and bias, so checkpoints keep the authors' format."""
    x = torch.from_numpy(x).float(); m = x.mean(0)
    head.inp.weight.mul_((1 / (x - m).pow(2).mean().sqrt()).item())
    head.inp.bias.sub_(head.inp.weight @ m.to(dev))


def T(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True).float()


def unit(head, x):
    return F.normalize(head(T(x)), dim=-1)


def same_doc(d):
    m = d[None] == d[:, None]
    m.fill_diagonal_(False)
    return m


def loss_fn(sh, ah, ls, b):
    zq, za = unit(sh, b["q"]), unit(ah, b["a"])
    s, d = ls.exp().clamp(max=100.0), torch.from_numpy(b["doc"]).to(dev)
    lg = (s * zq @ za.t()).masked_fill(same_doc(d), float("-inf"))
    y = torch.arange(len(zq), device=dev)
    back = F.cross_entropy(lg.t(), y)
    if "n" in b:                                # hard negatives join the state -> action direction only
        c = torch.from_numpy(b["c"]).to(dev)
        zn = unit(ah, b["n"].reshape(-1, DIM)).view(len(zq), NNEG, -1)
        ln = s * torch.einsum("bh,bkh->bk", zq, zn)
        lg = torch.cat([lg, ln.masked_fill(torch.arange(NNEG, device=dev)[None] >= c[:, None], float("-inf"))], 1)
    return (F.cross_entropy(lg, y) + back) / 2


@torch.no_grad()
def eval_general(sh, ah, ls, chunks, limit=None):
    """Top-1 of the right answer among 1,024 random ones."""
    s, L, hit, tot = ls.exp().clamp(max=100.0), [], 0, 0
    q, a, d = [np.concatenate([np.asarray(c[k][:limit]) for c in chunks]) for k in ("q", "a", "doc")]
    perm = np.random.default_rng(0).permutation(len(q))
    for i in range(0, len(perm) - 1023, 1024):
        b = np.sort(perm[i:i + 1024])
        lg = (s * unit(sh, q[b]) @ unit(ah, a[b]).t()).masked_fill(same_doc(torch.from_numpy(d[b]).to(dev)), float("-inf"))
        y = torch.arange(1024, device=dev)
        L.append(((F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2).item())
        hit += (lg.argmax(1) == y).sum().item(); tot += 1024
    return {"general_loss": float(np.mean(L)), "general_top1": hit / tot}


@torch.no_grad()
def eval_tricky(sh, ah, ls, chunks, limit=None, bs=2048):
    """Right answer against its own (up to 10) hard negatives: the README's 'Tricky Q&A' test."""
    s, hit, tot, L = ls.exp().clamp(max=100.0), 0, 0, 0.0
    for ch in chunks:
        n = min(limit or len(ch["q"]), len(ch["q"]))
        for i in range(0, n, bs):
            j = min(i + bs, n)
            c = torch.from_numpy(ch["c"][i:j]).to(dev); v = c > 0
            if not v.any():
                continue
            zq, za = unit(sh, ch["q"][i:j]), unit(ah, ch["a"][i:j])
            zn = unit(ah, np.asarray(ch["n"][i:j]).reshape(-1, DIM)).view(j - i, NNEG, -1)
            neg = torch.einsum("bh,bkh->bk", zq, zn).masked_fill(
                torch.arange(NNEG, device=dev)[None] >= c[:, None], float("-inf"))
            pos = (zq * za).sum(-1, keepdim=True)
            hit += (pos[v, 0] > neg[v].max(1).values).sum().item(); tot += v.sum().item()
            L += F.cross_entropy(s * torch.cat([pos, neg], 1)[v],
                                 torch.zeros(int(v.sum()), dtype=torch.long, device=dev), reduction="sum").item()
    return {"tricky_top1": hit / tot, "tricky_loss": L / tot, "tricky_n": tot}


# ---------------------------------------------------------------- training
def train(stage, data, train_chunks, out, batch, max_steps, hold_gen, hold_hn, init=None, every=None,
          pool_bytes=4e9, repeats=None, seed=1234, minutes=None, quick=20000, mirror=None, warmup=100):
    """stage 'pre' = in-batch InfoNCE; 'mid' = the same plus hard negatives. Resumes from out/latest.pt.
    mirror: a second folder (Google Drive), refreshed every 20 minutes and at the end."""
    assert stage in ("pre", "mid")
    os.makedirs(out, exist_ok=True)
    if mirror:
        os.makedirs(mirror, exist_ok=True)
        for f in ("latest.pt", "best.pt", "log.jsonl"):
            if os.path.exists(f"{mirror}/{f}") and not os.path.exists(f"{out}/{f}"):
                shutil.copyfile(f"{mirror}/{f}", f"{out}/{f}")
    synced = time.time()
    torch.manual_seed(seed)
    # upstream: 0.00653 at batch 16,384 for pre; 0.001 for mid. Both scaled by sqrt(batch) here.
    lr = 2e-3 * math.sqrt(1024 / WIDTH) * math.sqrt(batch / 1024) if stage == "pre" else 1e-3 * math.sqrt(batch / 16384)
    every = every or (250 if stage == "pre" else 50)
    repeats = repeats or (3 if stage == "pre" else 1)
    if init:
        sh, ah, l0 = load_heads(init); ls = nn.Parameter(l0)
    else:
        sh, ah = Head().to(dev), Head().to(dev); ls = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=dev))
    P = [*sh.parameters(), *ah.parameters(), ls]
    opt = torch.optim.AdamW(P, lr=lr, weight_decay=0.0)
    step = epoch = 0; best = float("inf"); latest = f"{out}/latest.pt"
    if os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        sh.load_state_dict(ck["state_head"]); ah.load_state_dict(ck["action_head"]); ls.data.copy_(ck["logit_scale"].to(dev))
        opt.load_state_dict(ck["opt"]); step, epoch, best = ck["step"], ck["epoch"], ck["best"]
        print(f"resumed at step {step}")
    if step >= max_steps:
        print(f"{stage}: already at {step} steps, nothing to do"); return f"{out}/best.pt"
    tr = [data.open(c, stage == "mid") for c in train_chunks]
    G, H = [data.open(c) for c in hold_gen], [data.open(c, True) for c in hold_hn]
    if stage == "pre" and step == 0 and not init:
        for h, k in ((sh, "q"), (ah, "a")):
            center_input(h, np.concatenate([np.asarray(c[k][:1024]) for c in tr[:8]]))
    print(f"{stage}: {sum(len(c['q']) for c in tr):,} pairs, batch {batch}, lr {lr:.5f}, up to {max_steps} steps", flush=True)

    def save(path, extra=None):
        blob = {"state_head": sh.state_dict(), "action_head": ah.state_dict(), "logit_scale": ls.detach().cpu(),
                "hidden_size": DIM, "projection_dim": PROJ, "step": step,
                "cfg": {"model": "Qwen/Qwen3-8B", "hidden_size": DIM, "projection_dim": PROJ, "width": WIDTH, "depth": 3,
                        "activation": "gelu", "layernorm": True, "residual": False, "batch": batch, "lr": lr, "stage": stage}}
        torch.save({**blob, **(extra or {})}, path + ".tmp"); os.replace(path + ".tmp", path)

    def checkpoint():
        nonlocal best, synced
        m = {"step": step, **eval_general(sh, ah, ls, G, quick), **eval_tricky(sh, ah, ls, H, quick),
             "scale": ls.exp().item(), "minutes": (time.time() - t0) / 60}
        score = m["general_loss"] if stage == "pre" else m["tricky_loss"]
        if score < best - 1e-4:
            best = score; save(f"{out}/best.pt")
        save(latest, {"opt": opt.state_dict(), "epoch": epoch, "best": best})
        with open(f"{out}/log.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        print(f"  [eval] step {step}: general top-1 {m['general_top1']:.1%}, tricky top-1 {m['tricky_top1']:.1%}, "
              f"loss {score:.4f}, scale {m['scale']:.0f}", flush=True)

        if mirror and (done or time.time() - synced > 1200):
            for f in ("best.pt", "log.jsonl", "latest.pt"):
                if os.path.exists(f"{out}/{f}"):
                    shutil.copyfile(f"{out}/{f}", f"{mirror}/{f}")
            synced = time.time()

    done = False
    t0 = time.time(); start = step
    if step == 0:
        checkpoint()
    while not done:
        stop = threading.Event(); seen = step
        try:
            for b in batches(tr, batch, seed + 1000 * epoch + step, pool_bytes, stop, repeats):
                if stage == "pre":
                    for gr in opt.param_groups:
                        gr["lr"] = lr * min(1.0, (step + 1) / warmup)
                loss = loss_fn(sh, ah, ls, b)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is {loss.item()} at step {step}")
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(P, 1.0); opt.step(); step += 1
                if stage == "pre" and step == 300 and loss.item() > math.log(batch) - 0.5:
                    raise RuntimeError(f"not learning: loss {loss.item():.2f} is still at chance ({math.log(batch):.2f})")
                if step - start in (1, 20) or step % 50 == 0:
                    el = time.time() - t0
                    print(f"step {step}/{max_steps} loss {loss.item():.4f} {el/60:.1f} min, about "
                          f"{(max_steps - step) * el / (step - start) / 60:.0f} min left", flush=True)
                done = step >= max_steps or (minutes is not None and time.time() - t0 > minutes * 60)
                if step % every == 0 or done:
                    checkpoint()
                if done:
                    break
        finally:
            stop.set()
        if step == seen:
            raise RuntimeError("no batches: the batch is larger than the training data")
        epoch += 1
    if dev == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    return f"{out}/best.pt"


def final_eval(paths, data, hold_gen, hold_hn):
    """Full held-out evaluation, one code path for every head."""
    G, H = [data.open(c) for c in hold_gen], [data.open(c, True) for c in hold_hn]
    rows = {}
    for name, p in paths.items():
        h = load_heads(p)
        rows[name] = {**eval_tricky(*h, H), **eval_general(*h, G)}
        print(f"{name:32s} tricky {rows[name]['tricky_top1']:.1%} (n={rows[name]['tricky_n']:,})   "
              f"general {rows[name]['general_top1']:.1%}", flush=True)
    return rows


# ---------------------------------------------------------------- sizing
def plan(preset, root, from_scratch=True):
    """Pick chunk counts, batches and steps from the preset, then shrink to what this machine has."""
    import psutil
    os.makedirs(root, exist_ok=True)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if dev == "cuda" else 0
    used = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(root) for f in fs) / 1e9
    disk = shutil.disk_usage(root).free / 1e9 + used
    ram = psutil.virtual_memory().total / 1e9
    p = {"smoke": dict(pre=1, mid=1, pre_steps=150, mid_steps=20, hold_hn=1, hold_gen=1),
         "standard": dict(pre=40, mid=8, pre_steps=4000, mid_steps=300, hold_hn=2, hold_gen=2),
         "large": dict(pre=90, mid=14, pre_steps=10000, mid_steps=600, hold_hn=2, hold_gen=2)}[preset]
    p["batch_pre"] = 16384 if vram > 20 else 8192
    p["batch_mid"] = 16384 if vram > 35 else 8192 if vram > 20 else 4096
    p["pool_bytes"] = ram * 1e9 * 0.12
    room = disk - 25                            # keep space for the Qwen3-8B demo and temp files
    if p["hold_hn"] == 2 and room < 60:
        p["hold_hn"] = p["hold_gen"] = 1; print("small disk: evaluating on one held-out chunk of each kind")
    hold = p["hold_hn"] * (QA_GB + NEG_GB) + p["hold_gen"] * QA_GB
    want = (p["pre"], p["mid"])
    p["mid"] = min(p["mid"], int((room - hold) / (QA_GB + NEG_GB)))
    p["pre"] = min(p["pre"], int((room - hold) / QA_GB)) if from_scratch else 0
    if p["mid"] < 1 or (from_scratch and p["pre"] < 1):
        raise RuntimeError(f"only {disk:.0f} GB of disk is usable; need at least {hold + 35:.0f} GB")
    if (p["pre"], p["mid"]) != want and from_scratch:
        print(f"disk limits this run to {p['pre']} pre / {p['mid']} mid chunks (preset asked for {want[0]} / {want[1]})")
    mid = [("shard_00", i) for i in range(p["mid"])]
    p["mid_chunks"] = mid
    # pre-training reuses the mid chunks, then moves on through the shards
    # chunks 0-27 of shard_00 are the only ones with training negatives; the rest are general Q&A
    p["pre_chunks"] = (mid + [("shard_05", i) for i in range(83)] + [("shard_00", i) for i in range(p["mid"], 28)])[:p["pre"]]
    p["hold_gen"], p["hold_hn"] = HOLD_GEN[:p["hold_gen"]], HOLD_HN[:p["hold_hn"]]
    print(f"GPU {vram:.0f} GB, RAM {ram:.0f} GB, usable disk {disk:.0f} GB")
    print(f"pre-train: {p['pre']} chunks ({p['pre']*0.1:.1f}M pairs), batch {p['batch_pre']}, {p['pre_steps']} steps" if from_scratch
          else "pre-train: skipped, using the authors' pre-trained head")
    print(f"mid-train: {p['mid']} chunks ({p['mid']*0.1:.1f}M pairs), batch {p['batch_mid']}, {p['mid_steps']} steps")
    print(f"peak disk about {hold + max(p['pre']*QA_GB, p['mid']*(QA_GB+NEG_GB)):.0f} GB")
    return p
