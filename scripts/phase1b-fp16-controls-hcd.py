import gc
import json
import math
import subprocess
import sys
import time

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers", "accelerate", "datasets"]
)

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda:0")
print(f"Device: {DEVICE}, GPU: {torch.cuda.get_device_name(0)}, Torch: {torch.__version__}", flush=True)

CALIB_PROSE = [
    "In classical mechanics, the principle of least action states that the path taken by a physical system between two states minimizes the action functional. This variational formulation unifies Newtonian dynamics with Lagrangian and Hamiltonian equations of motion across generalized coordinates.",
    "The Mediterranean Sea is connected to the Atlantic Ocean through the Strait of Gibraltar, a narrow waterway that regulates water exchange and salinity gradients. Deep dense water flows westward along the sill while warmer surface currents enter from the Atlantic.",
    "Modern relational databases rely on write-ahead logging to guarantee atomicity and durability after unexpected crashes. Every modification to a data page is first recorded sequentially in an append-only log file before dirty pages are flushed to disk storage.",
    "Photosynthesis in vascular plants converts solar radiation into chemical energy stored within carbohydrate bonds. Light-dependent reactions inside the thylakoid membrane generate ATP and NADPH, which subsequently drive carbon fixation throughout the Calvin cycle in the stroma.",
    "During the nineteenth century, railway expansion transformed regional trade networks by lowering overland freight costs and synchronizing municipal timekeeping. Standard gauge tracks eventually allowed rolling stock to cross provincial borders without transferring cargo between wagons.",
    "Statistical inference distinguishes between point estimation and interval estimation when characterizing unknown population parameters from finite samples. Maximum likelihood estimators enjoy asymptotic efficiency under mild regularity conditions on the underlying probability density.",
    "Architectural acoustics studies how sound waves reflect, diffract, and decay inside enclosed performance halls. Designers balance early lateral reflections for spatial warmth against excessive reverberation times that blur rapid speech articulation and orchestral transients.",
    "Plate tectonics explains continental drift, mountain building, and oceanic trench formation through the slow convection of the Earth's mantle. Subduction zones recycle dense basaltic lithosphere back into the interior while triggering volcanic arcs along continental margins.",
]

CALIB_CODE = [
    "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    res, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            res.append(left[i]); i += 1\n        else:\n            res.append(right[j]); j += 1\n    return res + left[i:] + right[j:]\n",
    "import heapq\ndef dijkstra(graph, start):\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
    "class RingBuffer:\n    def __init__(self, cap):\n        self.buf = [None] * cap\n        self.cap = cap\n        self.head = 0\n        self.size = 0\n    def push(self, x):\n        idx = (self.head + self.size) % self.cap\n        self.buf[idx] = x\n        if self.size < self.cap:\n            self.size += 1\n        else:\n            self.head = (self.head + 1) % self.cap\n",
    "def lru_cache_sim(keys, capacity):\n    order = []\n    hits = 0\n    for k in keys:\n        if k in order:\n            hits += 1\n            order.remove(k)\n        elif len(order) >= capacity:\n            order.pop(0)\n        order.append(k)\n    return hits, order\n",
]

NON_DP_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")


def quant_int8_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(x / scale).clamp(-127.0, 127.0) * scale


def quant_int4_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(x / scale).clamp(-7.0, 7.0) * scale


def build_chunks(tok, texts, seq_len=256, max_chunks=64):
    joined = "\n\n".join([t for t in texts if t and len(t.strip()) > 0])
    ids = tok(joined, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(max_chunks, ids.numel() // seq_len)
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n)]


def _group_key(name):
    parts = name.split(".")
    proj = parts[-1]
    prefix = ".".join(parts[:-1])
    if proj in ("q_proj", "k_proj", "v_proj"):
        return prefix + ".qkv_in"
    if proj in ("gate_proj", "up_proj"):
        return prefix + ".gu_in"
    return name


def get_targets(model):
    non_dp, dp = [], []
    for name, mod in model.named_modules():
        last = name.split(".")[-1]
        if hasattr(mod, "weight"):
            if last in NON_DP_PROJS:
                non_dp.append((name, mod))
            elif last == "down_proj":
                dp.append((name, mod))
    return non_dp, dp


@torch.no_grad()
def run_mechanism(model, tok, target_layers):
    def collect(texts):
        store = {l: [] for l in target_layers}
        tok_lists = {l: [] for l in target_layers}
        hooks = []
        for l in target_layers:
            def _make(li):
                def _hk(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    store[li].append(h[0].detach().float().cpu())
                return _hk
            hooks.append(model.model.layers[l].register_forward_hook(_make(l)))
        for t in texts:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=160).input_ids.to(DEVICE)
            toks = [tok.decode([i]) for i in ids[0].tolist()]
            model(input_ids=ids)
            for l in target_layers:
                tok_lists[l].extend(toks)
        for hk in hooks:
            hk.remove()
        return {l: torch.cat(store[l], dim=0) for l in target_layers}, tok_lists

    ph, ptoks = collect(CALIB_PROSE)
    ch, ctoks = collect(CALIB_CODE)
    mech = {}
    for l in target_layers:
        Hp, Hc = ph[l], ch[l]
        _, Sp, Vtp = torch.linalg.svd(Hp - Hp.mean(0, keepdim=True), full_matrices=False)
        _, Sc, Vtc = torch.linalg.svd(Hc - Hc.mean(0, keepdim=True), full_matrices=False)
        s2 = Sp ** 2
        p = s2 / s2.sum().clamp(min=1e-12)
        erank = math.exp(-(p * p.clamp(min=1e-12).log()).sum().item())
        sv1 = (s2[0] / s2.sum().clamp(min=1e-12)).item()
        v1 = Vtp[0]
        eff_sup = (1.0 / (v1 ** 4).sum().clamp(min=1e-12)).item()
        top8 = sorted(v1.abs().tolist(), reverse=True)[:8]
        cos1 = abs((Vtp[0] @ Vtc[0]).item())
        ang2 = torch.linalg.svdvals(Vtp[:2] @ Vtc[:2].T).clamp(0, 1).tolist()
        ang4 = torch.linalg.svdvals(Vtp[:4] @ Vtc[:4].T).clamp(0, 1).tolist()

        proj_p = (Hp @ v1).abs()
        top_p = [(ptoks[l][i], round(proj_p[i].item(), 1)) for i in torch.topk(proj_p, k=6).indices.tolist()]

        dp = model.model.layers[l].mlp.down_proj
        W = dp.weight.detach().float()
        top16 = torch.topk(v1.abs(), k=16).indices.to(W.device)
        rnd16 = torch.randperm(W.shape[0], device=W.device)[:16]
        W_top, W_rnd = W[top16], W[rnd16]
        sgn = torch.sign(v1[top16.cpu()]).to(W.device).unsqueeze(1)
        W_ta = F.normalize(W_top * sgn, dim=-1)
        cm_t = W_ta @ W_ta.T
        off_t = (cm_t.sum() - 16.0) / (16.0 * 15.0)
        W_rn = F.normalize(W_rnd, dim=-1)
        cm_r = W_rn @ W_rn.T
        off_r = (cm_r.abs().sum() - 16.0) / (16.0 * 15.0)

        mech[f"L{l}"] = {
            "erank": round(erank, 2),
            "sv1_frac": round(sv1, 4),
            "eff_support_v1": round(eff_sup, 2),
            "top8_abs_v1": [round(x, 4) for x in top8],
            "cos_v1_prose_code": round(cos1, 4),
            "principal_cos_2d": [round(x, 4) for x in ang2],
            "principal_cos_4d": [round(x, 4) for x in ang4],
            "top_sink_tokens_prose": top_p,
            "weight_alignment": {
                "down_proj_top16_nonzero_frac": round((W_top.abs() > 1e-6).float().mean().item(), 4),
                "down_proj_rand16_nonzero_frac": round((W_rnd.abs() > 1e-6).float().mean().item(), 4),
                "down_proj_top16_signed_row_cos": round(off_t.item(), 4),
                "down_proj_rand16_abs_row_cos": round(off_r.item(), 4),
                "down_proj_top16_row_l2": round(W_top.norm(dim=-1).mean().item(), 4),
                "down_proj_rand16_row_l2": round(W_rnd.norm(dim=-1).mean().item(), 4),
            },
        }
    return mech


@torch.no_grad()
def calibrate(model, calib_chunks, max_rank=4, max_k=4):
    non_dp, _ = get_targets(model)
    acts = {}
    hooks = []
    seen = set()
    for name, mod in non_dp:
        gk = _group_key(name)
        if gk in seen:
            continue
        seen.add(gk)
        acts[gk] = []

        def _make(key):
            def _hk(m, inp):
                x = inp[0][0].detach().float().cpu()
                if x.shape[0] > 64:
                    x = x[::4]
                acts[key].append(x)
            return _hk

        hooks.append(mod.register_forward_pre_hook(_make(gk)))

    for ids in calib_chunks:
        model(input_ids=ids.to(DEVICE))
    for hk in hooks:
        hk.remove()

    gcalib = {}
    gstats = {}
    for gk, chunks in acts.items():
        X = torch.cat(chunks, dim=0)
        _, S, Vt = torch.linalg.svd(X, full_matrices=False)
        V_r = Vt[:max_rank].T.contiguous()
        top_axes = torch.topk((X ** 2).mean(dim=0), k=max_k).indices
        X_sub = X[:256]
        mse_raw = (X_sub - quant_int4_absmax(X_sub)).pow(2).mean().item()
        c1 = X_sub @ V_r[:, :1]
        mse_hcd1 = ((X_sub - c1 @ V_r[:, :1].T) - quant_int4_absmax(X_sub - c1 @ V_r[:, :1].T)).pow(2).mean().item()
        X_ax1 = X_sub.clone()
        X_ax1[:, top_axes[:1]] = 0.0
        mse_ax1 = (X_ax1 - quant_int4_absmax(X_ax1)).pow(2).mean().item()
        X_ax4 = X_sub.clone()
        X_ax4[:, top_axes] = 0.0
        mse_ax4 = (X_ax4 - quant_int4_absmax(X_ax4)).pow(2).mean().item()
        s2 = S ** 2
        gcalib[gk] = {"V_r": V_r, "top_axes": top_axes}
        gstats[gk] = {
            "sv1": (s2[0] / s2.sum().clamp(min=1e-12)).item(),
            "eff_sup": (1.0 / (V_r[:, 0] ** 4).sum().clamp(min=1e-12)).item(),
            "hcd1_mse": mse_hcd1 / max(mse_raw, 1e-12),
            "ax1_mse": mse_ax1 / max(mse_raw, 1e-12),
            "ax4_mse": mse_ax4 / max(mse_raw, 1e-12),
        }

    mod_calib = {}
    for name, mod in non_dp:
        gk = _group_key(name)
        V_r = gcalib[gk]["V_r"].to(DEVICE)
        top_axes = gcalib[gk]["top_axes"].to(DEVICE)
        bias = getattr(mod, "bias", None)
        out_v = mod(V_r.T.to(torch.bfloat16)).float()
        if bias is not None:
            out_v = out_v - bias.float().unsqueeze(0)
        U_r = out_v.T.contiguous()
        E_k = torch.zeros((max_k, V_r.shape[0]), device=DEVICE, dtype=torch.bfloat16)
        E_k[torch.arange(max_k, device=DEVICE), top_axes] = 1.0
        out_e = mod(E_k).float()
        if bias is not None:
            out_e = out_e - bias.float().unsqueeze(0)
        U_ax = out_e.T.contiguous()
        mod_calib[name] = {"V_r": V_r, "U_r": U_r, "top_axes": top_axes, "U_ax": U_ax}

    fam_summary = {}
    for fam in ("qkv_in", "gu_in", "o_proj"):
        ks = [k for k in gstats if k.endswith(fam)]
        if ks:
            fam_summary[fam] = {
                "mean_sv1": round(float(np.mean([gstats[k]["sv1"] for k in ks])), 3),
                "mean_eff_sup": round(float(np.mean([gstats[k]["eff_sup"] for k in ks])), 2),
                "hcd1_over_raw_mse": round(float(np.mean([gstats[k]["hcd1_mse"] for k in ks])), 4),
                "ax1_over_raw_mse": round(float(np.mean([gstats[k]["ax1_mse"] for k in ks])), 4),
                "ax4_over_raw_mse": round(float(np.mean([gstats[k]["ax4_mse"] for k in ks])), 4),
            }
    return mod_calib, fam_summary


@torch.no_grad()
def eval_regime(model, chunks, mod_calib, mode, rank=1):
    non_dp, dp = get_targets(model)
    hooks, ctx = [], {}
    if mode != "bf16":
        for name, mod in non_dp:
            if mode == "int4_absmax":
                def _p(m, inp):
                    x = inp[0]
                    return (quant_int4_absmax(x.float()).to(x.dtype),) + inp[1:]
                hooks.append(mod.register_forward_pre_hook(_p))
            elif mode == "axis_split":
                mc = mod_calib[name]
                ax, u = mc["top_axes"][:rank], mc["U_ax"][:, :rank]
                def _mk(nm, ax_i, um):
                    def _pre(m, inp):
                        x = inp[0]
                        xf = x.float().clone()
                        ctx[nm] = xf[..., ax_i]
                        xf[..., ax_i] = 0.0
                        return (quant_int4_absmax(xf).to(x.dtype),) + inp[1:]
                    def _post(m, inp, out):
                        return out + (ctx.pop(nm) @ um.T).to(out.dtype)
                    return _pre, _post
                p, q = _mk(name, ax, u)
                hooks.append(mod.register_forward_pre_hook(p))
                hooks.append(mod.register_forward_hook(q))
            elif mode == "hcd":
                mc = mod_calib[name]
                v, u = mc["V_r"][:, :rank], mc["U_r"][:, :rank]
                def _mk(nm, vm, um):
                    def _pre(m, inp):
                        x = inp[0]
                        xf = x.float()
                        c = xf @ vm
                        ctx[nm] = c
                        return (quant_int4_absmax(xf - c @ vm.T).to(x.dtype),) + inp[1:]
                    def _post(m, inp, out):
                        return out + (ctx.pop(nm) @ um.T).to(out.dtype)
                    return _pre, _post
                p, q = _mk(name, v, u)
                hooks.append(mod.register_forward_pre_hook(p))
                hooks.append(mod.register_forward_hook(q))
        for _, mod in dp:
            def _dp(m, inp):
                x = inp[0]
                return (quant_int8_absmax(x.float()).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_dp))

    total_nll, total_tok = 0.0, 0
    for ids in chunks:
        ids = ids.to(DEVICE)
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        labels = ids[:, 1:]
        total_nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum").item()
        total_tok += labels.numel()
    for hk in hooks:
        hk.remove()
    ctx.clear()
    return round(math.exp(total_nll / max(total_tok, 1)), 4)


MODELS = [
    ("tiiuae/Falcon3-1B-Instruct", [2, 12]),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", [1, 6]),
    ("Qwen/Qwen2.5-1.5B-Instruct", [2, 14]),
]

CONFIGS = [
    ("BF16_baseline", "bf16", 0),
    ("A48_INT4_absmax", "int4_absmax", 0),
    ("A48_AxisSplit_k1", "axis_split", 1),
    ("A48_AxisSplit_k4", "axis_split", 4),
    ("A48_HCD_r1", "hcd", 1),
    ("A48_HCD_r2", "hcd", 2),
    ("A48_HCD_r4", "hcd", 4),
]

wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

t0 = time.time()
out = {"models": {}}

for model_id, mech_layers in MODELS:
    print(f"\n==================== {model_id} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False
    )
    model.eval()

    mech = run_mechanism(model, tok, mech_layers)
    for lk, mv in mech.items():
        print(f"  [Mech {lk}] erank={mv['erank']}, sv1={mv['sv1_frac']}, eff_sup={mv['eff_support_v1']}, ang2D={mv['principal_cos_2d']}, w={mv['weight_alignment']}", flush=True)

    calib_chunks = build_chunks(tok, wt_train["text"][:1500], seq_len=256, max_chunks=24)
    eval_chunks = build_chunks(tok, wt_test["text"], seq_len=256, max_chunks=64)
    mod_calib, fam_sum = calibrate(model, calib_chunks, max_rank=4, max_k=4)
    print("  [Fam]", fam_sum, flush=True)

    ppl = {}
    for cname, mode, rk in CONFIGS:
        p = eval_regime(model, eval_chunks, mod_calib, mode, rank=rk)
        ppl[cname] = p
        print(f"  [PPL] {cname:18s}: WT2={p}", flush=True)

    out["models"][model_id] = {
        "mechanism": mech,
        "fam_summary": fam_sum,
        "wikitext2_ppl": ppl,
    }
    del model, mod_calib
    gc.collect()
    torch.cuda.empty_cache()

out["elapsed_sec"] = round(time.time() - t0, 2)
with open("phase1b_fp16_controls_results.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nDONE in {out['elapsed_sec']}s", flush=True)
