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
print(f"Device: {DEVICE}, GPU: {torch.cuda.get_device_name(0)}", flush=True)


def quant_int8_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(x / scale).clamp(-127.0, 127.0) * scale


def quant_int4_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(x / scale).clamp(-7.0, 7.0) * scale


def fwht_block(x, block_size):
    orig = x.shape
    h = x.reshape(-1, orig[-1] // block_size, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2)
        step *= 2
    return h.reshape(orig) / math.sqrt(block_size)


# ---------------------------------------------------------------------------
# Part 1: Real GPU Microbenchmark (Transform + INT4 Quant Overhead on T4)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_microbenchmark():
    print("\n================ MICROBENCHMARK (Tesla T4) ================", flush=True)
    bench = {}
    shapes = [
        ("prefill_2048x2560", 2048, 2560, 512),
        ("prefill_4096x2560", 4096, 2560, 512),
        ("prefill_2048x3072", 2048, 3072, 512),
        ("decode_1x2560", 1, 2560, 512),
        ("decode_8x2560", 8, 2560, 512),
        ("decode_1x3072", 1, 3072, 512),
    ]

    def _time_fn(fn, warmup=30, iters=150):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return round(ev0.elapsed_time(ev1) / iters, 5)

    for tag, M, D, bs in shapes:
        x = torch.randn((M, D), device=DEVICE, dtype=torch.bfloat16)
        V1 = F.normalize(torch.randn((D, 1), device=DEVICE, dtype=torch.bfloat16), dim=0)
        V2 = torch.linalg.qr(torch.randn((D, 2), device=DEVICE, dtype=torch.float32))[0].to(torch.bfloat16)
        U1 = torch.randn((D, 1), device=DEVICE, dtype=torch.bfloat16)
        U2 = torch.randn((D, 2), device=DEVICE, dtype=torch.bfloat16)
        U4 = torch.randn((D, 4), device=DEVICE, dtype=torch.bfloat16)
        ax4 = torch.arange(4, device=DEVICE)

        t_q = _time_fn(lambda: quant_int4_absmax(x))
        t_ax4 = _time_fn(lambda: (quant_int4_absmax(x.index_fill(-1, ax4, 0.0)), x[:, ax4] @ U4.T))
        def _hcd1():
            c = x @ V1
            return quant_int4_absmax(x - c @ V1.T), c @ U1.T
        def _hcd2():
            c = x @ V2
            return quant_int4_absmax(x - c @ V2.T), c @ U2.T
        def _had():
            return quant_int4_absmax(fwht_block(x, bs))

        t_hcd1 = _time_fn(_hcd1)
        t_hcd2 = _time_fn(_hcd2)
        t_had = _time_fn(_had)

        bench[tag] = {
            "INT4_only_ms": t_q,
            "AxisSplit_k4_ms": t_ax4,
            "HCD_r1_ms": t_hcd1,
            "HCD_r2_ms": t_hcd2,
            "BlockHad_b512_ms": t_had,
            "speedup_hcd1_vs_had": round(t_had / max(t_hcd1, 1e-6), 2),
            "speedup_hcd2_vs_had": round(t_had / max(t_hcd2, 1e-6), 2),
        }
        print(f"  {tag:20s}: INT4={t_q:.4f}ms | Ax4={t_ax4:.4f}ms | HCD1={t_hcd1:.4f}ms | HCD2={t_hcd2:.4f}ms | Had={t_had:.4f}ms (HCD2 vs Had: {bench[tag]['speedup_hcd2_vs_had']:.2f}x)", flush=True)
    return bench


# ---------------------------------------------------------------------------
# Part 2: Unified End-to-End Selection & Hybrid (1 Sink + 1 Residual) Check
# ---------------------------------------------------------------------------
def build_chunks(tok, texts, seq_len=256, max_chunks=64):
    joined = "\n\n".join([t for t in texts if t and len(t.strip()) > 0])
    ids = tok(joined, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(max_chunks, ids.numel() // seq_len)
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n)]


RESID_PROJS = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")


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
    resid, o_list, dp = [], [], []
    for name, mod in model.named_modules():
        last = name.split(".")[-1]
        if hasattr(mod, "weight"):
            if last in RESID_PROJS:
                resid.append((name, mod))
            elif last == "o_proj":
                o_list.append((name, mod))
            elif last == "down_proj":
                dp.append((name, mod))
    return resid, o_list, dp


@torch.no_grad()
def calibrate_all(model, calib_chunks, max_k=4):
    resid, _, _ = get_targets(model)
    group_to_mods = {}
    acts = {}
    hooks = []
    for name, mod in resid:
        gk = _group_key(name)
        group_to_mods.setdefault(gk, []).append((name, mod))
        if gk not in acts:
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

    mod_calib = {}
    for gk, mods in group_to_mods.items():
        X = torch.cat(acts[gk], dim=0)
        # 1) Uncentered SVD (sink direction)
        _, _, Vt = torch.linalg.svd(X, full_matrices=False)
        V_u = Vt[:2].T.contiguous().to(DEVICE)
        # 2) Centered SVD
        mu = X.mean(dim=0, keepdim=True)
        _, _, Vtc = torch.linalg.svd(X - mu, full_matrices=False)
        V_c = Vtc[:2].T.contiguous().to(DEVICE)
        # 3) Quantization-residual SVD
        E_q = X - quant_int4_absmax(X)
        _, _, Vte = torch.linalg.svd(E_q, full_matrices=False)
        V_e = Vte[:2].T.contiguous().to(DEVICE)
        # 4) Mixed orthogonal basis: 1 uncentered sink + 1 residual (Gram-Schmidt)
        v1 = V_u[:, :1]
        v2_raw = V_e[:, :1] - (V_e[:, :1].T @ v1) * v1
        if v2_raw.norm() < 1e-6:
            v2_raw = V_u[:, 1:2]
        else:
            v2_raw = F.normalize(v2_raw, dim=0)
        V_ue = torch.cat([v1, v2_raw], dim=1).contiguous()

        top_axes = torch.topk((X ** 2).mean(dim=0), k=max_k).indices.to(DEVICE)

        for name, mod in mods:
            bias = getattr(mod, "bias", None)

            def _exact_u(mat_d_r):
                out_v = mod(mat_d_r.T.to(torch.bfloat16)).float()
                if bias is not None:
                    out_v = out_v - bias.float().unsqueeze(0)
                return out_v.T.contiguous()

            E_k = torch.zeros((max_k, V_u.shape[0]), device=DEVICE, dtype=torch.bfloat16)
            E_k[torch.arange(max_k, device=DEVICE), top_axes] = 1.0
            out_e = mod(E_k).float()
            if bias is not None:
                out_e = out_e - bias.float().unsqueeze(0)
            U_ax = out_e.T.contiguous()

            mod_calib[name] = {
                "V_u": V_u, "U_u": _exact_u(V_u),
                "V_c": V_c, "U_c": _exact_u(V_c),
                "V_e": V_e, "U_e": _exact_u(V_e),
                "V_ue": V_ue, "U_ue": _exact_u(V_ue),
                "top_axes": top_axes, "U_ax": U_ax,
            }
    return mod_calib


@torch.no_grad()
def eval_ppl(model, chunks):
    if not chunks:
        return None
    total_nll, total_tok = 0.0, 0
    for ids in chunks:
        ids = ids.to(DEVICE)
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        labels = ids[:, 1:]
        total_nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum").item()
        total_tok += labels.numel()
    return round(math.exp(total_nll / max(total_tok, 1)), 4)


@torch.no_grad()
def eval_method(model, chunks, mod_calib, method):
    if method == "BF16":
        return eval_ppl(model, chunks)
    resid, o_list, dp = get_targets(model)
    hooks, ctx = [], {}

    for name, mod in resid:
        if method == "int4":
            def _p(m, inp):
                x = inp[0]
                return (quant_int4_absmax(x.float()).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))
        elif method in ("ax1", "ax4"):
            k = 1 if method == "ax1" else 4
            mc = mod_calib[name]
            ax, u = mc["top_axes"][:k], mc["U_ax"][:, :k]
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
        else:
            mc = mod_calib[name]
            key = {"hcd_u2": "u", "hcd_c2": "c", "hcd_e2": "e", "hcd_ue2": "ue"}[method]
            v, u = mc[f"V_{key}"], mc[f"U_{key}"]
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

    for _, mod in o_list + dp:
        def _i8(m, inp):
            x = inp[0]
            return (quant_int8_absmax(x.float()).to(x.dtype),) + inp[1:]
        hooks.append(mod.register_forward_pre_hook(_i8))

    ppl = eval_ppl(model, chunks)
    for hk in hooks:
        hk.remove()
    ctx.clear()
    return ppl


t0 = time.time()
out = {"microbenchmark": run_microbenchmark(), "models": {}}

wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
c4_texts = []
try:
    c4_ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    for idx, row in enumerate(c4_ds):
        c4_texts.append(row["text"])
        if idx >= 120:
            break
except Exception as e:
    print(f"[WARN] C4 load failed: {e}", flush=True)

MODELS = [
    ("tiiuae/Falcon-E-3B-Instruct", "bfloat16"),
    ("microsoft/bitnet-b1.58-2B-4T", None),
    ("tiiuae/Falcon-E-1B-Instruct", "bfloat16"),
]
SELECT_POOL = ["ax4", "hcd_u2", "hcd_c2", "hcd_e2", "hcd_ue2"]
ALL_METHODS = ["BF16", "int4", "ax1", "ax4", "hcd_u2", "hcd_c2", "hcd_e2", "hcd_ue2"]

for model_id, rev in MODELS:
    print(f"\n==================== {model_id} ====================", flush=True)
    kw = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}, "trust_remote_code": False}
    if rev is not None:
        kw["revision"] = rev
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()

    calib_chunks = build_chunks(tok, wt_train["text"][:1500], seq_len=256, max_chunks=24)
    val_chunks = build_chunks(tok, wt_train["text"][1500:2500], seq_len=256, max_chunks=16)
    wt_chunks = build_chunks(tok, wt_test["text"], seq_len=256, max_chunks=64)
    c4_chunks = build_chunks(tok, c4_texts, seq_len=256, max_chunks=40) if c4_texts else []

    mod_calib = calibrate_all(model, calib_chunks, max_k=4)

    # Disjoint val selection across global policies
    val_scores = {}
    for m in SELECT_POOL:
        vp = eval_method(model, val_chunks, mod_calib, m)
        val_scores[m] = vp
        print(f"  [VAL ] {m:10s}: {vp:.4f}", flush=True)
    winner = min(SELECT_POOL, key=lambda k: val_scores[k])
    print(f"  --> E2E Val-Selected Winner: {winner} (val={val_scores[winner]:.4f})", flush=True)

    # Held-out test evaluation
    wt_res, c4_res = {}, {}
    for m in ALL_METHODS:
        wp = eval_method(model, wt_chunks, mod_calib, m)
        cp = eval_method(model, c4_chunks, mod_calib, m) if c4_chunks else None
        wt_res[m] = wp
        c4_res[m] = cp
        mark = "  <-- VAL WINNER" if m == winner else ""
        print(f"  [TEST] {m:10s}: WT2={wp} | C4={cp}{mark}", flush=True)

    out["models"][model_id] = {
        "val_scores": val_scores,
        "val_winner": winner,
        "wikitext2": wt_res,
        "c4": c4_res,
    }
    del model, mod_calib
    gc.collect()
    torch.cuda.empty_cache()

out["elapsed_sec"] = round(time.time() - t0, 2)
with open("phase3_e2e_results.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nDONE in {out['elapsed_sec']}s", flush=True)
