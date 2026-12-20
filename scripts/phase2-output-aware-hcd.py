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
def calibrate_and_select(model, calib_chunks, max_rank=4, max_k=4):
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
    sel_counts_r1 = {}
    sel_counts_hyb2 = {}
    sel_counts_err = {}

    for gk, mods in group_to_mods.items():
        X = torch.cat(acts[gk], dim=0)  # [N, D]
        X_dev = X[:256].to(DEVICE)

        # Candidate directions
        _, _, Vt = torch.linalg.svd(X, full_matrices=False)
        V_u = Vt[:max_rank].T.contiguous().to(DEVICE)  # uncentered

        mu = X.mean(dim=0, keepdim=True)
        _, _, Vtc = torch.linalg.svd(X - mu, full_matrices=False)
        V_c = Vtc[:max_rank].T.contiguous().to(DEVICE)  # centered

        # Quantization-error SVD: target actual residual X - Q_INT4(X)
        E_q = X - quant_int4_absmax(X)
        _, _, Vte = torch.linalg.svd(E_q, full_matrices=False)
        V_e = Vte[:max_rank].T.contiguous().to(DEVICE)

        top_axes = torch.topk((X ** 2).mean(dim=0), k=max_k).indices.to(DEVICE)

        # Build residual errors dx = x_hat - x on calibration slice X_dev
        def _dx_int4():
            return quant_int4_absmax(X_dev) - X_dev

        def _dx_ax(k):
            xp = X_dev.clone()
            ax = top_axes[:k]
            c = xp[:, ax]
            xp[:, ax] = 0.0
            xq = quant_int4_absmax(xp)
            xq[:, ax] = c
            return xq - X_dev

        def _dx_hcd(V_mat, r):
            v = V_mat[:, :r]
            c = X_dev @ v
            xp = X_dev - c @ v.T
            xq = quant_int4_absmax(xp) + c @ v.T
            return xq - X_dev

        cands = {
            "int4": _dx_int4(),
            "ax1": _dx_ax(1),
            "ax4": _dx_ax(4),
            "hcd_u1": _dx_hcd(V_u, 1),
            "hcd_u2": _dx_hcd(V_u, 2),
            "hcd_c1": _dx_hcd(V_c, 1),
            "hcd_c2": _dx_hcd(V_c, 2),
            "hcd_e1": _dx_hcd(V_e, 1),
            "hcd_e2": _dx_hcd(V_e, 2),
        }

        # Exact output-space MSE summed across all linear modules sharing input gk
        out_mse = {k: 0.0 for k in cands}
        for _, mod in mods:
            bias = getattr(mod, "bias", None)
            for ck, dx in cands.items():
                dy = mod(dx.to(torch.bfloat16)).float()
                if bias is not None:
                    dy = dy - bias.float().unsqueeze(0)
                out_mse[ck] += dy.pow(2).sum().item()

        # Select best per-group candidate under each fair budget policy
        best_r1 = min(("int4", "ax1", "hcd_u1", "hcd_c1", "hcd_e1"), key=lambda k: out_mse[k])
        best_hyb2 = min(("int4", "ax4", "hcd_u2", "hcd_c2", "hcd_e2"), key=lambda k: out_mse[k])
        best_err = min(("int4", "hcd_u1", "hcd_c1", "hcd_e1"), key=lambda k: out_mse[k])

        sel_counts_r1[best_r1] = sel_counts_r1.get(best_r1, 0) + 1
        sel_counts_hyb2[best_hyb2] = sel_counts_hyb2.get(best_hyb2, 0) + 1
        sel_counts_err[best_err] = sel_counts_err.get(best_err, 0) + 1

        # Precompute exact U = W V matrices for every module in group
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
                "top_axes": top_axes, "U_ax": U_ax,
                "best_r1": best_r1,
                "best_hyb2": best_hyb2,
                "best_err": best_err,
            }

    stats = {
        "total_groups": len(group_to_mods),
        "sel_counts_r1": sel_counts_r1,
        "sel_counts_hyb2": sel_counts_hyb2,
        "sel_counts_err": sel_counts_err,
    }
    return mod_calib, stats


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
def eval_method(model, chunks, mod_calib, method_name):
    if method_name == "BF16":
        return eval_ppl(model, chunks)

    resid, o_list, dp = get_targets(model)
    hooks, ctx = [], {}

    def _attach_spec(name, mod, spec):
        if spec == "int4":
            def _p(m, inp):
                x = inp[0]
                return (quant_int4_absmax(x.float()).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))
            return

        mc = mod_calib[name]
        if spec in ("ax1", "ax4"):
            k = 1 if spec == "ax1" else 4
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
            return

        # HCD variants: hcd_{u,c,e}{1,2}
        kind = spec[4]   # u, c, or e
        r = int(spec[5])
        v = mc[f"V_{kind}"][:, :r]
        u = mc[f"U_{kind}"][:, :r]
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

    for name, mod in resid:
        mc = mod_calib[name]
        if method_name == "OutAware_r1":
            spec = mc["best_r1"]
        elif method_name == "OutAware_Hybrid_r2":
            spec = mc["best_hyb2"]
        elif method_name == "OutAware_HCD_only_r1":
            spec = mc["best_err"]
        else:
            spec = method_name
        _attach_spec(name, mod, spec)

    # Keep o_proj and down_proj at INT8 per-token absmax (matching clean W1.58A4.8 resid regime)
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

METHODS = [
    "BF16",
    "int4",
    "ax1",
    "ax4",
    "hcd_u1",
    "hcd_u2",
    "hcd_c1",
    "hcd_e1",
    "hcd_e2",
    "OutAware_HCD_only_r1",
    "OutAware_r1",
    "OutAware_Hybrid_r2",
]

t0 = time.time()
out = {"models": {}}

for model_id, rev in MODELS:
    print(f"\n==================== {model_id} ====================", flush=True)
    kw = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}, "trust_remote_code": False}
    if rev is not None:
        kw["revision"] = rev
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()

    calib_chunks = build_chunks(tok, wt_train["text"][:1500], seq_len=256, max_chunks=24)
    wt_chunks = build_chunks(tok, wt_test["text"], seq_len=256, max_chunks=64)
    c4_chunks = build_chunks(tok, c4_texts, seq_len=256, max_chunks=40) if c4_texts else []

    mod_calib, cal_stats = calibrate_and_select(model, calib_chunks, max_rank=4, max_k=4)
    print(f"  [Calib] {cal_stats}", flush=True)

    res = {"wikitext2": {}, "c4": {}}
    for m in METHODS:
        wp = eval_method(model, wt_chunks, mod_calib, m)
        cp = eval_method(model, c4_chunks, mod_calib, m) if c4_chunks else None
        res["wikitext2"][m] = wp
        res["c4"][m] = cp
        print(f"  [PPL] {m:22s}: WT2={wp} | C4={cp}", flush=True)

    out["models"][model_id] = {"calib_stats": cal_stats, "ppl": res}
    del model, mod_calib
    gc.collect()
    torch.cuda.empty_cache()

out["elapsed_sec"] = round(time.time() - t0, 2)
with open("phase2_oahcd_results.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nDONE in {out['elapsed_sec']}s", flush=True)
