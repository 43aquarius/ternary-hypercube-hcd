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


# ---------------------------------------------------------------------------
# Quantizers & Transforms
# ---------------------------------------------------------------------------
def quant_int8_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(x / scale).clamp(-127.0, 127.0) * scale


def quant_int4_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(x / scale).clamp(-7.0, 7.0) * scale


def quant_int4_group(x, group_size=128):
    D = x.shape[-1]
    pad = (group_size - (D % group_size)) % group_size
    xp = F.pad(x, (0, pad)) if pad > 0 else x
    xg = xp.reshape(*x.shape[:-1], -1, group_size)
    scale = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    qg = torch.round(xg / scale).clamp(-7.0, 7.0) * scale
    xr = qg.reshape(*x.shape[:-1], D + pad)
    return xr[..., :D] if pad > 0 else xr


def fwht_block(x, block_size=512):
    orig = x.shape
    D = orig[-1]
    pad = (block_size - (D % block_size)) % block_size
    xp = F.pad(x, (0, pad)) if pad > 0 else x
    h = xp.reshape(-1, (D + pad) // block_size, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2)
        step *= 2
    out = h.reshape(*orig[:-1], D + pad) / math.sqrt(block_size)
    return out[..., :D] if pad > 0 else out


def crest_factor(x):
    # x: [N, D]
    rms = x.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    mx = x.abs().amax(dim=-1)
    return (mx / rms).mean().item()


# ---------------------------------------------------------------------------
# Data Helpers (Identical Splits to Phase 1A / 2 / 3)
# ---------------------------------------------------------------------------
def build_chunks(tok, texts, seq_len=256, max_chunks=64):
    joined = "\n\n".join([t for t in texts if t and len(t.strip()) > 0])
    ids = tok(joined, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(max_chunks, ids.numel() // seq_len)
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n)]


def load_zs_tasks(max_n=400):
    tasks = {}
    for cfg, tkey in [("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")]:
        try:
            ds = load_dataset("allenai/ai2_arc", cfg, split="validation")
            items = []
            for r in ds:
                labels, texts = r["choices"]["label"], r["choices"]["text"]
                if r["answerKey"] not in labels or len(texts) < 2:
                    continue
                items.append({
                    "prompt": f"Question: {r['question']}\nAnswer:",
                    "choices": [" " + t for t in texts],
                    "gold": labels.index(r["answerKey"]),
                    "norm": True,
                })
                if len(items) >= max_n:
                    break
            tasks[tkey] = items
        except Exception as e:
            print(f"  [WARN] {tkey}: {e}", flush=True)

    try:
        ds = load_dataset("allenai/openbookqa", "main", split="validation")
        items = []
        for r in ds:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            if r["answerKey"] not in labels or len(texts) < 2:
                continue
            items.append({
                "prompt": r["question_stem"],
                "choices": [" " + t for t in texts],
                "gold": labels.index(r["answerKey"]),
                "norm": True,
            })
            if len(items) >= max_n:
                break
        tasks["openbookqa"] = items
    except Exception as e:
        print(f"  [WARN] openbookqa: {e}", flush=True)

    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        items = []
        for r in ds:
            sent = r["sentence"]
            if "_" not in sent:
                continue
            pre, post = sent.split("_", 1)
            items.append({
                "prompt": pre.rstrip(),
                "choices": [" " + r["option1"] + post, " " + r["option2"] + post],
                "gold": int(r["answer"]) - 1,
                "norm": False,
            })
            if len(items) >= max_n:
                break
        tasks["winogrande"] = items
    except Exception as e:
        print(f"  [WARN] winogrande: {e}", flush=True)

    try:
        ds = load_dataset("google/boolq", split="validation")
        items = []
        for r in ds:
            items.append({
                "prompt": f"{r['passage'][:400]}\nQuestion: {r['question']}?\nAnswer:",
                "choices": [" no", " yes"],
                "gold": 1 if r["answer"] else 0,
                "norm": False,
            })
            if len(items) >= max_n:
                break
        tasks["boolq"] = items
    except Exception as e:
        print(f"  [WARN] boolq: {e}", flush=True)

    try:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        items = []
        for r in ds:
            if not r["label"].isdigit():
                continue
            items.append({
                "prompt": r["ctx"],
                "choices": [" " + e for e in r["endings"]],
                "gold": int(r["label"]),
                "norm": True,
            })
            if len(items) >= max_n:
                break
        tasks["hellaswag"] = items
    except Exception as e:
        print(f"  [WARN] hellaswag: {e}", flush=True)

    print("Loaded ZS tasks:", {k: len(v) for k, v in tasks.items()}, flush=True)
    return tasks


# ---------------------------------------------------------------------------
# Targets & Calibration + A-Priori Structural Regime Diagnostics
# ---------------------------------------------------------------------------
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
def calibrate_and_diagnose(model, calib_chunks, max_k=4):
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
    group_diag = {}
    agg = {
        "sv1_energy": [],
        "eff_support_v1": [],
        "top4_v1_energy": [],
        "top4_x_energy": [],
        "mean_norm_ratio": [],
        "crest_raw": [],
        "crest_ax4": [],
        "crest_hcd_u2": [],
        "crest_hcd_ue2": [],
        "mse_ratio_ax4": [],
        "mse_ratio_hcd_u2": [],
        "mse_ratio_hcd_ue2": [],
        "hcd_u2_beats_ax4_mse": 0,
        "hcd_u2_beats_ax4_crest": 0,
        "total_groups": 0,
    }

    for gk, mods in group_to_mods.items():
        X = torch.cat(acts[gk], dim=0)  # [N, D] on CPU float32
        _, S, Vt = torch.linalg.svd(X, full_matrices=False)
        V_u = Vt[:2].T.contiguous().to(DEVICE)

        E_q = X - quant_int4_absmax(X)
        _, _, Vte = torch.linalg.svd(E_q, full_matrices=False)
        V_e = Vte[:2].T.contiguous().to(DEVICE)

        v1 = V_u[:, :1]
        v2_raw = V_e[:, :1] - (V_e[:, :1].T @ v1) * v1
        if v2_raw.norm() < 1e-6:
            v2_raw = V_u[:, 1:2]
        else:
            v2_raw = F.normalize(v2_raw, dim=0)
        V_ue = torch.cat([v1, v2_raw], dim=1).contiguous()

        ch_energy = (X ** 2).mean(dim=0)
        top_axes_cpu = torch.topk(ch_energy, k=max_k).indices
        top_axes = top_axes_cpu.to(DEVICE)

        # SmoothQuant activation scale (per-channel absmax)
        x_absmax = X.abs().amax(dim=0).clamp(min=1e-5).to(DEVICE)

        # A-priori structural diagnostics on calibration slice
        s2 = S ** 2
        sv1_e = float((s2[0] / s2.sum().clamp(min=1e-12)).item())
        v1_cpu = Vt[0]
        eff_supp = float(((v1_cpu.abs().sum() / v1_cpu.norm().clamp(min=1e-12)) ** 2).item())
        top4_v1_e = float(torch.topk(v1_cpu ** 2, k=4).values.sum().item())
        top4_x_e = float((ch_energy[top_axes_cpu].sum() / ch_energy.sum().clamp(min=1e-12)).item())
        mu_norm = float(X.mean(dim=0).norm().item())
        rms_norm = float(X.pow(2).sum(dim=-1).mean().sqrt().clamp(min=1e-12).item())
        mean_ratio = mu_norm / rms_norm

        Xs = X[:512]
        mse_raw = float((Xs - quant_int4_absmax(Xs)).pow(2).mean().item())
        c_raw = crest_factor(Xs)

        Xs_ax4 = Xs.clone()
        Xs_ax4[:, top_axes_cpu] = 0.0
        mse_ax4 = float((Xs_ax4 - quant_int4_absmax(Xs_ax4)).pow(2).mean().item())
        c_ax4 = crest_factor(Xs_ax4)

        Vu_cpu = V_u.cpu()
        Xs_u2 = Xs - (Xs @ Vu_cpu) @ Vu_cpu.T
        mse_u2 = float((Xs_u2 - quant_int4_absmax(Xs_u2)).pow(2).mean().item())
        c_u2 = crest_factor(Xs_u2)

        Vue_cpu = V_ue.cpu()
        Xs_ue2 = Xs - (Xs @ Vue_cpu) @ Vue_cpu.T
        mse_ue2 = float((Xs_ue2 - quant_int4_absmax(Xs_ue2)).pow(2).mean().item())
        c_ue2 = crest_factor(Xs_ue2)

        r_ax4 = mse_ax4 / max(mse_raw, 1e-12)
        r_u2 = mse_u2 / max(mse_raw, 1e-12)
        r_ue2 = mse_ue2 / max(mse_raw, 1e-12)

        agg["sv1_energy"].append(sv1_e)
        agg["eff_support_v1"].append(eff_supp)
        agg["top4_v1_energy"].append(top4_v1_e)
        agg["top4_x_energy"].append(top4_x_e)
        agg["mean_norm_ratio"].append(mean_ratio)
        agg["crest_raw"].append(c_raw)
        agg["crest_ax4"].append(c_ax4)
        agg["crest_hcd_u2"].append(c_u2)
        agg["crest_hcd_ue2"].append(c_ue2)
        agg["mse_ratio_ax4"].append(r_ax4)
        agg["mse_ratio_hcd_u2"].append(r_u2)
        agg["mse_ratio_hcd_ue2"].append(r_ue2)
        agg["hcd_u2_beats_ax4_mse"] += int(mse_u2 < mse_ax4)
        agg["hcd_u2_beats_ax4_crest"] += int(c_u2 < c_ax4)
        agg["total_groups"] += 1

        group_diag[gk] = {
            "sv1_energy": round(sv1_e, 4),
            "eff_support_v1": round(eff_supp, 2),
            "top4_v1_energy": round(top4_v1_e, 4),
            "top4_x_energy": round(top4_x_e, 4),
            "mean_norm_ratio": round(mean_ratio, 4),
            "crest_raw": round(c_raw, 3),
            "crest_ax4": round(c_ax4, 3),
            "crest_hcd_u2": round(c_u2, 3),
            "crest_hcd_ue2": round(c_ue2, 3),
            "mse_ratio_ax4": round(r_ax4, 4),
            "mse_ratio_hcd_u2": round(r_u2, 4),
            "mse_ratio_hcd_ue2": round(r_ue2, 4),
        }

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

            # SmoothQuant scale s_j = (max|x_j|^0.5) / (max|W_{:,j}|^0.5)
            # For packed uint8 BitLinear, ternary weights have uniform absmax per active col.
            if mod.weight.dtype in (torch.float16, torch.bfloat16, torch.float32) and mod.weight.shape[-1] == V_u.shape[0]:
                w_absmax = mod.weight.detach().float().abs().amax(dim=0).clamp(min=1e-5)
            else:
                w_absmax = torch.ones_like(x_absmax)
            sq_s = (x_absmax.pow(0.5) / w_absmax.pow(0.5)).clamp(min=1e-3, max=1e3)

            mod_calib[name] = {
                "V_u": V_u, "U_u": _exact_u(V_u),
                "V_ue": V_ue, "U_ue": _exact_u(V_ue),
                "top_axes": top_axes, "U_ax": U_ax,
                "sq_s": sq_s,
            }

    summary = {}
    for k, v in agg.items():
        if isinstance(v, list):
            summary[k + "_mean"] = round(float(np.mean(v)), 4)
            summary[k + "_median"] = round(float(np.median(v)), 4)
        else:
            summary[k] = v
    summary["hcd_u2_wins_mse_frac"] = round(agg["hcd_u2_beats_ax4_mse"] / max(agg["total_groups"], 1), 3)
    summary["hcd_u2_wins_crest_frac"] = round(agg["hcd_u2_beats_ax4_crest"] / max(agg["total_groups"], 1), 3)

    return mod_calib, {"summary": summary, "per_group": group_diag}


# ---------------------------------------------------------------------------
# Hook Attachment for All Methods (Including External Baselines)
# ---------------------------------------------------------------------------
def attach_hooks(model, mod_calib, method):
    if method == "BF16":
        return [], {}, []
    resid, o_list, dp = get_targets(model)
    hooks, ctx, saved_weights = [], {}, []

    for name, mod in resid:
        if method == "int4":
            def _p(m, inp):
                x = inp[0]
                return (quant_int4_absmax(x.float()).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))

        elif method == "int4_g128":
            def _p(m, inp):
                x = inp[0]
                return (quant_int4_group(x.float(), 128).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))

        elif method == "int4_g64":
            def _p(m, inp):
                x = inp[0]
                return (quant_int4_group(x.float(), 64).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))

        elif method == "block_had_b512":
            def _p(m, inp):
                x = inp[0]
                xh = fwht_block(x.float(), 512)
                xq = fwht_block(quant_int4_absmax(xh), 512)
                return (xq.to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))

        elif method == "sq_a05_oracle":
            s = mod_calib[name]["sq_s"]
            def _mk_sq(sv):
                def _p(m, inp):
                    x = inp[0]
                    xq = quant_int4_absmax(x.float() / sv) * sv
                    return (xq.to(x.dtype),) + inp[1:]
                return _p
            hooks.append(mod.register_forward_pre_hook(_mk_sq(s)))

        elif method == "sq_a05_reternary":
            s = mod_calib[name]["sq_s"]
            # Fold s into W and re-quantize W back to 1.58-bit ternary (absmean)
            if mod.weight.dtype in (torch.float16, torch.bfloat16, torch.float32) and mod.weight.shape[-1] == s.numel():
                w_orig = mod.weight.data.clone()
                saved_weights.append((mod, w_orig))
                ws = w_orig.float() * s.unsqueeze(0)
                gamma = ws.abs().mean().clamp(min=1e-8)
                w_tern = torch.round(ws / gamma).clamp(-1.0, 1.0) * gamma
                mod.weight.data.copy_(w_tern.to(w_orig.dtype))
                def _mk_sqr(sv):
                    def _p(m, inp):
                        x = inp[0]
                        xq = quant_int4_absmax(x.float() / sv)
                        return (xq.to(x.dtype),) + inp[1:]
                    return _p
                hooks.append(mod.register_forward_pre_hook(_mk_sqr(s)))
            else:
                return None, None, None

        elif method == "ax4":
            mc = mod_calib[name]
            ax, u = mc["top_axes"][:4], mc["U_ax"][:, :4]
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

        elif method in ("hcd_u2", "hcd_ue2"):
            mc = mod_calib[name]
            key = "u" if method == "hcd_u2" else "ue"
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

    return hooks, ctx, saved_weights


def cleanup_hooks(hooks, ctx, saved_weights):
    for hk in hooks:
        hk.remove()
    ctx.clear()
    for mod, w_orig in saved_weights:
        mod.weight.data.copy_(w_orig)


# ---------------------------------------------------------------------------
# Evaluation Helpers (PPL + Fast Batched ZS + Wilson/Bootstrap CIs)
# ---------------------------------------------------------------------------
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


def wilson_ci(k, n, z=1.95996):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def paired_bootstrap_diff(a_flags, b_flags, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(a_flags, dtype=np.float32)
    b = np.asarray(b_flags, dtype=np.float32)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "a_only": int(((a == 1) & (b == 0)).sum()),
        "b_only": int(((a == 0) & (b == 1)).sum()),
    }


@torch.no_grad()
def eval_zs_batched(model, tok, tasks):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    per_task = {}
    all_flags = []
    for tname, items in tasks.items():
        flags = []
        for it in items:
            p_ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=True).input_ids[0]
            p_len = int(p_ids.numel())
            seqs = []
            c_lens = []
            for ch in it["choices"]:
                full = tok(it["prompt"] + ch, return_tensors="pt", add_special_tokens=True).input_ids[0]
                seqs.append(full)
                c_lens.append(int(full.numel()) - p_len)
            max_l = max(int(s.numel()) for s in seqs)
            B = len(seqs)
            inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=DEVICE)
            mask = torch.zeros((B, max_l), dtype=torch.long, device=DEVICE)
            for bi, s in enumerate(seqs):
                L = int(s.numel())
                inp[bi, :L] = s.to(DEVICE)
                mask[bi, :L] = 1
            logits = model(input_ids=inp, attention_mask=mask).logits.float()
            best_s, best_i = -1e18, 0
            for bi, (ch, cl) in enumerate(zip(it["choices"], c_lens)):
                if cl <= 0:
                    continue
                L = int(seqs[bi].numel())
                lg = logits[bi, p_len - 1 : L - 1, :]
                tg = inp[bi, p_len:L]
                lp = -F.cross_entropy(lg, tg, reduction="sum").item()
                sc = lp / max(len(ch), 1) if it["norm"] else lp
                if sc > best_s:
                    best_s = sc
                    best_i = bi
            flags.append(1 if best_i == it["gold"] else 0)
        k = sum(flags)
        n = len(flags)
        per_task[tname] = {
            "acc": round(k / max(n, 1), 4),
            "n": n,
            "ci95": wilson_ci(k, n),
        }
        all_flags.extend(flags)
    macro_avg = round(float(np.mean([v["acc"] for v in per_task.values()])), 4)
    micro_acc = round(sum(all_flags) / max(len(all_flags), 1), 4)
    return {
        "per_task": per_task,
        "macro_avg": macro_avg,
        "micro_acc": micro_acc,
        "micro_ci95": wilson_ci(sum(all_flags), len(all_flags)),
        "total_n": len(all_flags),
    }, all_flags


# ---------------------------------------------------------------------------
# Main Run
# ---------------------------------------------------------------------------
t0 = time.time()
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

zs_tasks = load_zs_tasks(max_n=400)

MODELS = [
    ("tiiuae/Falcon-E-3B-Instruct", "bfloat16", "hcd_ue2"),
    ("microsoft/bitnet-b1.58-2B-4T", None, "hcd_u2"),
    ("tiiuae/Falcon-E-1B-Instruct", "bfloat16", "hcd_ue2"),
]

EXT_PPL_METHODS = [
    "int4_g128",
    "int4_g64",
    "block_had_b512",
    "sq_a05_oracle",
    "sq_a05_reternary",
]

out = {"models": {}}

for model_id, rev, hcd_zs_method in MODELS:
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

    mod_calib, diag = calibrate_and_diagnose(model, calib_chunks, max_k=4)
    print(f"  [DIAG] summary: {diag['summary']}", flush=True)

    # Part B: External PTQ Baselines on WT2 + C4
    ext_wt, ext_c4 = {}, {}
    for m in EXT_PPL_METHODS:
        hooks, ctx, sw = attach_hooks(model, mod_calib, m)
        if hooks is None:
            ext_wt[m] = "packed_ternary_unsupported"
            ext_c4[m] = "packed_ternary_unsupported"
            print(f"  [EXT ] {m:18s}: packed_ternary_unsupported", flush=True)
            continue
        wp = eval_ppl(model, wt_chunks)
        cp = eval_ppl(model, c4_chunks) if c4_chunks else None
        cleanup_hooks(hooks, ctx, sw)
        ext_wt[m] = wp
        ext_c4[m] = cp
        print(f"  [EXT ] {m:18s}: WT2={wp} | C4={cp}", flush=True)

    # Part C: Large-Sample Zero-Shot (n=400/task, batched) + Paired Bootstrap
    zs_methods = ["BF16", "int4", "ax4", hcd_zs_method]
    zs_res = {}
    zs_flags = {}
    for m in zs_methods:
        hooks, ctx, sw = attach_hooks(model, mod_calib, m)
        res, flags = eval_zs_batched(model, tok, zs_tasks)
        cleanup_hooks(hooks, ctx, sw)
        zs_res[m] = res
        zs_flags[m] = flags
        print(f"  [ZS  ] {m:10s}: macro={res['macro_avg']:.4f} | micro={res['micro_acc']:.4f} {res['micro_ci95']}", flush=True)

    paired = {
        f"{hcd_zs_method}_vs_int4": paired_bootstrap_diff(zs_flags[hcd_zs_method], zs_flags["int4"]),
        f"{hcd_zs_method}_vs_ax4": paired_bootstrap_diff(zs_flags[hcd_zs_method], zs_flags["ax4"]),
        "ax4_vs_int4": paired_bootstrap_diff(zs_flags["ax4"], zs_flags["int4"]),
    }
    print(f"  [PAIR] {paired}", flush=True)

    out["models"][model_id] = {
        "diagnostic": diag,
        "external_baselines": {"wikitext2": ext_wt, "c4": ext_c4},
        "zero_shot_n400": {"methods": zs_res, "paired_bootstrap": paired, "hcd_method": hcd_zs_method},
    }
    del model, mod_calib
    gc.collect()
    torch.cuda.empty_cache()

out["elapsed_sec"] = round(time.time() - t0, 2)
with open("phase4_ccfb_results.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nDONE in {out['elapsed_sec']}s", flush=True)
