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

# ---------------------------------------------------------------------------
# Quantizers
# ---------------------------------------------------------------------------
def quant_int8_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(x / scale).clamp(-127.0, 127.0)
    return q * scale


def quant_int4_absmax(x):
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.round(x / scale).clamp(-7.0, 7.0)
    return q * scale


def quant_int4_absmean(x, alpha=2.5):
    scale = (alpha * x.abs().mean(dim=-1, keepdim=True)).clamp(min=1e-8) / 7.0
    q = torch.round(x / scale).clamp(-7.0, 7.0)
    return q * scale


def quant_int4_group(x, group_size=128):
    # x: [..., D]
    D = x.shape[-1]
    pad = (group_size - (D % group_size)) % group_size
    if pad > 0:
        xp = F.pad(x, (0, pad))
    else:
        xp = x
    xg = xp.reshape(*x.shape[:-1], -1, group_size)
    scale = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    qg = torch.round(xg / scale).clamp(-7.0, 7.0) * scale
    xr = qg.reshape(*x.shape[:-1], D + pad)
    return xr[..., :D] if pad > 0 else xr


# ---------------------------------------------------------------------------
# Data Helpers (WikiText-2 + C4 validation slice + Zero-Shot MC Tasks)
# ---------------------------------------------------------------------------
def build_chunks(tok, texts, seq_len=256, max_chunks=64):
    joined = "\n\n".join([t for t in texts if t and len(t.strip()) > 0])
    ids = tok(joined, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(max_chunks, ids.numel() // seq_len)
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n)]


def load_eval_corpora(tok, seq_len=256, n_wt_calib=24, n_wt_eval=64, n_c4_eval=40):
    print("Loading WikiText-2...", flush=True)
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    calib_chunks = build_chunks(tok, wt_train["text"][:1500], seq_len=seq_len, max_chunks=n_wt_calib)
    wt_eval_chunks = build_chunks(tok, wt_test["text"], seq_len=seq_len, max_chunks=n_wt_eval)

    c4_eval_chunks = []
    try:
        print("Loading C4 validation stream...", flush=True)
        c4_ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        c4_texts = []
        for idx, row in enumerate(c4_ds):
            c4_texts.append(row["text"])
            if idx >= 120:
                break
        c4_eval_chunks = build_chunks(tok, c4_texts, seq_len=seq_len, max_chunks=n_c4_eval)
    except Exception as e:
        print(f"  [WARN] C4 load failed: {e}", flush=True)
    return calib_chunks, wt_eval_chunks, c4_eval_chunks


def load_zs_tasks(max_n=200):
    tasks = {}
    # ARC-Easy
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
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
        tasks["arc_easy"] = items
    except Exception as e:
        print(f"  [WARN] arc_easy: {e}", flush=True)

    # ARC-Challenge
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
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
        tasks["arc_challenge"] = items
    except Exception as e:
        print(f"  [WARN] arc_challenge: {e}", flush=True)

    # OpenBookQA
    try:
        ds = load_dataset("allenai/openbookqa", "main", split="validation")
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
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

    # WinoGrande
    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        items = []
        for r in ds:
            sent = r["sentence"]
            if "_" not in sent:
                continue
            pre, post = sent.split("_", 1)
            ans = int(r["answer"]) - 1
            items.append({
                "prompt": pre.rstrip(),
                "choices": [" " + r["option1"] + post, " " + r["option2"] + post],
                "gold": ans,
                "norm": False,
            })
            if len(items) >= max_n:
                break
        tasks["winogrande"] = items
    except Exception as e:
        print(f"  [WARN] winogrande: {e}", flush=True)

    # BoolQ
    try:
        ds = load_dataset("google/boolq", split="validation")
        items = []
        for r in ds:
            p = f"{r['passage'][:400]}\nQuestion: {r['question']}?\nAnswer:"
            items.append({
                "prompt": p,
                "choices": [" no", " yes"],
                "gold": 1 if r["answer"] else 0,
                "norm": False,
            })
            if len(items) >= max_n:
                break
        tasks["boolq"] = items
    except Exception as e:
        print(f"  [WARN] boolq: {e}", flush=True)

    # HellaSwag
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
# Linear Target Collection & Calibration
# ---------------------------------------------------------------------------
NON_DP_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
DP_PROJ = ("down_proj",)


def get_targets(model):
    non_dp, dp = [], []
    for name, mod in model.named_modules():
        last = name.split(".")[-1]
        if hasattr(mod, "weight"):
            if last in NON_DP_PROJS:
                non_dp.append((name, mod))
            elif last in DP_PROJ:
                dp.append((name, mod))
    return non_dp, dp


def _group_key(name):
    parts = name.split(".")
    proj = parts[-1]
    prefix = ".".join(parts[:-1])
    if proj in ("q_proj", "k_proj", "v_proj"):
        return prefix + ".qkv_in"
    if proj in ("gate_proj", "up_proj"):
        return prefix + ".gu_in"
    return name


@torch.no_grad()
def calibrate_model(model, calib_chunks, max_rank=4, max_k=4):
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
                # Subsample to max 64 tokens per chunk for fast, low-mem calibration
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
    gated_count = 0
    for gk, chunks in acts.items():
        X = torch.cat(chunks, dim=0)
        _, S, Vt = torch.linalg.svd(X, full_matrices=False)
        V_r = Vt[:max_rank].T.contiguous()
        ch_energy = (X ** 2).mean(dim=0)
        top_axes = torch.topk(ch_energy, k=max_k).indices
        # Gate decision: does HCD_r1 cut calibration INT4_absmax MSE by >= 10%?
        X_sub = X[:256]
        mse_raw = (X_sub - quant_int4_absmax(X_sub)).pow(2).mean().item()
        c1 = X_sub @ V_r[:, :1]
        Xp1 = X_sub - c1 @ V_r[:, :1].T
        mse_hcd1 = (Xp1 - quant_int4_absmax(Xp1)).pow(2).mean().item()
        gain = 1.0 - (mse_hcd1 / max(mse_raw, 1e-12))
        use_hcd = bool(gain >= 0.10)
        if use_hcd:
            gated_count += 1
        gcalib[gk] = {
            "V_r": V_r,
            "top_axes": top_axes,
            "mse_gain_r1": round(gain, 4),
            "use_hcd": use_hcd,
        }

    mod_calib = {}
    for name, mod in non_dp:
        gk = _group_key(name)
        gc_info = gcalib[gk]
        V_r = gc_info["V_r"].to(DEVICE)
        top_axes = gc_info["top_axes"].to(DEVICE)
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

        mod_calib[name] = {
            "V_r": V_r,
            "U_r": U_r,
            "top_axes": top_axes,
            "U_ax": U_ax,
            "use_hcd": gc_info["use_hcd"],
            "mse_gain_r1": gc_info["mse_gain_r1"],
        }

    stats = {
        "total_groups": len(gcalib),
        "gated_enabled_groups": gated_count,
        "gated_frac": round(gated_count / max(len(gcalib), 1), 3),
    }
    return mod_calib, stats


# ---------------------------------------------------------------------------
# Hook Attachment Manager
# ---------------------------------------------------------------------------
def attach_quant_hooks(model, mod_calib, mode, rank=1, dp_mode="int8"):
    if mode == "bf16":
        return [], {}
    non_dp, dp = get_targets(model)
    hooks = []
    ctx = {}

    for name, mod in non_dp:
        if mode == "int4_absmax":
            def _p(m, inp):
                x = inp[0]
                return (quant_int4_absmax(x.float()).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))

        elif mode == "int4_absmean":
            def _p(m, inp):
                x = inp[0]
                return (quant_int4_absmean(x.float(), 2.5).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_p))

        elif mode == "axis_split":
            mc = mod_calib[name]
            axes = mc["top_axes"][:rank]
            U_ax = mc["U_ax"][:, :rank]

            def _make_ax(nm, ax_idx, u_mat):
                def _pre(m, inp):
                    x = inp[0]
                    xf = x.float().clone()
                    ctx[nm] = xf[..., ax_idx]
                    xf[..., ax_idx] = 0.0
                    return (quant_int4_absmax(xf).to(x.dtype),) + inp[1:]

                def _post(m, inp, out):
                    c = ctx.pop(nm)
                    return out + (c @ u_mat.T).to(out.dtype)
                return _pre, _post

            p, q = _make_ax(name, axes, U_ax)
            hooks.append(mod.register_forward_pre_hook(p))
            hooks.append(mod.register_forward_hook(q))

        elif mode in ("hcd", "gated_hcd"):
            mc = mod_calib[name]
            if mode == "gated_hcd" and not mc["use_hcd"]:
                def _p(m, inp):
                    x = inp[0]
                    return (quant_int4_absmax(x.float()).to(x.dtype),) + inp[1:]
                hooks.append(mod.register_forward_pre_hook(_p))
            else:
                V = mc["V_r"][:, :rank]
                U = mc["U_r"][:, :rank]

                def _make_hcd(nm, v_mat, u_mat):
                    def _pre(m, inp):
                        x = inp[0]
                        xf = x.float()
                        c = xf @ v_mat
                        ctx[nm] = c
                        x_perp = xf - c @ v_mat.T
                        return (quant_int4_absmax(x_perp).to(x.dtype),) + inp[1:]

                    def _post(m, inp, out):
                        c = ctx.pop(nm)
                        return out + (c @ u_mat.T).to(out.dtype)
                    return _pre, _post

                p, q = _make_hcd(name, V, U)
                hooks.append(mod.register_forward_pre_hook(p))
                hooks.append(mod.register_forward_hook(q))

    # down_proj handling
    for _, mod in dp:
        if dp_mode == "int8":
            def _dp(m, inp):
                x = inp[0]
                return (quant_int8_absmax(x.float()).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_dp))
        elif dp_mode == "int4_g128":
            def _dp(m, inp):
                x = inp[0]
                return (quant_int4_group(x.float(), 128).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_dp))
        elif dp_mode == "int4_g64":
            def _dp(m, inp):
                x = inp[0]
                return (quant_int4_group(x.float(), 64).to(x.dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_dp))

    return hooks, ctx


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
def eval_zs_tasks(model, tok, tasks):
    scores = {}
    for tname, items in tasks.items():
        correct = 0
        for it in items:
            p_ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=True).input_ids
            p_len = p_ids.shape[1]
            best_s = -1e18
            best_i = 0
            for ci, ch in enumerate(it["choices"]):
                full_ids = tok(it["prompt"] + ch, return_tensors="pt", add_special_tokens=True).input_ids.to(DEVICE)
                c_len = full_ids.shape[1] - p_len
                if c_len <= 0:
                    continue
                logits = model(input_ids=full_ids).logits[0, p_len - 1 : -1, :].float()
                targets = full_ids[0, p_len:]
                lp = -F.cross_entropy(logits, targets, reduction="sum").item()
                s = lp / max(len(ch), 1) if it["norm"] else lp
                if s > best_s:
                    best_s = s
                    best_i = ci
            if best_i == it["gold"]:
                correct += 1
        scores[tname] = round(correct / max(len(items), 1), 4)
    if scores:
        scores["avg"] = round(float(np.mean(list(scores.values()))), 4)
    return scores


# ---------------------------------------------------------------------------
# Main Run
# ---------------------------------------------------------------------------
MODELS = [
    ("microsoft/bitnet-b1.58-2B-4T", None),
    ("tiiuae/Falcon-E-1B-Instruct", "bfloat16"),
    ("tiiuae/Falcon-E-3B-Instruct", "bfloat16"),
]

PPL_CONFIGS = [
    ("BF16_baseline", "bf16", 0, "none"),
    # W1.58A4.8 (resid + o_proj INT4, down_proj INT8)
    ("A48_INT4_absmax", "int4_absmax", 0, "int8"),
    ("A48_INT4_absmean", "int4_absmean", 0, "int8"),
    ("A48_AxisSplit_k1", "axis_split", 1, "int8"),
    ("A48_AxisSplit_k4", "axis_split", 4, "int8"),
    ("A48_HCD_r1", "hcd", 1, "int8"),
    ("A48_HCD_r2", "hcd", 2, "int8"),
    ("A48_HCD_r4", "hcd", 4, "int8"),
    ("A48_GatedHCD_r1", "gated_hcd", 1, "int8"),
    ("A48_GatedHCD_r2", "gated_hcd", 2, "int8"),
    # Full W1.58A4 (down_proj per-group INT4)
    ("A4_INT4_absmax_g128", "int4_absmax", 0, "int4_g128"),
    ("A4_GatedHCD_r1_g128", "gated_hcd", 1, "int4_g128"),
    ("A4_GatedHCD_r2_g128", "gated_hcd", 2, "int4_g128"),
    ("A4_GatedHCD_r2_g64", "gated_hcd", 2, "int4_g64"),
]

ZS_CONFIGS = [
    ("BF16_baseline", "bf16", 0, "none"),
    ("A48_INT4_absmax", "int4_absmax", 0, "int8"),
    ("A48_AxisSplit_k4", "axis_split", 4, "int8"),
    ("A48_GatedHCD_r1", "gated_hcd", 1, "int8"),
    ("A48_GatedHCD_r2", "gated_hcd", 2, "int8"),
]

zs_tasks = load_zs_tasks(max_n=160)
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

    calib_chunks, wt_chunks, c4_chunks = load_eval_corpora(tok, seq_len=256, n_wt_calib=24, n_wt_eval=64, n_c4_eval=40)
    mod_calib, cal_stats = calibrate_model(model, calib_chunks, max_rank=4, max_k=4)
    print(f"  Calib gating: {cal_stats}", flush=True)

    ppl_res = {"wikitext2": {}, "c4": {}}
    for cname, mode, rk, dp_m in PPL_CONFIGS:
        hooks, ctx = attach_quant_hooks(model, mod_calib, mode, rank=rk, dp_mode=dp_m)
        wt_p = eval_ppl(model, wt_chunks)
        c4_p = eval_ppl(model, c4_chunks)
        for hk in hooks:
            hk.remove()
        ctx.clear()
        ppl_res["wikitext2"][cname] = wt_p
        ppl_res["c4"][cname] = c4_p
        print(f"  [PPL] {cname:22s}: WT2={wt_p} | C4={c4_p}", flush=True)

    zs_res = {}
    for cname, mode, rk, dp_m in ZS_CONFIGS:
        hooks, ctx = attach_quant_hooks(model, mod_calib, mode, rank=rk, dp_mode=dp_m)
        sc = eval_zs_tasks(model, tok, zs_tasks)
        for hk in hooks:
            hk.remove()
        ctx.clear()
        zs_res[cname] = sc
        print(f"  [ZS ] {cname:22s}: {sc}", flush=True)

    out["models"][model_id] = {
        "calib_stats": cal_stats,
        "ppl": ppl_res,
        "zero_shot": zs_res,
    }
    del model, mod_calib
    gc.collect()
    torch.cuda.empty_cache()

out["elapsed_sec"] = round(time.time() - t0, 2)
with open("phase1a_ternary_hcd_results.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nDONE in {out['elapsed_sec']}s", flush=True)
