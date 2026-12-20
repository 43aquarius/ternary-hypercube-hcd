import gc
import json
import math
import os
import subprocess
import sys
import time

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers", "accelerate"]
)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda:0")
print(f"Device: {DEVICE}, GPU: {torch.cuda.get_device_name(0)}, Torch: {torch.__version__}")

# ---------------------------------------------------------------------------
# Disjoint Calibration (16) and Held-Out Evaluation (24) Passages (~100-140 tok)
# ---------------------------------------------------------------------------
CALIB_PROSE = [
    "In classical mechanics, the principle of least action states that the path taken by a physical system between two states minimizes the action functional. This variational formulation unifies Newtonian dynamics with Lagrangian and Hamiltonian equations of motion across generalized coordinates.",
    "The Mediterranean Sea is connected to the Atlantic Ocean through the Strait of Gibraltar, a narrow waterway that regulates water exchange and salinity gradients. Deep dense water flows westward along the sill while warmer surface currents enter from the Atlantic.",
    "Modern relational databases rely on write-ahead logging to guarantee atomicity and durability after unexpected crashes. Every modification to a data page is first recorded sequentially in an append-only log file before dirty pages are flushed to disk storage.",
    "Photosynthesis in vascular plants converts solar radiation into chemical energy stored within carbohydrate bonds. Light-dependent reactions inside the thylakoid membrane generate ATP and NADPH, which subsequently drive carbon fixation throughout the Calvin cycle in the stroma.",
    "During the nineteenth century, railway expansion transformed regional trade networks by lowering overland freight costs and synchronizing municipal timekeeping. Standard gauge tracks eventually allowed rolling stock to cross provincial borders without transferring cargo between wagons.",
    "Statistical inference distinguishes between point estimation and interval estimation when characterizing unknown population parameters from finite samples. Maximum likelihood estimators enjoy asymptotic efficiency under mild regularity conditions on the underlying probability density.",
    "Architectural acoustics studies how sound waves reflect, diffract, and decay inside enclosed performance halls. Designers balance early lateral reflections for spatial warmth against excessive reverberation times that blur rapid speech articulation and orchestral transients.",
    "Plate tectonics explains continental drift, mountain building, and oceanic trench formation through the slow convection of the Earth's mantle. Subduction zones recycle dense basaltic lithosphere back into the interior while triggering volcanic arcs along continental margins.",
    "Compiler optimization passes transform intermediate representations into faster machine code while preserving observable program semantics. Common subexpression elimination, loop-invariant code motion, and register allocation work together to reduce memory traffic on modern pipelines.",
    "In organic chemistry, stereoisomers share identical molecular formulas and bond connectivity yet differ in the three-dimensional spatial arrangement of their atoms. Enantiomers exhibit opposite optical rotation and often display distinct biological activity when binding to chiral enzymes.",
    "Urban transit planning evaluates trade-offs between bus rapid transit corridors, light rail lines, and grade-separated heavy metros. Peak-hour passenger capacity, right-of-way acquisition costs, and feeder network integration determine long-term ridership and operating subsidies.",
    "Signal processing engineers apply the discrete Fourier transform to analyze frequency components embedded in sampled time-series measurements. Windowing functions suppress spectral leakage when finite observation intervals do not contain an exact integer number of signal periods.",
    "Medieval manuscript illumination combined mineral pigments such as ultramarine and vermilion with burnished gold leaf on prepared calfskin parchment. Monastic scriptoria divided labor among scribes, rubricators, and illustrators working under strict workshop guidelines.",
    "Thermodynamic heat engines convert thermal energy from a high-temperature reservoir into mechanical work while rejecting waste heat to a colder sink. Carnot's theorem establishes an upper bound on thermal efficiency determined solely by the ratio of absolute temperatures.",
    "Public health epidemiology tracks disease incidence, prevalence, and transmission dynamics across demographic strata using cohort and case-control studies. Confounding variables must be carefully adjusted through stratification or multivariable regression before inferring causal risk factors.",
    "Numerical linear algebra solves large sparse systems of equations arising from finite-element discretizations of partial differential equations. Preconditioned conjugate gradient methods accelerate convergence by clustering the eigenvalues of symmetric positive-definite matrices.",
]

CALIB_CODE = [
    "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    res, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            res.append(left[i]); i += 1\n        else:\n            res.append(right[j]); j += 1\n    return res + left[i:] + right[j:]\n",
    "import heapq\ndef dijkstra(graph, start):\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
    "class RingBuffer:\n    def __init__(self, cap):\n        self.buf = [None] * cap\n        self.cap = cap\n        self.head = 0\n        self.size = 0\n    def push(self, x):\n        idx = (self.head + self.size) % self.cap\n        self.buf[idx] = x\n        if self.size < self.cap:\n            self.size += 1\n        else:\n            self.head = (self.head + 1) % self.cap\n",
    "def lru_cache_sim(keys, capacity):\n    order = []\n    hits = 0\n    for k in keys:\n        if k in order:\n            hits += 1\n            order.remove(k)\n        elif len(order) >= capacity:\n            order.pop(0)\n        order.append(k)\n    return hits, order\n",
]

EVAL_PASSAGES = [
    "The construction of the Panama Canal required overcoming severe tropical diseases, unstable geological formations in the Culebra Cut, and complex lock engineering. By creating Gatun Lake through an earthen dam across the Chagres River, engineers lifted ships twenty-six meters above sea level before lowering them to the opposite ocean.",
    "Quantum electrodynamics describes the interaction between electrically charged particles and the electromagnetic field through the exchange of virtual photons. Perturbative calculations represented by Feynman diagrams predict the anomalous magnetic moment of the electron to more than ten significant decimal digits.",
    "In forestry management, controlled prescribed burns reduce accumulated understory fuel loads and prevent catastrophic crown fires during dry summer seasons. Many coniferous ecosystems actually depend on periodic low-intensity fires to open serotinous cones and recycle mineral nutrients into the topsoil.",
    "Asynchronous network servers use non-blocking sockets multiplexed through kernel event queues such as epoll or kqueue to handle tens of thousands of concurrent client connections. By avoiding one operating-system thread per connection, event-driven architectures minimize context-switching overhead and stack memory consumption.",
    "The Venetian Republic maintained maritime dominance across the eastern Mediterranean for centuries through state-owned shipyards known as the Arsenal. Standardized timber components and assembly-line outfitting enabled shipwrights to equip merchant galleys and warships at unprecedented speed during wartime.",
    "Neuroplasticity refers to the capacity of synaptic connections and cortical maps to reorganize in response to sensory experience, motor training, or focal injury. Long-term potentiation strengthens co-active pathways by increasing postsynaptic receptor density and remodeling dendritic spine morphology.",
    "In macroeconomics, central banks adjust short-term policy interest rates and open-market asset purchases to stabilize inflation expectations around a target band. Transmission lags between monetary policy decisions and real output growth complicate efforts to lean against cyclical recessions without overheating labor markets.",
    "Metallurgical heat treatment alters the crystalline microstructure of carbon steel through controlled austenitizing, rapid quenching, and subsequent tempering. Martensitic steel formed by rapid cooling achieves extreme hardness and wear resistance, while tempering restores sufficient ductility to prevent brittle fracture.",
    "Deep-sea hydrothermal vents along mid-ocean ridges support chemosynthetic ecosystems completely independent of sunlight. Specialized bacteria oxidize hydrogen sulfide emerging from superheated mineral plumes, forming the primary trophic base for giant tube worms, blind shrimp, and vent crabs.",
    "Cryptographic hash functions map arbitrary-length byte strings to fixed-size digests while satisfying preimage resistance, second-preimage resistance, and collision resistance. Merkle trees organize block hashes hierarchically so lightweight clients can verify membership proofs in logarithmic time.",
    "Glaciologists reconstruct past atmospheric composition by analyzing microscopic air bubbles trapped inside Antarctic and Greenland ice cores. Oxygen and deuterium isotope ratios in the surrounding frozen water provide independent proxies for regional temperatures spanning hundreds of thousands of years.",
    "Modern suspension bridges carry roadway loads through vertical suspender cables anchored to parabolic main cables draped over tall towers. Aerodynamic deck cross-sections and tuned mass dampers are engineered to suppress wind-induced flutter oscillations observed in earlier slender spans.",
    "In evolutionary biology, adaptive radiation occurs when a single ancestral lineage diversifies rapidly into multiple ecological niches following geographic isolation or mass extinction. Morphological divergence in beak geometry among island finches illustrates how foraging specialization drives speciation.",
    "Distributed consensus protocols such as Raft and Paxos allow replicated state machines to agree on an ordered sequence of log entries despite asynchronous network delays and crash failures. Leader election and quorum intersection ensure safety so committed entries are never lost across term transitions.",
    "Astronomical interferometry combines electromagnetic signals collected by widely separated telescopes to synthesize an angular resolution equivalent to a single aperture spanning their baseline distance. Precise atomic clocks and phase calibration are essential to correlate radio fringes across continental arrays.",
    "Ceramic glaze chemistry balances silica glass formers, alumina stabilizers, and alkaline fluxes to control melting temperature, thermal expansion, and surface sheen inside a kiln. Trace transition-metal oxides such as cobalt, copper, and iron produce distinct colors depending on whether the firing atmosphere is oxidizing or reducing.",
    "In contract law, the doctrine of consideration requires that each party to an enforceable agreement exchange something of legal value rather than a purely gratuitous promise. Remedies for material breach typically aim to place the injured party in the financial position expected had full performance occurred.",
    "Atmospheric rivers are narrow, concentrated corridors of water vapor transported from tropical latitudes toward mid-latitude coastlines. When these moisture plumes encounter coastal mountain ranges, orographic uplift triggers intense precipitation that replenishes reservoirs but also elevates flood risks.",
    "Garnet and silicon carbide abrasives are graded by grit size and crystal friability to match the hardness of the workpiece during precision grinding. Coolants flush away microscopic swarf and dissipate frictional heat that would otherwise warp dimensional tolerances or induce surface burn.",
    "In linguistics, tonal languages use pitch contour variations on individual syllables to distinguish lexical meaning or grammatical tense. Acoustic phonetics measures fundamental frequency trajectories over vowel nuclei to document tone sandhi rules across regional dialects.",
    "Battery management systems monitor individual cell voltages, temperatures, and charge-discharge currents across lithium-ion packs to prevent overcharging and thermal runaway. Active or passive cell balancing equalizes state-of-charge disparities that otherwise limit usable pack capacity over hundreds of cycles.",
    "Coral reefs construct massive calcium carbonate frameworks through symbiotic partnerships between scleractinian polyps and photosynthetic dinoflagellates. Elevated sea-surface temperatures disrupt this symbiosis, causing coral bleaching and reducing structural habitat complexity for reef fish.",
    "In control theory, proportional-integral-derivative controllers compute corrective actuator commands from present tracking error, accumulated past error, and predicted rate of change. Careful gain tuning balances fast rise time against overshoot and high-frequency sensor noise amplification.",
    "The Silk Road was not a single paved highway but an interlocking web of oasis caravan tracks and maritime spice routes linking East Asia, Central Asia, Persia, and the Mediterranean. Beyond silk and porcelain, merchants carried papermaking techniques, astronomical treatises, and domesticated crops across Eurasia.",
]


# ---------------------------------------------------------------------------
# Fast Block Walsh-Hadamard Transform (exact orthogonal H^T = H)
# ---------------------------------------------------------------------------
def _largest_pow2_divisor(n, cap=512):
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def fwht_block(x, block_size):
    # x: [..., D], D divisible by block_size (power of 2)
    orig_shape = x.shape
    h = x.reshape(-1, orig_shape[-1] // block_size, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2)
        step *= 2
    h = h.reshape(orig_shape) / math.sqrt(block_size)
    return h


# ---------------------------------------------------------------------------
# INT4 Quantizers (Per-token symmetric [-7, 7])
# ---------------------------------------------------------------------------
def quant_int4_absmax(x):
    # x: float32 [..., D]
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.round(x / scale).clamp(-7.0, 7.0)
    return q * scale


def quant_int4_absmean(x, alpha=2.5):
    # BitNet v2 / clipping-aware per-token absmean INT4
    scale = (alpha * x.abs().mean(dim=-1, keepdim=True)).clamp(min=1e-8) / 7.0
    q = torch.round(x / scale).clamp(-7.0, 7.0)
    return q * scale


# ---------------------------------------------------------------------------
# Helper: Collect Layer Modules & Evaluate PPL
# ---------------------------------------------------------------------------
RESID_PROJS = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
INNER_PROJS = ("o_proj", "down_proj")
ALL_PROJS = RESID_PROJS + INNER_PROJS


def get_target_linears(model, scope="all"):
    allowed = ALL_PROJS if scope == "all" else RESID_PROJS
    targets = []
    for name, mod in model.named_modules():
        parts = name.split(".")
        if parts[-1] in allowed and hasattr(mod, "weight"):
            targets.append((name, mod))
    return targets


@torch.no_grad()
def eval_ppl(model, enc_list):
    total_nll = 0.0
    total_tok = 0
    for ids in enc_list:
        ids = ids.to(DEVICE)
        out = model(input_ids=ids)
        logits = out.logits[:, :-1, :].float()
        labels = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_tok += labels.numel()
    return math.exp(total_nll / max(total_tok, 1))


# ---------------------------------------------------------------------------
# Mechanism Check: 2D Principal Angles, Sink Tokens, Weight Alignment
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mechanism_checks(model, tok, target_layers):
    nL = len(model.model.layers)
    mech = {}

    def collect_layer_h(texts, layers_idx):
        store = {l: [] for l in layers_idx}
        tok_lists = {l: [] for l in layers_idx}
        hooks = []
        for l in layers_idx:
            def _make(li):
                def _hk(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    store[li].append(h[0].detach().float().cpu())
                return _hk
            hooks.append(model.model.layers[l].register_forward_hook(_make(l)))
        for t in texts:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=160).input_ids.to(DEVICE)
            toks = [tok.decode([i]) for i in ids[0].tolist()]
            model(input_ids=ids)
            for l in layers_idx:
                tok_lists[l].extend(toks)
        for hk in hooks:
            hk.remove()
        return {l: torch.cat(store[l], dim=0) for l in layers_idx}, tok_lists

    prose_h, prose_toks = collect_layer_h(CALIB_PROSE[:8], target_layers)
    code_h, code_toks = collect_layer_h(CALIB_CODE, target_layers)

    for l in target_layers:
        Hp = prose_h[l]
        Hc = code_h[l]
        _, Sp, Vtp = torch.linalg.svd(Hp - Hp.mean(0, keepdim=True), full_matrices=False)
        _, Sc, Vtc = torch.linalg.svd(Hc - Hc.mean(0, keepdim=True), full_matrices=False)
        # 2D principal angles between span(v1,v2)_prose and span(v1,v2)_code
        M2 = Vtp[:2] @ Vtc[:2].T
        sv_ang2 = torch.linalg.svdvals(M2).clamp(0, 1).tolist()
        M4 = Vtp[:4] @ Vtc[:4].T
        sv_ang4 = torch.linalg.svdvals(M4).clamp(0, 1).tolist()
        cos1 = abs((Vtp[0] @ Vtc[0]).item())

        v1 = Vtp[0]
        # Top-5 sink tokens in prose and code along prose v1
        proj_p = (Hp @ v1).abs()
        top_idx_p = torch.topk(proj_p, k=min(8, proj_p.numel())).indices.tolist()
        top_toks_p = [(prose_toks[l][i], round(proj_p[i].item(), 1)) for i in top_idx_p]

        proj_c = (Hc @ Vtc[0]).abs()
        top_idx_c = torch.topk(proj_c, k=min(8, proj_c.numel())).indices.tolist()
        top_toks_c = [(code_toks[l][i], round(proj_c[i].item(), 1)) for i in top_idx_c]

        # Weight alignment check on down_proj of layer l (if dense or unpackable)
        w_info = {}
        try:
            dp = model.model.layers[l].mlp.down_proj
            W = dp.weight.detach().float()
            # Only inspect if W shape matches hidden_size x intermediate (unpacked BF16 like Falcon-E)
            if W.ndim == 2 and W.shape[0] == v1.numel():
                top16_dims = torch.topk(v1.abs(), k=16).indices.to(W.device)
                rand_dims = torch.randperm(W.shape[0], device=W.device)[:16]
                W_top = W[top16_dims]
                W_rnd = W[rand_dims]
                top_nz = (W_top.abs() > 1e-6).float().mean().item()
                rnd_nz = (W_rnd.abs() > 1e-6).float().mean().item()
                # Pairwise cosine similarity among top16 rows (aligned by sign of v1)
                sgn = torch.sign(v1[top16_dims.cpu()]).to(W.device).unsqueeze(1)
                W_top_al = F.normalize(W_top * sgn, dim=-1)
                cos_mat = W_top_al @ W_top_al.T
                off_diag_top = (cos_mat.sum() - 16.0) / (16.0 * 15.0)
                W_rnd_n = F.normalize(W_rnd, dim=-1)
                cos_rnd = W_rnd_n @ W_rnd_n.T
                off_diag_rnd = (cos_rnd.abs().sum() - 16.0) / (16.0 * 15.0)
                w_info = {
                    "down_proj_top16_nonzero_frac": round(top_nz, 4),
                    "down_proj_rand16_nonzero_frac": round(rnd_nz, 4),
                    "down_proj_top16_signed_row_cos": round(off_diag_top.item(), 4),
                    "down_proj_rand16_abs_row_cos": round(off_diag_rnd.item(), 4),
                    "down_proj_top16_row_l2": round(W_top.norm(dim=-1).mean().item(), 4),
                    "down_proj_rand16_row_l2": round(W_rnd.norm(dim=-1).mean().item(), 4),
                }
        except Exception as e:
            w_info = {"weight_check_note": str(e)[:120]}

        mech[f"L{l}"] = {
            "cos_v1_prose_code": round(cos1, 4),
            "principal_cos_2d": [round(x, 4) for x in sv_ang2],
            "principal_cos_4d": [round(x, 4) for x in sv_ang4],
            "top_sink_tokens_prose": top_toks_p[:6],
            "top_sink_tokens_code": top_toks_c[:6],
            "weight_alignment": w_info,
        }
    return mech


# ---------------------------------------------------------------------------
# Offline Calibration of Linear Input Subspaces (V_r and Top-k Axes)
# ---------------------------------------------------------------------------
@torch.no_grad()
def calibrate_linear_inputs(model, calib_encs, max_rank=4, max_k=4):
    # Collect input activations (subsampled to keep memory low) for EVERY linear projection
    targets = get_target_linears(model, scope="all")
    # Group by (layer_idx, input_group) to avoid redundant SVDs:
    # q/k/v share identical input; gate/up share identical input; o_proj and down_proj are distinct.
    acts = {}
    hooks = []

    def _group_key(name):
        parts = name.split(".")
        proj = parts[-1]
        prefix = ".".join(parts[:-1])
        if proj in ("q_proj", "k_proj", "v_proj"):
            return prefix + ".qkv_in"
        if proj in ("gate_proj", "up_proj"):
            return prefix + ".gu_in"
        return name

    # Register ONE hook per unique input group
    registered_groups = set()
    for name, mod in targets:
        gk = _group_key(name)
        if gk in registered_groups:
            continue
        registered_groups.add(gk)
        acts[gk] = []

        def _make_hk(key):
            def _pre(m, inp):
                x = inp[0][0].detach().float().cpu()  # [T, D]
                acts[key].append(x)
            return _pre

        hooks.append(mod.register_forward_pre_hook(_make_hk(gk)))

    for ids in calib_encs:
        model(input_ids=ids.to(DEVICE))

    for hk in hooks:
        hk.remove()

    # Compute V_r (top max_rank right singular vectors) & top-k axes per group
    group_calib = {}
    group_stats = {}
    for gk, chunks in acts.items():
        X = torch.cat(chunks, dim=0)  # [N, D], uncentered SVD captures exact sink direction!
        # Use float32 randomized/full SVD via X^T X or direct SVD (N ~ 900, D ~ 2048-8192 -> direct SVD on N x D is fast!)
        _, S, Vt = torch.linalg.svd(X, full_matrices=False)
        V_r = Vt[:max_rank].T.contiguous()  # [D, max_rank]
        # Top-k coordinate axes by mean squared magnitude (energy)
        ch_energy = (X ** 2).mean(dim=0)
        top_axes = torch.topk(ch_energy, k=max_k).indices
        # Diagnostics: crest factor & MSE reduction of INT4_absmax before/after HCD-r1 vs Axis-k4 vs Hadamard
        s2 = S ** 2
        sv1_frac = (s2[0] / s2.sum().clamp(min=1e-12)).item()
        p = s2 / s2.sum().clamp(min=1e-12)
        erank = math.exp(-(p * p.clamp(min=1e-12).log()).sum().item())
        eff_sup = (1.0 / (V_r[:, 0] ** 4).sum().clamp(min=1e-12)).item()
        crest_raw = (X.abs().amax(dim=-1) / X.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)).mean().item()

        # Quick MSE comparison on calibration X
        X_sub = X[:256]
        mse_raw = (X_sub - quant_int4_absmax(X_sub)).pow(2).mean().item()
        c1 = X_sub @ V_r[:, :1]
        Xp1 = X_sub - c1 @ V_r[:, :1].T
        mse_hcd1 = (Xp1 - quant_int4_absmax(Xp1)).pow(2).mean().item()
        c4 = X_sub @ V_r[:, :max_rank]
        Xp4 = X_sub - c4 @ V_r[:, :max_rank].T
        mse_hcd4 = (Xp4 - quant_int4_absmax(Xp4)).pow(2).mean().item()
        X_ax4 = X_sub.clone()
        X_ax4[:, top_axes] = 0.0
        mse_ax4 = (X_ax4 - quant_int4_absmax(X_ax4)).pow(2).mean().item()
        bs = _largest_pow2_divisor(X_sub.shape[-1], cap=512)
        Xh = fwht_block(X_sub, bs)
        mse_had = (Xh - quant_int4_absmax(Xh)).pow(2).mean().item()

        group_calib[gk] = {"V_r": V_r, "top_axes": top_axes}
        group_stats[gk] = {
            "erank": round(erank, 2),
            "sv1": round(sv1_frac, 3),
            "eff_sup": round(eff_sup, 2),
            "crest": round(crest_raw, 2),
            "mse_raw": mse_raw,
            "mse_hcd1": mse_hcd1,
            "mse_hcd4": mse_hcd4,
            "mse_ax4": mse_ax4,
            "mse_had": mse_had,
        }

    # Precompute exact U_r = W V_r and U_ax = W E_k for EVERY linear module via a single forward pass!
    mod_calib = {}
    for name, mod in targets:
        gk = _group_key(name)
        V_r = group_calib[gk]["V_r"].to(DEVICE)          # [D, max_rank]
        top_axes = group_calib[gk]["top_axes"].to(DEVICE)  # [max_k]
        # Exact forward through module (handles both AutoBitLinear & nn.Linear!)
        bias = getattr(mod, "bias", None)
        # Note: pass V_r.T [max_rank, D] -> [max_rank, M] -> transpose to [M, max_rank]
        out_v = mod(V_r.T.to(torch.bfloat16)).float()
        if bias is not None:
            out_v = out_v - bias.float().unsqueeze(0)
        U_r = out_v.T.contiguous()  # [M, max_rank]

        # Basis matrix for top_axes
        E_k = torch.zeros((max_k, V_r.shape[0]), device=DEVICE, dtype=torch.bfloat16)
        E_k[torch.arange(max_k, device=DEVICE), top_axes] = 1.0
        out_e = mod(E_k).float()
        if bias is not None:
            out_e = out_e - bias.float().unsqueeze(0)
        U_ax = out_e.T.contiguous()  # [M, max_k]

        mod_calib[name] = {
            "V_r": V_r,
            "U_r": U_r,
            "top_axes": top_axes,
            "U_ax": U_ax,
        }

    # Summarize MSE ratios by projection family
    proj_summary = {}
    for fam in ("qkv_in", "gu_in", "o_proj", "down_proj"):
        keys = [k for k in group_stats if k.endswith(fam)]
        if not keys:
            continue
        proj_summary[fam] = {
            "count": len(keys),
            "mean_erank": round(float(np.mean([group_stats[k]["erank"] for k in keys])), 2),
            "mean_sv1": round(float(np.mean([group_stats[k]["sv1"] for k in keys])), 3),
            "mean_eff_sup": round(float(np.mean([group_stats[k]["eff_sup"] for k in keys])), 2),
            "mean_crest": round(float(np.mean([group_stats[k]["crest"] for k in keys])), 2),
            "hcd1_over_raw_mse": round(float(np.mean([group_stats[k]["mse_hcd1"] / max(group_stats[k]["mse_raw"], 1e-12) for k in keys])), 4),
            "hcd4_over_raw_mse": round(float(np.mean([group_stats[k]["mse_hcd4"] / max(group_stats[k]["mse_raw"], 1e-12) for k in keys])), 4),
            "ax4_over_raw_mse": round(float(np.mean([group_stats[k]["mse_ax4"] / max(group_stats[k]["mse_raw"], 1e-12) for k in keys])), 4),
            "had_over_raw_mse": round(float(np.mean([group_stats[k]["mse_had"] / max(group_stats[k]["mse_raw"], 1e-12) for k in keys])), 4),
        }
    return mod_calib, proj_summary


# ---------------------------------------------------------------------------
# Run End-to-End W1.58A4 Evaluation Under a Given Quantization Regime
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_quant_regime(model, eval_encs, mod_calib, mode, scope="all", rank=1):
    targets = get_target_linears(model, scope=scope)
    hooks = []
    ctx = {}

    for name, mod in targets:
        if mode == "int4_absmax":
            def _pre_absmax(m, inp):
                x = inp[0]
                xq = quant_int4_absmax(x.float()).to(x.dtype)
                return (xq,) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_pre_absmax))

        elif mode == "int4_absmean":
            def _pre_absmean(m, inp):
                x = inp[0]
                xq = quant_int4_absmean(x.float(), alpha=2.5).to(x.dtype)
                return (xq,) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_pre_absmean))

        elif mode == "int4_hadamard":
            def _make_had():
                def _pre_had(m, inp):
                    x = inp[0]
                    xf = x.float()
                    bs = _largest_pow2_divisor(xf.shape[-1], cap=512)
                    xh = fwht_block(xf, bs)
                    xhq = quant_int4_absmax(xh)
                    xrec = fwht_block(xhq, bs).to(x.dtype)
                    return (xrec,) + inp[1:]
                return _pre_had
            hooks.append(mod.register_forward_pre_hook(_make_had()))

        elif mode == "axis_split":
            mc = mod_calib[name]
            axes = mc["top_axes"][:rank]
            U_ax = mc["U_ax"][:, :rank]

            def _make_ax(nm, ax_idx, u_mat):
                def _pre(m, inp):
                    x = inp[0]
                    xf = x.float().clone()
                    c = xf[..., ax_idx]  # [B, T, k]
                    ctx[nm] = c
                    xf[..., ax_idx] = 0.0
                    xq = quant_int4_absmax(xf).to(x.dtype)
                    return (xq,) + inp[1:]

                def _post(m, inp, out):
                    c = ctx.pop(nm)
                    return out + (c @ u_mat.T).to(out.dtype)

                return _pre, _post

            p_hk, q_hk = _make_ax(name, axes, U_ax)
            hooks.append(mod.register_forward_pre_hook(p_hk))
            hooks.append(mod.register_forward_hook(q_hk))

        elif mode == "hcd":
            mc = mod_calib[name]
            V = mc["V_r"][:, :rank]
            U = mc["U_r"][:, :rank]

            def _make_hcd(nm, v_mat, u_mat):
                def _pre(m, inp):
                    x = inp[0]
                    xf = x.float()
                    c = xf @ v_mat  # [B, T, r]
                    ctx[nm] = c
                    x_perp = xf - c @ v_mat.T
                    xq = quant_int4_absmax(x_perp).to(x.dtype)
                    return (xq,) + inp[1:]

                def _post(m, inp, out):
                    c = ctx.pop(nm)
                    return out + (c @ u_mat.T).to(out.dtype)

                return _pre, _post

            p_hk, q_hk = _make_hcd(name, V, U)
            hooks.append(mod.register_forward_pre_hook(p_hk))
            hooks.append(mod.register_forward_hook(q_hk))

    ppl = eval_ppl(model, eval_encs)
    for hk in hooks:
        hk.remove()
    ctx.clear()
    return round(ppl, 4)


# ---------------------------------------------------------------------------
# Main Loop Across All 3 Native 1.58-bit Ternary Models
# ---------------------------------------------------------------------------
MODELS = [
    ("microsoft/bitnet-b1.58-2B-4T", None, [7, 24]),
    ("tiiuae/Falcon-E-1B-Instruct", "bfloat16", [2, 12]),
    ("tiiuae/Falcon-E-3B-Instruct", "bfloat16", [3, 16]),
]

t0 = time.time()
results = {"models": {}}

for model_id, rev, mech_layers in MODELS:
    print(f"\n==================== {model_id} (rev={rev}) ====================", flush=True)
    kw = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}, "trust_remote_code": False}
    if rev is not None:
        kw["revision"] = rev
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()

    calib_encs = [tok(t, return_tensors="pt", truncation=True, max_length=128).input_ids for t in CALIB_PROSE]
    eval_encs = [tok(t, return_tensors="pt", truncation=True, max_length=160).input_ids for t in EVAL_PASSAGES]

    # 1. Mechanism checks
    mech = run_mechanism_checks(model, tok, mech_layers)
    for lk, mv in mech.items():
        print(f"  [Mech {lk}] cos1={mv['cos_v1_prose_code']}, ang2D={mv['principal_cos_2d']}, top_prose={mv['top_sink_tokens_prose'][:3]}, w={mv['weight_alignment']}", flush=True)

    # 2. Offline calibration
    mod_calib, proj_summary = calibrate_linear_inputs(model, calib_encs, max_rank=4, max_k=4)
    for fam, ps in proj_summary.items():
        print(f"  [Proj {fam:9s}] erank={ps['mean_erank']:5.2f}, sv1={ps['mean_sv1']:.3f}, eff_sup={ps['mean_eff_sup']:5.1f}, crest={ps['mean_crest']:5.2f} | MSE/raw: HCD1={ps['hcd1_over_raw_mse']:.3f}, HCD4={ps['hcd4_over_raw_mse']:.3f}, Ax4={ps['ax4_over_raw_mse']:.3f}, Had={ps['had_over_raw_mse']:.3f}", flush=True)

    # 3. End-to-End Training-Free W1.58A4 PPL Benchmarks
    base_ppl = round(eval_ppl(model, eval_encs), 4)
    print(f"  [PPL] BF16_baseline = {base_ppl:.4f}", flush=True)

    w158a4 = {"BF16_baseline": base_ppl, "all_linear": {}, "resid_only": {}}
    configs = [
        ("INT4_absmax", "int4_absmax", 0),
        ("INT4_absmean_2.5", "int4_absmean", 0),
        ("AxisSplit_k1", "axis_split", 1),
        ("AxisSplit_k4", "axis_split", 4),
        ("HCD_r1", "hcd", 1),
        ("HCD_r2", "hcd", 2),
        ("HCD_r4", "hcd", 4),
        ("Hadamard_online", "int4_hadamard", 0),
    ]
    for scope_key, scope_arg in [("all_linear", "all"), ("resid_only", "resid")]:
        print(f"  --- Scope: {scope_key} ---", flush=True)
        for cname, mode, rk in configs:
            p = eval_quant_regime(model, eval_encs, mod_calib, mode=mode, scope=scope_arg, rank=rk)
            w158a4[scope_key][cname] = p
            print(f"    {cname:18s}: PPL = {p:9.4f}  (delta = {p - base_ppl:+8.4f})", flush=True)

    results["models"][model_id] = {
        "mechanism": mech,
        "proj_summary": proj_summary,
        "w158a4_ppl": w158a4,
    }

    del model, mod_calib
    gc.collect()
    torch.cuda.empty_cache()

results["elapsed_sec"] = round(time.time() - t0, 2)
with open("probe4e_hcd_w158a4.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nDONE in {results['elapsed_sec']}s")
