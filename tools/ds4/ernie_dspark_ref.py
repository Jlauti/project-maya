"""tools/ds4/ernie_dspark_ref.py - ERNIE-5.5-Flash's DSpark drafter in torch, straight from Baidu's checkpoint (the
model.mtp.* shards): the oracle for maya-ds4's ERNIE drafter, and a way to measure the drafter's acceptance on the
trunk's own hidden states before the engine runs it.

    # the drafter on random taps: it runs, its numbers are finite, its drafts are tokens
    python tools/ds4/ernie_dspark_ref.py --shards <dir> --pack <ERNIE pack> --synthetic
    # dspark.bin (ernie_drafter_pack.py) against the checkpoint, value for value
    python tools/ds4/ernie_dspark_ref.py --shards <dir> --pack <pack> --check-pack <dir with dspark.bin> [--sample 40]
    # acceptance: a sequence (prompt + the model's greedy answer) through ref_ernie55.py --dump (its streams after every
    # layer, its logits), then the drafter round by round over the answer, as greedy speculative decoding runs it
    python tools/ds4/ernie_dspark_ref.py --shards <dir> --pack <pack> --accept ref.npz --answer-from <first answer index>

It follows baidu/vLLM-ERNIE (src/vllm_ernie/models/ernie5_5/nvidia/dspark.py and model.py, Apache-2.0):
  * taps: the four streams' mean after layers 39, 40, 41 (dspark_target_layer_ids 40..42: the streams entering them),
    concatenated; main_x = main_norm(main_proj(taps)) (feature_projection / feature_norm)
  * the context ring: every block's own kv = kv_layernorm(linear_kv_proj(main_x)), RoPE at the context position
  * a round: the block [y, noise x 6] at positions p0..p0 + 6 (y the last committed token at p0, the ring holding the
    positions before it) through three ERNIE decoder layers - window attention (HCA's without the compressor: q per
    head RMS normed, one 512-wide KV head over the ring's last sliding_window rows and the whole block, plain RoPE at
    rope_theta on the last 64 dims, the sink, VHA, the sigmoid gate on the grouped wo_a), the latent MoE (two routers,
    512 experts, 10 picks, MXFP4 experts in the 2048-wide latent), Hyper-Connections - then mhc_contract's collapse,
    the drafter's own norm, the trunk's head, the Markov bias of the previous token, multimax; the drafts greedy
  * the confidence: sigmoid(proj([collapsed row, markov embedding of the previous token]))
Weights are decoded here from the checkpoint's own FP8 (E4M3, an F32 scale a 128 x 128 block) / FP4 (E2M1 codes, an
E8M0 scale a 32) / BF16 / F32 tensors, not from dspark.bin; activations F32.  Assumptions to settle against the engine
and the acceptance: the block attends to itself both ways (--causal: only to earlier rows), the ring is kept exactly
(--sim-fp8: rounded as maya-ds4 keeps its window rows).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ref_ernie55 import freqs_cis, rms, rope_pairs, sinked_attn, situ  # noqa: E402

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
TAP_AFTER = (39, 40, 41)   # (dspark_target_layer_ids 40..42: the streams entering them)


class Ckpt:
    """The drafter's shards: each tensor decoded to F32 on request."""

    def __init__(self, d: pathlib.Path):
        self.t = {}
        wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        for name in sorted({v for k, v in wm.items() if k.startswith("model.mtp.")}):
            raw = np.memmap(d / name, np.uint8, mode="r")
            n = struct.unpack("<Q", bytes(raw[:8]))[0]
            head = json.loads(bytes(raw[8:8 + n]))
            head.pop("__metadata__", None)
            for k, e in head.items():
                if k.startswith("model.mtp."):   # (the last shards also hold some of the trunk's tensors)
                    self.t[k] = (raw, 8 + n, e)

    def raw(self, k):
        raw, base, e = self.t[k]
        a, b = e["data_offsets"]
        return raw[base + a:base + b], e["dtype"], list(e["shape"])

    def get(self, k) -> torch.Tensor:
        w, dt, sh = self.raw(k)
        if dt == "F32":
            return torch.from_numpy(np.frombuffer(w, np.float32).reshape(sh).copy())
        if dt == "BF16":
            return torch.from_numpy(np.frombuffer(w, np.int16).reshape(sh).copy()).view(torch.bfloat16).float()
        if dt == "F8_E4M3":
            v = torch.from_numpy(np.asarray(w).reshape(sh).copy()).view(torch.float8_e4m3fn).float()
            sk = (k[:-len(".weight")] + ".weight_scale_inv") if k.endswith(".weight") else k + "_scale_inv"
            s = self.get(sk)
            return v * s.repeat_interleave(128, 0)[:sh[0]].repeat_interleave(128, 1)[:, :sh[1]]
        if dt == "I8":   # FP4 E2M1 codes two to a byte (the first in the low nibble), an E8M0 scale a 32 along K
            s, sdt, ssh = self.raw(k + "_scale_inv")
            p = torch.from_numpy(np.asarray(w).reshape(sh).copy()).view(torch.uint8)
            codes = torch.stack([p & 15, p >> 4], -1).reshape(sh[0], sh[1] * 2).long()
            sc = torch.exp2(torch.from_numpy(np.asarray(s).reshape(ssh).astype(np.float32)) - 127.0)
            return E2M1[codes] * sc.repeat_interleave(32, 1)
        raise SystemExit("%s: dtype %s" % (k, dt))


def pack_conf(pack: pathlib.Path):
    cfg, files, tens = {}, {}, {}
    for line in (pack / "ds4.txt").read_text().splitlines():
        k, _, v = line.partition(" ")
        cfg[k] = v
    for line in (pack / "tensors.txt").read_text().splitlines():
        p = line.split()
        if p[0] == "file":
            files[int(p[1])] = p[2]
        elif p[0] == "t":
            tens[p[1]] = (p[2], int(p[3]), int(p[4]), int(p[5]), [int(x) for x in p[6:]])
    return cfg, files, tens


class Trunk:
    """The trunk's embedding, head and multimax (BF16 in the GGUF), read in place."""

    def __init__(self, pack: pathlib.Path):
        self.cfg, files, tens = pack_conf(pack)
        model = pathlib.Path(self.cfg["model_dir"])

        def mm(name):
            dt, fi, off, nb, sh = tens[name]
            if dt != "BF16":
                raise SystemExit("%s: %s, the oracle reads BF16" % (name, dt))
            p = pathlib.Path(files[fi])
            return np.memmap(p if p.is_absolute() else model / p, np.int16, mode="r", offset=off, shape=tuple(sh))

        self.embed, self.head = mm("embed.weight"), mm("head.weight")
        self.mm_r = torch.from_numpy(np.array(mm("multimax.ranges"))).view(torch.bfloat16).float()
        self.mm_t = torch.from_numpy(np.array(mm("multimax.ts"))).view(torch.bfloat16).float()
        self._head = None

    def emb(self, ids):
        return torch.from_numpy(np.array(self.embed[np.asarray(ids)])).view(torch.bfloat16).float()

    def logits(self, x):   # x [T, D] normed -> [T, vocab] before multimax
        if self._head is None:   # (3.3 GB as F32: once)
            self._head = torch.from_numpy(np.array(self.head)).view(torch.bfloat16).float()
        return x @ self._head.T

    def multimax(self, z):
        r, t = self.mm_r, self.mm_t
        return (z + t[0] * (r[0] - z).relu() + t[1] * (z - r[1]).relu() + t[2] * (r[2] - z).relu().square() +
                t[3] * (z - r[3]).relu().square())


class Drafter:
    def __init__(self, ck: Ckpt, c: dict, causal=False, sim_fp8=False, cache_gb=4.0):
        self.ck, self.c = ck, c
        self.D, self.hc = c["hidden_size"], c["hc_mult"]
        self.eps, self.hc_eps = c["rms_norm_eps"], c["hc_eps"]
        self.H, self.HD, self.rd = c["num_attention_heads"], c["head_dim"], c["qk_rope_head_dim"]
        self.G, self.R, self.win = c["o_groups"], c["o_lora_rank"], c["sliding_window"]
        self.k = c["num_experts_per_tok"]
        self.beta, self.lin = c["activation_situ_beta"], c["activation_situ_linear_beta"]
        self.bs = c["dspark_block_size"]
        self.noise = c["dspark_noise_token_id"]
        self.fc = freqs_cis(self.rd, 1 << 16, 0, c["rope_theta"], 1.0, 32, 1)   # plain RoPE at rope_theta
        self.nb = 1 + max(int(k.split(".")[2]) for k in ck.t if k.split(".")[2].isdigit())
        self.causal, self.sim_fp8 = causal, sim_fp8
        self.w = {}
        self.ex = collections.OrderedDict()   # (decoded experts, F16, least recently used out first)
        self.ex_bytes, self.ex_cap = 0, int(cache_gb * 1e9)
        self.ring = [dict() for _ in range(self.nb)]
        self.stats = collections.Counter()

    def W(self, k):
        if k not in self.w:
            self.w[k] = self.ck.get(k)
        return self.w[k]

    def E(self, k):
        if k in self.ex:
            self.ex.move_to_end(k)
            self.stats["expert hit"] += 1
            return self.ex[k].float()
        self.stats["expert decode"] += 1
        v = self.ck.get(k)
        h = v.half()
        self.ex[k] = h
        self.ex_bytes += h.numel() * 2
        while self.ex_bytes > self.ex_cap:
            _, old = self.ex.popitem(last=False)
            self.ex_bytes -= old.numel() * 2
        return v

    def kvround(self, kv):
        if not self.sim_fp8:
            return kv
        sys.path.insert(0, str(HERE))
        import ref
        return ref.fp8_round(kv, 32)

    def seed(self, p0, taps):
        """taps [n, 3 D] for positions p0.. -> every block's ring rows there."""
        main_x = rms(taps @ self.W("model.mtp.feature_projection.weight").T, self.W("model.mtp.feature_norm.weight"),
                     self.eps)
        n = taps.shape[0]
        fc = self.fc[p0:p0 + n]
        for b in range(self.nb):
            A = "model.mtp.%d.self_attn." % b
            kv = rms(main_x @ self.W(A + "linear_kv_proj.weight").T, self.W(A + "kv_layernorm.weight"), self.eps)
            kv = self.kvround(torch.cat([kv[:, :-self.rd], rope_pairs(kv[:, -self.rd:], fc)], -1))
            for i in range(n):
                self.ring[b][p0 + i] = kv[i]

    def hc_mixes(self, h, P):
        hc = self.hc
        fn = self.W(P + "mapping_proj.weight")                 # [in][out] in the checkpoint
        fn = fn.T if fn.shape[0] == hc * self.D else fn
        base = self.W(P + "bias")
        scale = torch.stack([self.W(P + a).reshape(()) for a in ("alpha_pre", "alpha_post", "alpha_res")])
        xf = h.flatten(1).float()
        mixes = (xf @ fn.T) / (xf.square().mean(-1, keepdim=True).sqrt() + self.eps)
        pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc])
        post = 2.0 * torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
        comb = (mixes[:, 2 * hc:] * scale[2] + base[2 * hc:]).view(-1, hc, hc)
        e = self.hc_eps
        comb = comb.softmax(-1) + e
        comb = comb / (comb.sum(-2, keepdim=True) + e)
        for _ in range(self.c["hc_sinkhorn_iters"] - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + e)
            comb = comb / (comb.sum(-2, keepdim=True) + e)
        return ((pre + e).unsqueeze(-1) * h).sum(1), post, comb

    @staticmethod
    def hc_post(y, res, post, comb):
        return post.unsqueeze(-1) * y.unsqueeze(1) + (comb.unsqueeze(-1) * res.unsqueeze(2)).sum(1)

    def lin_(self, x, name):
        return x @ self.W(name + ".weight").T

    def attention(self, b, x, p0):
        A = "model.mtp.%d.self_attn." % b
        T = x.shape[0]
        H, D, rd, G, R = self.H, self.HD, self.rd, self.G, self.R
        fc = self.fc[p0:p0 + T]
        qr = rms(self.lin_(x, A + "linear_q_down_proj"), self.W(A + "q_layernorm.weight"), self.eps)
        gate = self.lin_(qr, A + "gate_proj")
        q = self.lin_(qr, A + "linear_q_up_proj").view(T, H, D)
        q = rms(q, None, self.eps)
        q = torch.cat([q[..., :-rd], rope_pairs(q[..., -rd:], fc)], -1)
        kv = rms(self.lin_(x, A + "linear_kv_proj"), self.W(A + "kv_layernorm.weight"), self.eps)
        kv = self.kvround(torch.cat([kv[:, :-rd], rope_pairs(kv[:, -rd:], fc)], -1))
        ps = [p for p in range(max(0, p0 - self.win), p0) if p in self.ring[b]]
        keys = torch.cat([torch.stack([self.ring[b][p] for p in ps]), kv], 0) if ps else kv
        s = torch.einsum("thd,kd->thk", q, keys) * D ** -0.5
        if self.causal:   # (each block row only the ring and the rows before it)
            vis = torch.ones(T, keys.shape[0], dtype=torch.bool)
            vis[:, len(ps):] = torch.tril(torch.ones(T, T, dtype=torch.bool))
            s = s.masked_fill(~vis.unsqueeze(1), float("-inf"))
        o = sinked_attn(s, keys, self.W(A + "core_attention.attn_sink").float())
        o = torch.cat([o[..., :-rd], rope_pairs(o[..., -rd:], fc, inverse=True)], -1)
        U, V = self.W(A + "vha_postmix_U"), self.W(A + "vha_postmix_V")
        o = o + torch.einsum("hr,gr,tgd->thd", V, U, o)
        wo_a = self.W(A + "linear_o_group_proj").view(G, R, -1)
        z = torch.einsum("tgd,grd->tgr", o.reshape(T, G, -1), wo_a).reshape(T, G * R)
        return self.lin_(z * torch.sigmoid(gate), A + "o_proj")

    def moe(self, b, x):
        M = "model.mtp.%d.block_sparse_moe." % b
        T = x.shape[0]
        scores = torch.sigmoid(self.lin_(x, M + "gate")) + torch.sigmoid(x @ self.W(M + "gate.weight_1").T)
        idx = (scores + self.W(M + "e_score_correction_bias")).topk(self.k, dim=-1)[1]
        wts = scores.gather(1, idx)
        wts = wts / wts.sum(-1, keepdim=True).clamp_min(1e-20)
        wts = wts * self.W(M + "gate.routed_scaling_factor_param")[idx]
        lat = self.lin_(x, M + "fc1_latent_proj")
        y = torch.zeros(T, lat.shape[1])
        for e in torch.unique(idx).tolist():
            P = M + "experts.%d." % e
            rows, slot = torch.where(idx == e)
            xs = lat[rows]
            h = situ(xs @ self.E(P + "w1.weight").T, xs @ self.E(P + "w3.weight").T, self.beta, self.lin)
            y.index_add_(0, rows, (h * wts[rows, slot, None]) @ self.E(P + "w2.weight").T)
        y = self.lin_(rms(y, self.W(M + "latent_norm.weight"), self.eps), M + "fc2_latent_proj")
        S = M + "shared_experts."
        return y + self.lin_(situ(self.lin_(x, S + "w1"), self.lin_(x, S + "w3"), self.beta, self.lin), S + "w2"), idx

    def block(self, emb, p0):
        """emb [T, D] at positions p0.. -> the collapsed rows [T, D], each block's routes"""
        h = emb.unsqueeze(1).repeat(1, self.hc, 1)
        routes = []
        self.streams = []   # (each block's stream as it leaves it: --dump compares the engine's)
        for b in range(self.nb):
            B = "model.mtp.%d." % b
            res = h
            x, post, comb = self.hc_mixes(h, B + "self_attention_hyper_connection.")
            y = self.attention(b, rms(x, self.W(B + "input_layernorm.weight"), self.eps), p0)
            h = self.hc_post(y, res, post, comb)
            res = h
            x, post, comb = self.hc_mixes(h, B + "mlp_hyper_connection.")
            y, idx = self.moe(b, rms(x, self.W(B + "post_attention_layernorm.weight"), self.eps))
            routes.append(idx)
            h = self.hc_post(y, res, post, comb)
            self.streams.append(h)
        fn = self.W("model.mtp.mhc_contract.hc_head_fn")
        fn = fn.T if fn.shape[0] == self.hc * self.D else fn
        xf = h.flatten(1)
        mixes = (xf @ fn.T) / (xf.square().mean(-1, keepdim=True).sqrt() + self.eps)
        pre = torch.sigmoid(mixes * self.W("model.mtp.mhc_contract.hc_head_scale").reshape(()) +
                            self.W("model.mtp.mhc_contract.hc_head_base")) + self.hc_eps
        return (pre.unsqueeze(-1) * h).sum(1), routes

    def draft(self, trunk: Trunk, y: int, p0: int, n=None):
        """one round from y at p0: the greedy drafts, their confidences, the collapsed rows"""
        n = n or self.bs
        xh, routes = self.block(trunk.emb([y] + [self.noise] * (n - 1)), p0)
        lg = trunk.logits(rms(xh, self.W("model.mtp.norm.weight"), self.eps))
        w1, w2 = self.W("model.mtp.markov_head.markov_w1.weight"), self.W("model.mtp.markov_head.markov_w2.weight")
        cw = self.W("model.mtp.confidence_head.projection.weight")[0]
        toks, conf, p = [], [], y
        for i in range(n):
            me = w1[:, p]
            conf.append(float(torch.sigmoid(torch.cat([xh[i], me]) @ cw)))
            p = int(trunk.multimax(lg[i] + w2 @ me).argmax())
            toks.append(p)
        return toks, conf, xh, routes


def taps_of(hs):
    """hs [layers, T, hc, D] (ref_ernie55.py --dump) -> [T, 3 D]"""
    return torch.cat([torch.from_numpy(np.ascontiguousarray(hs[li])).float().mean(1) for li in TAP_AFTER], -1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True, help="the folder with the drafter's shards and the index")
    ap.add_argument("--pack", required=True, help="the ERNIE maya-ds4 pack (ds4.txt, tensors.txt: embedding, head)")
    ap.add_argument("--config", help="config.json (default: the one beside the shards)")
    ap.add_argument("--synthetic", action="store_true", help="a round on random taps")
    ap.add_argument("--check-pack", metavar="DIR", help="dspark.bin / dspark.json there against the checkpoint")
    ap.add_argument("--sample", type=int, default=40, help="(--check-pack) tensors to compare, plus every non-expert")
    ap.add_argument("--accept", metavar="NPZ", help="ref_ernie55.py --dump output (ids, logits, hs)")
    ap.add_argument("--answer-from", type=int, help="(--accept) the answer's first index in the ids")
    ap.add_argument("--block", type=int, help="drafts a round (default dspark_block_size)")
    ap.add_argument("--causal", action="store_true", help="the block attends only to its earlier rows")
    ap.add_argument("--sim-fp8", action="store_true", help="round the ring and block rows to FP8 as maya-ds4 does")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache-gb", type=float, default=4.0, help="decoded experts kept (F16)")
    ap.add_argument("--out", help="(--accept) a JSON of the rounds")
    ap.add_argument("--dump", metavar="BIN", help="maya-ds4's DS4_DSPARK_DUMP: its seeds replayed, its rounds checked")
    ap.add_argument("--rounds", type=int, default=4, help="(--dump) draft rounds to check (from --skip)")
    ap.add_argument("--skip", type=int, default=0, help="(--dump) draft rounds to pass over first")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sd = pathlib.Path(a.shards)
    c = json.loads(pathlib.Path(a.config or sd / "config.json").read_text())
    ck = Ckpt(sd)
    if a.check_pack:
        return check_pack(ck, pathlib.Path(a.check_pack), a.sample)
    trunk = Trunk(pathlib.Path(a.pack))
    dr = Drafter(ck, c, causal=a.causal, sim_fp8=a.sim_fp8, cache_gb=a.cache_gb)
    if a.synthetic:
        g = torch.Generator().manual_seed(0)
        n = 24
        taps = torch.randn(n, 3 * dr.D, generator=g) * 2.0
        t0 = time.time()
        dr.seed(0, taps)
        toks, conf, xh, routes = dr.draft(trunk, 1024 + 7, n, a.block)
        ok = bool(torch.isfinite(xh).all()) and all(0 <= t < c["vocab_size"] for t in toks)
        print("synthetic: %d ring rows, a round at %d: drafts %s, confidence %s, hidden rms %s, finite %s, %.1f s" % (
            n, n, toks, ["%.3f" % x for x in conf], ["%.2f" % float(r) for r in xh.square().mean(-1).sqrt()], ok,
            time.time() - t0))
        for b, r in enumerate(routes):
            print("  block %d routes (row 0): %s" % (b, r[0].tolist()))
        return 0 if ok else 1
    if a.accept:
        return accept(dr, trunk, a)
    if a.dump:
        return dump_check(dr, trunk, a)
    ap.error("one of --synthetic, --check-pack, --accept, --dump")
    return 2


def dump_records(path, nb, hc, win, hd, D):
    """maya-ds4's DS4_DSPARK_DUMP: 'S' seeds (the first position, the taps), 'D' draft rounds (the block's position, y,
    the drafts, their confidences, the collapsed rows before the norm, then per block the ring it read - BF16, its
    slots as they lie - and the stream it left)"""
    with open(path, "rb") as f:
        while True:
            hb = f.read(32)
            if len(hb) < 32:
                return
            kind, a, b, c = struct.unpack("<4q", hb)
            if kind == ord("S"):
                yield "S", a, np.frombuffer(f.read(b * c * 4), np.float32).reshape(b, c)
            elif kind == ord("D"):
                T = c
                toks = np.frombuffer(f.read(T * 4), np.int32)
                conf = np.frombuffer(f.read(T * 4), np.float32)
                x = np.frombuffer(f.read(T * D * 4), np.float32).reshape(T, D)
                rings, streams = [], []
                for _ in range(nb):
                    r = np.frombuffer(f.read(win * hd * 2), np.uint16).reshape(win, hd)
                    rings.append((r.astype(np.uint32) << 16).view(np.float32))
                    streams.append(np.frombuffer(f.read(T * hc * D * 4), np.float32).reshape(T, hc, D))
                yield "D", (a, b, T, toks, conf, x, rings, streams), None
            else:
                raise SystemExit("dump: record %d" % kind)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def dump_check(dr: Drafter, trunk: Trunk, a) -> int:
    """the engine's seeds replayed into the oracle's rings, then its rounds against the oracle's: each block's ring and
    stream, the collapsed rows, the confidences (on the engine's chain), the drafts (the oracle's own greedy chain)"""
    seen = done = 0
    worst_x = worst_c = 0.0
    agree = total = 0
    for kind, v, taps in dump_records(a.dump, dr.nb, dr.hc, dr.win, dr.HD, dr.D):
        if kind == "S":
            dr.seed(v, torch.from_numpy(taps.copy()))
            continue
        p0, y, T, toks, conf, xd, rings, streams = v
        seen += 1
        if seen <= a.skip:
            continue
        t0 = time.time()
        ref_t, ref_c, xh, routes = dr.draft(trunk, int(y), int(p0), int(T))
        for b in range(dr.nb):
            ps = [p for p in range(max(0, p0 - dr.win), p0) if p in dr.ring[b]]
            er = torch.from_numpy(rings[b][[p % dr.win for p in ps]].copy())
            rr = torch.stack([dr.ring[b][p] for p in ps])
            print("  block %d: ring rel err %.4f (%d rows), stream rel err %.4f, routes row 0 %s" % (
                b, rel(er, rr), len(ps), rel(torch.from_numpy(streams[b].copy()), dr.streams[b]),
                sorted(routes[b][0].tolist())), flush=True)
        ex = torch.from_numpy(xd.copy())
        prev = [int(y)] + [int(t) for t in toks[:-1]]   # (the confidences on the engine's own chain)
        w1 = dr.W("model.mtp.markov_head.markov_w1.weight")
        cw = dr.W("model.mtp.confidence_head.projection.weight")[0]
        cf = torch.sigmoid(torch.cat([xh, w1[:, prev].T], -1) @ cw)
        rerr = ((ex - xh).norm(dim=-1) / xh.norm(dim=-1)).tolist()
        cos = F.cosine_similarity(ex, xh, dim=-1).tolist()
        dc = (torch.from_numpy(conf.copy()) - cf).abs().tolist()
        worst_x, worst_c = max(worst_x, max(rerr)), max(worst_c, max(dc))
        same = sum(int(r == int(t)) for r, t in zip(ref_t, toks))
        agree += same
        total += T
        print("round %d (pos %d, y %d, %.0f s): hidden rel err %s, cos %s; conf engine %s ref %s; drafts engine %s ref "
              "%s (%d of %d)" % (
                  seen, p0, y, time.time() - t0, " ".join("%.4f" % r for r in rerr), " ".join("%.5f" % c for c in cos),
                  " ".join("%.3f" % c for c in conf.tolist()), " ".join("%.3f" % c for c in cf.tolist()),
                  list(map(int, toks)), ref_t, same, T), flush=True)
        done += 1
        if done >= a.rounds:
            break
    print("DUMP CHECK: %d rounds, worst hidden rel err %.4f, worst conf diff %.4f, drafts agree %d of %d" % (
        done, worst_x, worst_c, agree, total))
    return 0 if done > 0 else 1


def check_pack(ck: Ckpt, d: pathlib.Path, sample: int) -> int:
    """dspark.bin's entries decoded back against the checkpoint's own tensors: every non-expert, and `sample` experts."""
    j = json.loads((d / "dspark.json").read_text())
    raw = np.memmap(d / "dspark.bin", np.uint8, mode="r")
    by = {e[0]: e for e in j["tensors"]}
    rng = np.random.default_rng(0)
    ex = [n for n in by if ".ffn.experts." in n]
    names = [n for n in by if ".ffn.experts." not in n] + list(rng.choice(ex, min(sample, len(ex)), replace=False))
    back = {"mtp.main_proj.weight": "model.mtp.feature_projection.weight",
            "mtp.main_norm.weight": "model.mtp.feature_norm.weight",
            "mtp.markov_head.embed.weight": "model.mtp.markov_head.markov_w1.weight",
            "mtp.markov_head.head.weight": "model.mtp.markov_head.markov_w2.weight",
            "mtp.confidence_head.proj.weight": "model.mtp.confidence_head.projection.weight",
            "mtp.norm.weight": "model.mtp.norm.weight", "mtp.hc_head_fn": "model.mtp.mhc_contract.hc_head_fn",
            "mtp.hc_head_base": "model.mtp.mhc_contract.hc_head_base",
            "mtp.hc_head_scale": "model.mtp.mhc_contract.hc_head_scale"}
    sys.path.insert(0, str(HERE))
    from pack_ernie55 import COMMON, HCA_NAMES
    inv = {v: k for k, v in list(COMMON.items()) + list(HCA_NAMES.items())}
    bad = checked = 0
    for n in names:
        _, dt, off, nb, sh = by[n]
        b = raw[off:off + nb]
        if dt == "F32":
            got = torch.from_numpy(np.frombuffer(b, np.float32).reshape(sh).copy())
        elif dt == "BF16":
            got = torch.from_numpy(np.frombuffer(b, np.int16).reshape(sh).copy()).view(torch.bfloat16).float()
        elif dt == "F8_E4M3":
            got = torch.from_numpy(np.asarray(b).reshape(sh).copy()).view(torch.float8_e4m3fn).float()
        elif dt == "MXFP4":
            blk = torch.from_numpy(np.asarray(b).reshape(-1, 17).copy())
            lo, hi = (blk[:, 1:] & 15).long(), (blk[:, 1:] >> 4).long()
            v = torch.cat([E2M1[lo], E2M1[hi]], 1) * torch.exp2(blk[:, :1].float() - 127.0)
            got = v.reshape(sh)
        else:
            print("  %s: dtype %s" % (n, dt))
            bad += 1
            continue
        # the checkpoint's tensor this came from, and how it was laid out
        if n.endswith("_scale_inv") and n[:-len("_scale_inv")] in back:
            want = ck.get(back[n[:-len("_scale_inv")]][:-len(".weight")] + ".weight_scale_inv")
        elif n in back:
            want = ck.get(back[n]) if dt != "F8_E4M3" else None
            if n in ("mtp.markov_head.embed.weight", "mtp.hc_head_fn"):
                want = want.T
            if dt == "F8_E4M3":
                w, _, _ = ck.raw(back[n])
                want = torch.from_numpy(np.asarray(w).reshape(sh).copy()).view(torch.float8_e4m3fn).float()
        else:
            parts = n.split(".")
            blk_i, rest = parts[1], ".".join(parts[2:])
            C = "model.mtp.%s." % blk_i
            if rest.startswith("ffn.experts."):
                _, _, e, role, _ = rest.split(".")
                want = ck.get(C + "block_sparse_moe.experts.%s.%s.weight" % (e, role))
            elif rest.startswith("hc_"):
                kind = "self_attention" if rest.startswith("hc_attn") else "mlp"
                H = C + kind + "_hyper_connection."
                if rest.endswith("_fn"):
                    want = ck.get(H + "mapping_proj.weight").T
                elif rest.endswith("_base"):
                    want = ck.get(H + "bias")
                else:
                    want = torch.cat([ck.get(H + x).reshape(1) for x in ("alpha_pre", "alpha_post", "alpha_res")])
            elif ".slice." in rest:
                g = int(rest.split(".")[3])
                src = C + "self_attn.linear_o_group_proj"
                if rest.endswith("_scale_inv"):
                    full = ck.get(src + "_scale_inv")
                    q = full.shape[0] // 8
                    want = full[g * q:(g + 1) * q]
                else:
                    w, _, wsh = ck.raw(src)
                    full = torch.from_numpy(np.asarray(w).reshape(wsh).copy()).view(torch.float8_e4m3fn).float()
                    q = full.shape[0] // 8
                    want = full[g * q:(g + 1) * q]
            else:
                key = rest[:-len("_scale_inv")] if rest.endswith("_scale_inv") else rest
                src = C + inv[key]
                if rest.endswith("_scale_inv"):
                    want = ck.get(src[:-len(".weight")] + ".weight_scale_inv")
                elif dt == "F8_E4M3":
                    w, _, wsh = ck.raw(src)
                    want = torch.from_numpy(np.asarray(w).reshape(wsh).copy()).view(torch.float8_e4m3fn).float()
                else:
                    want = ck.get(src)
        same = want.shape == got.shape and bool(torch.equal(want.reshape(got.shape), got) or
                                                (torch.isnan(want).equal(torch.isnan(got)) and torch.equal(
                                                    torch.nan_to_num(want), torch.nan_to_num(got))))
        checked += 1
        if not same:
            bad += 1
            print("  DIFFERS: %s (%s %s)" % (n, dt, sh))
    print("check-pack: %d entries in dspark.json (%d from the checkpoint's %s tensors); %d compared, %d differ" % (
        len(by), len(by), j.get("checkpoint_tensors"), checked, bad))
    return 1 if bad else 0


def accept(dr: Drafter, trunk: Trunk, a) -> int:
    """Greedy speculative decoding over the answer, round by round: y at p0 (the last committed token), the ring the
    taps of every earlier position, the drafts kept while they match the text (the engine's own greedy answer; how
    often the reference's argmax agrees with it is printed as a check on the taps)."""
    z = np.load(a.accept)
    ids, logits, hs = z["ids"].tolist(), z["logits"], z["hs"]
    N = len(ids)
    a0 = a.answer_from
    tgt = logits.argmax(-1)   # the trunk's greedy token after each position
    taps = taps_of(hs)
    n = a.block or dr.bs
    agree_text = sum(int(tgt[t] == ids[t + 1]) for t in range(a0 - 1, N - 1))
    print("sequence %d tokens, answer from %d (%d tokens); the reference's greedy matches the text at %d of %d" % (
        N, a0, N - a0, agree_text, N - a0), flush=True)
    seeded = 0
    p0 = a0
    rounds, pos_reach, pos_keep = [], collections.Counter(), collections.Counter()
    t0 = time.time()
    while p0 + 1 < N:
        if seeded < p0:
            dr.seed(seeded, taps[seeded:p0])
            seeded = p0
        toks, conf, _, _ = dr.draft(trunk, ids[p0], p0, n)
        kept = 0
        for j, d in enumerate(toks):
            t = p0 + j + 1
            if t >= N:
                break
            pos_reach[j + 1] += 1
            if d == ids[t]:   # (the text is the engine's own greedy answer: what its verify would have kept)
                kept += 1
                pos_keep[j + 1] += 1
            else:
                break
        rounds.append({"p0": p0, "y": ids[p0], "drafts": toks, "conf": [round(x, 3) for x in conf], "kept": kept,
                       "text": ids[p0 + 1:p0 + 1 + n]})
        print("  round %3d at %4d: kept %d of %d  drafts %s  text %s  conf %s" % (
            len(rounds), p0, kept, n, toks, ids[p0 + 1:p0 + 1 + n], " ".join("%.2f" % x for x in conf)), flush=True)
        p0 += kept + 1   # (the kept drafts and the trunk's own token after them)
    tokens = sum(r["kept"] + 1 for r in rounds)
    print("rounds %d, tokens %d: %.2f tokens a round, %.2f drafts kept a round, %.1f s (%s)" % (
        len(rounds), tokens, tokens / max(1, len(rounds)), (tokens - len(rounds)) / max(1, len(rounds)),
        time.time() - t0, dict(dr.stats)))
    print("per position (kept / reached): " + " ".join(
        "%d: %d/%d %.0f%%" % (j, pos_keep[j], pos_reach[j], 100.0 * pos_keep[j] / pos_reach[j])
        for j in sorted(pos_reach) if pos_reach[j]))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"rounds": rounds, "per_position": {
            j: [pos_keep[j], pos_reach[j]] for j in sorted(pos_reach)}, "block": n, "causal": dr.causal,
            "sim_fp8": dr.sim_fp8, "answer_from": a0, "n": N, "ref_matches_text": agree_text}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
