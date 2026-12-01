"""tools/ds4/ernie_drafter_pack.py - ERNIE-5.5-Flash's DSpark drafter (the speculative decoder the Maya GGUFs leave out)
from baidu/ERNIE-5.5-Flash-Preview's own checkpoint (model.mtp.*, in model-00119..00128-of-00128), as one file in the
formats maya-ds4's ernie55 path runs, the way drafter_pack.py does it for DeepSeek-V4.1.

    python tools/ds4/ernie_drafter_pack.py --dir <folder with the shards, config.json, model.safetensors.index.json>
                                           [--out <folder>]          -> dspark.bin + dspark.json there

The drafter: feature_projection / feature_norm over the taps of target layers 40..42 (the streams' mean entering them),
three ERNIE decoder layers (window-only attention: HCA's without the compressor, plain RoPE at rope_theta; the 512-expert
latent MoE; Hyper-Connections), mhc_contract's collapse, its own norm, a Markov head and a confidence head.  The
embedding, the head and multimax are the trunk's.

Every value is kept exactly, under the trunk pack's names (pack_ernie55.py) with mtp.N. for layers.N.:
  * the dense FP8 (E4M3 bytes) as F8_E4M3 with its F32 scale a 128 x 128 block beside it (<name>_scale_inv), as the
    trunk's; the grouped wo_a a group an entry (attn.wo_a.slice.G.weight and its scale's rows)
  * the routed experts (FP4 E2M1 codes two to a byte, the first in the low nibble, an E8M0 scale a 32) as ggml's MXFP4
    blocks (drafter_pack.py's fp4_to_mxfp4), each role's experts (w1, w3, w2) back to back in expert order: the engine
    reads expert e of a role at the first one's offset + e x its size
  * the Hyper-Connections' mixers [out][in] (the checkpoint keeps them [in][out]), their three alphas as one [3]
  * the heads: mtp.main_proj (feature_projection), mtp.main_norm (feature_norm), mtp.markov_head.embed ([vocab][rank]:
    markov_w1 is stored [rank][vocab]), mtp.markov_head.head (markov_w2), mtp.confidence_head.proj, mtp.norm,
    mtp.hc_head_fn / _base / _scale (mhc_contract) - DeepSeek's dspark.json names where the role is the same
  * BF16 and F32 as stored.
dspark.json lists every tensor (name, dtype, offset, bytes, shape) and the drafter's geometry from config.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from drafter_pack import ALIGN, data, fp4_to_mxfp4, shard  # noqa: E402
from pack_ernie55 import COMMON, HCA_NAMES  # noqa: E402

BLOCK = re.compile(r"model\.mtp\.(\d+)\.(.+)$")
EXPERT = re.compile(r"block_sparse_moe\.experts\.(\d+)\.(w[123])\.weight$")
HC = re.compile(r"(self_attention|mlp)_hyper_connection\.(mapping_proj\.weight|alpha_pre|alpha_post|alpha_res|bias)$")
HEADS = {
    "model.mtp.feature_projection.weight": "mtp.main_proj.weight",
    "model.mtp.feature_norm.weight": "mtp.main_norm.weight",
    "model.mtp.markov_head.markov_w1.weight": "mtp.markov_head.embed.weight",   # (transposed below)
    "model.mtp.markov_head.markov_w2.weight": "mtp.markov_head.head.weight",
    "model.mtp.confidence_head.projection.weight": "mtp.confidence_head.proj.weight",
    "model.mtp.norm.weight": "mtp.norm.weight",
    "model.mtp.mhc_contract.hc_head_fn": "mtp.hc_head_fn",                       # (transposed below)
    "model.mtp.mhc_contract.hc_head_base": "mtp.hc_head_base",
    "model.mtp.mhc_contract.hc_head_scale": "mtp.hc_head_scale",
}
# a draft block's attention is HCA's without the compressor (window-only)
SKIP_ATTN = ("self_attn.core_attention.compressor.",)


def dspark_config(c: dict) -> dict:
    """dspark.json's "config": the drafter's own keys and what its blocks take from the trunk's geometry."""
    keys = {k: v for k, v in c.items() if k.startswith("dspark_")}
    keys.update({
        "arch": "ernie55",
        "dspark_num_blocks": 3,
        "dspark_num_experts_per_tok": c["num_experts_per_tok"],
        "dspark_n_routed_experts": c["n_routed_experts"],
        # trained with plain RoPE at rope_theta (no YaRN), like the trunk's window rows (vLLM-ERNIE dspark.py)
        "dspark_rope_theta": c["rope_theta"],
        "sliding_window": c["sliding_window"], "hidden_size": c["hidden_size"], "hc_mult": c["hc_mult"],
        "head_dim": c["head_dim"], "qk_rope_head_dim": c["qk_rope_head_dim"], "o_groups": c["o_groups"],
        "o_lora_rank": c["o_lora_rank"], "vocab_size": c["vocab_size"],
    })
    return keys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="the folder with the drafter's shards, config.json and the index")
    ap.add_argument("--out", help="the folder to write dspark.bin / dspark.json to (default --dir)")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    out = pathlib.Path(a.out) if a.out else d
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((d / "config.json").read_text())
    wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(k for k in wm if k.startswith("model.mtp."))
    shards = sorted({wm[k] for k in names})
    heads = {}
    for s in shards:
        raw, head, base = shard(d / s)
        for k in head:
            if k.startswith("model.mtp."):
                heads[k] = (raw, base, head[k])
    missing = [k for k in names if k not in heads]
    if missing:
        raise SystemExit("in the index, not in the shards (%d): %s" % (len(missing), ", ".join(missing[:8])))
    G, R = cfg["o_groups"], cfg["o_lora_rank"]

    def get(k):
        raw, base, e = heads[k]
        return data(raw, base, e), e["dtype"], list(e["shape"])

    plan = []   # (engine name, checkpoint name, kind, packed-with-next)
    used = set()
    nb = 1 + max(int(BLOCK.match(k).group(1)) for k in names if BLOCK.match(k))
    for b in range(nb):
        P, C = "mtp.%d." % b, "model.mtp.%d." % b
        experts = {}
        for k in names:
            m = BLOCK.match(k)
            if not m or int(m.group(1)) != b or k.endswith("_scale_inv"):
                continue
            rest = m.group(2)
            em, hm = EXPERT.match(rest), HC.match(rest)
            if em:
                experts[(em.group(2), int(em.group(1)))] = k
            elif hm:
                kind = "attn" if hm.group(1) == "self_attention" else "ffn"
                if hm.group(2) == "mapping_proj.weight":
                    plan.append(("%shc_%s_fn" % (P, kind), k, "transpose", False))
                elif hm.group(2) == "bias":
                    plan.append(("%shc_%s_base" % (P, kind), k, "copy", False))
                elif hm.group(2) == "alpha_pre":
                    plan.append(("%shc_%s_scale" % (P, kind), k, "alphas", False))
                used.add(k)
                continue
            elif rest.startswith(SKIP_ATTN):
                raise SystemExit("%s: a compressor in a draft block - the drafter here is window-only" % k)
            elif rest in COMMON:
                plan.append((P + COMMON[rest], k, "plain", False))
            elif rest in HCA_NAMES:
                ck = P + HCA_NAMES[rest]
                plan.append((ck, k, "wo_a" if ck.endswith(".attn.wo_a") else "plain", False))
            else:
                raise SystemExit("%s: not a tensor the drafter's pack maps" % k)
            used.add(k)
        for role in ("w1", "w3", "w2"):   # each role's experts back to back
            ids = sorted(e for r, e in experts if r == role)
            if ids != list(range(len(ids))):
                raise SystemExit("block %d %s: experts %s..%s with gaps" % (b, role, ids[:1], ids[-1:]))
            for i, e in enumerate(ids):
                k = experts[(role, e)]
                plan.append(("%sffn.experts.%d.%s.weight" % (P, e, role), k, "fp4", i < len(ids) - 1))
                used.add(k)
    for k, v in HEADS.items():
        kind = "transpose" if k.endswith("hc_head_fn") else "transpose_bf16" if "markov_w1" in k else "plain"
        plan.append((v, k, kind, False))
        used.add(k)
    for k in names:   # the alphas' other two and the scales go with their tensors
        if k.endswith("_scale_inv") or re.search(r"hyper_connection\.alpha_(post|res)$", k):
            used.add(k)
    left = [k for k in names if k not in used]
    if left:
        raise SystemExit("tensors the pack does not map (%d): %s" % (len(left), ", ".join(left[:12])))

    entries, off = [], 0
    with (out / "dspark.bin.part").open("wb") as f:
        def put(name, dt, b, shape, packed=False):
            nonlocal off
            f.write(b)
            entries.append([name, dt, off, len(b), shape])
            off += len(b)
            if not packed:
                pad = (-off) % ALIGN
                f.write(b"\0" * pad)
                off += pad

        for name, k, kind, packed in plan:
            w, dt, shape = get(k)
            if kind == "fp4":
                if dt != "I8":
                    raise SystemExit("%s: %s, FP4 codes (I8) expected" % (k, dt))
                s, sdt, sshape = get(k + "_scale_inv")
                rows, k2 = shape
                if sshape != [rows, k2 * 2 // 32]:
                    raise SystemExit("%s: scale %s for %s" % (k, sshape, shape))
                put(name, "MXFP4", fp4_to_mxfp4(np.asarray(w), np.asarray(s), rows, k2 * 2).tobytes(), [rows, k2 * 2],
                    packed)
            elif kind == "transpose":   # F32 [in][out] -> [out][in]
                if dt != "F32" or len(shape) != 2:
                    raise SystemExit("%s: %s %s, an F32 matrix expected" % (k, dt, shape))
                put(name, "F32", np.ascontiguousarray(np.frombuffer(w, np.float32).reshape(shape).T).tobytes(),
                    shape[::-1])
            elif kind == "transpose_bf16":   # markov_w1 [rank][vocab] -> an embedding [vocab][rank]
                if dt != "BF16":
                    raise SystemExit("%s: %s, BF16 expected" % (k, dt))
                put(name, "BF16", np.ascontiguousarray(np.frombuffer(w, np.uint16).reshape(shape).T).tobytes(),
                    shape[::-1])
            elif kind == "alphas":   # pre, post, res as one [3]
                H = k[:-len("alpha_pre")]
                vals = [np.frombuffer(get(H + x)[0], np.float32) for x in ("alpha_pre", "alpha_post", "alpha_res")]
                put(name, "F32", np.concatenate(vals).astype(np.float32).tobytes(), [3])
            elif kind == "wo_a":   # [G R][in] -> a group an entry, its scale's rows with it
                s, sdt, sshape = get(k + "_scale_inv")
                if dt != "F8_E4M3" or shape[0] != G * R or R % 128 or sshape[0] * 128 != shape[0]:
                    raise SystemExit("%s: %s %s does not split in %d groups of %d rows" % (k, dt, shape, G, R))
                wb, sb = np.asarray(w).tobytes(), np.asarray(s).tobytes()
                part, spart = len(wb) // G, len(sb) // G
                for i in range(G):
                    put("%s.slice.%d.weight" % (name, i), "F8_E4M3", wb[i * part:(i + 1) * part], [R, shape[1]])
                    put("%s.slice.%d.weight_scale_inv" % (name, i), "F32", sb[i * spart:(i + 1) * spart],
                        [R // 128, sshape[1]])
            else:
                if dt not in ("F8_E4M3", "BF16", "F32"):
                    raise SystemExit("%s: %s, not a type the drafter's pack covers" % (k, dt))
                put(name, dt, np.asarray(w).tobytes(), shape)
                if dt == "F8_E4M3":
                    sk = k[:-len(".weight")] + ".weight_scale_inv"
                    if sk not in heads:
                        raise SystemExit("%s: FP8 without its block scale" % k)
                    s, sdt, sshape = get(sk)
                    if sdt != "F32" or sshape != [-(-shape[0] // 128), -(-shape[1] // 128)]:
                        raise SystemExit("%s: scale %s %s for %s" % (sk, sdt, sshape, shape))
                    put(name[:-len(".weight")] + ".weight_scale_inv", "F32", np.asarray(s).tobytes(), sshape)
    (out / "dspark.bin.part").replace(out / "dspark.bin")
    by = {}
    for e in entries:
        by[e[1]] = by.get(e[1], 0) + e[3]
    (out / "dspark.json").write_text(json.dumps({"from": shards, "checkpoint_tensors": len(names), "tensors": entries,
                                                 "config": dspark_config(cfg)}))
    print("dspark.bin: %d checkpoint tensors -> %d entries, %.2f GB (%s)" % (
        len(names), len(entries), off / 1e9, ", ".join("%s %.2f GB" % (k, v / 1e9) for k, v in sorted(by.items()))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
