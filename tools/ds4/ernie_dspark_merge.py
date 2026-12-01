"""tools/ds4/ernie_dspark_merge.py - a pack of ERNIE-5.5 with Baidu's DSpark drafter: the trunk's pack (ds4.txt,
tensors.txt) plus dspark.bin / dspark.json (ernie_drafter_pack.py) in a new folder - the trunk's pack untouched.

    python3 tools/ds4/ernie_dspark_merge.py --pack <model>/maya-ds4 --dspark <dir with dspark.bin> --out <model>/maya-ds4-dspark

  * ds4.txt: the trunk's, three more compress ratios (0: window attention alone) and the dspark_* keys
  * tensors.txt: the trunk's lines, dspark.bin as one more file (relative to model_dir, as the others), the drafter's
    tensors under the engine's names - its blocks' (mtp.N.*) as packed; the shared ones moved to the block the engine
    reads them from: main_proj / main_norm the first's, the norm, the markov and confidence heads, hc_head_* the last's
  * expert-profile.bin, lt-picks.txt, vram-late.txt copied (the engine writes the profile back: the trunk's own stays
    as it is; a trunk-only profile is one the engine takes); the tokenizer linked; slots/ empty
"""
import argparse
import json
import os
import pathlib
import shutil
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--dspark", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pack, dsd, out = pathlib.Path(a.pack), pathlib.Path(a.dspark), pathlib.Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit("%s exists and is not empty" % out)
    j = json.loads((dsd / "dspark.json").read_text())
    c = j["config"]
    nb = int(c["dspark_num_blocks"])
    cfg = (pack / "ds4.txt").read_text().splitlines()
    kv = dict(l.split(" ", 1) if " " in l else (l, "") for l in cfg)
    model_dir = pathlib.Path(kv["model_dir"])
    nl = int(kv["num_hidden_layers"])
    ratios = kv["compress_ratios"].split(",")
    if len(ratios) != nl:
        sys.exit("compress_ratios: %d entries for %d layers - already merged?" % (len(ratios), nl))
    for k in ("hidden_size", "hc_mult", "head_dim", "qk_rope_head_dim", "o_groups", "o_lora_rank", "vocab_size",
              "sliding_window"):
        if str(c[k]) != kv[k]:
            sys.exit("the drafter's %s %s, the trunk's %s" % (k, c[k], kv[k]))
    if float(c["dspark_rope_theta"]) != float(kv["rope_theta"]):
        sys.exit("the drafter's rope theta %s, the trunk's window RoPE %s" % (c["dspark_rope_theta"], kv["rope_theta"]))
    new_cfg = []
    for l in cfg:
        if l.startswith("compress_ratios "):
            l = "compress_ratios " + ",".join(ratios + ["0"] * nb)
        new_cfg.append(l)
    new_cfg += ["dspark_block_size %d" % c["dspark_block_size"],
                "dspark_noise_token_id %d" % c["dspark_noise_token_id"],
                "dspark_markov_rank %d" % c["dspark_markov_rank"],
                "dspark_n_routed_experts %d" % c["dspark_n_routed_experts"],
                "dspark_num_experts_per_tok %d" % c["dspark_num_experts_per_tok"],
                "dspark_target_layer_ids " + ",".join(str(x) for x in c["dspark_target_layer_ids"])]
    lines = (pack / "tensors.txt").read_text().splitlines()
    files = [int(l.split()[1]) for l in lines if l.startswith("file ")]
    fi = max(files) + 1
    rel = os.path.relpath(dsd.resolve() / "dspark.bin", model_dir)
    if " " in rel:
        sys.exit("a path with a space: %s" % rel)
    last = "mtp.%d." % (nb - 1)
    ren = {"mtp.main_proj.weight": "mtp.0.main_proj.weight",
           "mtp.main_proj.weight_scale_inv": "mtp.0.main_proj.weight_scale_inv",
           "mtp.main_norm.weight": "mtp.0.main_norm.weight",
           "mtp.norm.weight": last + "norm.weight",
           "mtp.markov_head.embed.weight": last + "markov_head.embed.weight",
           "mtp.markov_head.head.weight": last + "markov_head.head.weight",
           "mtp.confidence_head.proj.weight": last + "confidence_head.proj.weight",
           "mtp.hc_head_fn": last + "hc_head_fn", "mtp.hc_head_scale": last + "hc_head_scale",
           "mtp.hc_head_base": last + "hc_head_base"}
    have = {l.split()[1] for l in lines if l.startswith("t ")}
    add, seen = [], set()
    for name, dt, off, nbytes, shape in j["tensors"]:
        n = ren.get(name, name)
        if not n.startswith("mtp.") or n.split(".")[1] not in [str(i) for i in range(nb)]:
            sys.exit("%s: not a block's name (%s)" % (name, n))
        if n in have or n in seen:
            sys.exit("%s: twice" % n)
        seen.add(n)
        add.append("t %s %s %d %d %d %s" % (n, dt, fi, off, nbytes, " ".join(str(x) for x in shape)))
    left = [k for k in ren.values() if k not in seen]
    if left:
        sys.exit("not in dspark.json: %s" % left)
    bin_size = (dsd / "dspark.bin").stat().st_size
    end = max(int(l.split()[4]) + int(l.split()[5]) for l in add)
    if end > bin_size:
        sys.exit("dspark.bin %d bytes, the tensors reach %d" % (bin_size, end))
    t_out = []
    at = max(i for i, l in enumerate(lines) if l.startswith("file ")) + 1
    t_out = lines[:at] + ["file %d %s" % (fi, rel)] + lines[at:] + add
    out.mkdir(parents=True, exist_ok=True)
    (out / "ds4.txt").write_text("\n".join(new_cfg) + "\n")
    (out / "tensors.txt").write_text("\n".join(t_out) + "\n")
    for f in ("expert-profile.bin", "lt-picks.txt", "vram-late.txt"):
        if (pack / f).exists():
            shutil.copy2(pack / f, out / f)
    if (pack / "tokenizer").exists():
        os.symlink((pack / "tokenizer").resolve(), out / "tokenizer")
    (out / "slots").mkdir(exist_ok=True)
    print("%s: %d trunk lines + file %d (%s) + %d drafter tensors; compress_ratios %d entries; dspark keys %s" % (
        out, len(lines), fi, rel, len(add), nl + nb, c["dspark_target_layer_ids"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
