"""
Build text features for the two arms of the seq-len experiment.

The published CRBS pipeline feeds ONE pooled 2048-d Janus vector, which the
refiner turns into a K/V of sequence length 1; softmax over a length-1 axis is
identically 1.0, so the cross-attention degenerates to a constant broadcast
(their own r1q1 probe: attn_all_exactly_one=true, spatial spread 0.0).

To attribute any effect to sequence length alone, BOTH arms are re-encoded with
the same frozen encoder (bge-base-en-v1.5, 768-d):

  arm A  text_features_bge1   [1, 768]   whole 3-axis description  -> reproduces L=1
  arm B  text_features_bge3   [3, 768]   one vector per axis       -> L=3

Only the token count differs between them.
"""
import os, re, glob, argparse
import torch
from transformers import AutoTokenizer, AutoModel

DATASETS = {
    "whu_building": ["train", "val", "test"],
    "inria": ["train", "val", "test"],
    "massachusetts": ["train", "val", "test"],
}


def parse_axes(txt):
    parts = re.split(r'^\s*(\d)\.\s*', txt, flags=re.M)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        try:
            out[int(parts[i])] = parts[i + 1].strip().replace("\n", " ")
        except ValueError:
            pass
    axes = [out.get(k, "") for k in (1, 2, 3)]
    # a description missing an axis still has to yield 3 slots; reuse the whole
    # text for empty ones so arm B never receives a zero vector by accident
    whole = " ".join(x for x in axes if x) or txt.strip().replace("\n", " ")
    axes = [x if x else whole for x in axes]
    return whole, axes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/Remote/CRBS/data")
    ap.add_argument("--text_model", default="E:/Remote/RSVLM_models/bge-base-en-v1.5")
    ap.add_argument("--src_sub", default="unified_janus_texts")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.text_model)
    enc = AutoModel.from_pretrained(a.text_model).to(a.device).eval()

    @torch.no_grad()
    def embed(strs):
        b = tok(strs, padding=True, truncation=True, max_length=128,
                return_tensors="pt").to(a.device)
        h = enc(**b).last_hidden_state[:, 0]                 # CLS, bge convention
        return torch.nn.functional.normalize(h, dim=-1).cpu()

    total = 0
    for ds, splits in DATASETS.items():
        for sp in splits:
            src = f"{a.root}/{ds}/{sp}/{a.src_sub}"
            if not os.path.isdir(src):
                print(f"  skip {ds}/{sp} (no {a.src_sub})")
                continue
            d1 = f"{a.root}/{ds}/{sp}/text_features_bge1"
            d3 = f"{a.root}/{ds}/{sp}/text_features_bge3"
            os.makedirs(d1, exist_ok=True); os.makedirs(d3, exist_ok=True)
            files = sorted(glob.glob(src + "/*.txt"))
            for i, f in enumerate(files):
                stem = os.path.splitext(os.path.basename(f))[0]
                whole, axes = parse_axes(open(f, encoding="utf-8", errors="ignore").read())
                e1 = embed([whole])                          # [1, 768]
                e3 = embed(axes)                             # [3, 768]
                torch.save(e1, f"{d1}/{stem}.pt")
                torch.save(e3, f"{d3}/{stem}.pt")
                if (i + 1) % 500 == 0:
                    print(f"  {ds}/{sp} {i+1}/{len(files)}", flush=True)
            total += len(files)
            print(f"  done {ds}/{sp}: {len(files)}", flush=True)
    print("TOTAL", total)
    print("FEATS_DONE")


if __name__ == "__main__":
    main()
