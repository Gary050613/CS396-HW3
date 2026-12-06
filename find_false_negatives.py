"""Retrieve AI-generated texts that a detector wrongly classifies as human-written.

Rebuilds the same AI samples used in ai_detector_eval.ipynb:
  * WxWx/ChatGPT-Detector-Bias: all 443 AI essays (GPT-3, GPT-3 prompt-engineered, GPT-4-polished TOEFL)
  * Defactify clean (validation split): 50 texts from each of the 6 generators
  * Defactify noisy (test split):       50 texts from each of the 6 generators, with character-level noise
then prints the AI texts whose P(AI) is below the model's decision threshold,
most confident misses (lowest P(AI)) first.

Usage:
  python find_false_negatives.py                          # voi-380M, all sets, 10 lowest-scoring misses
  python find_false_negatives.py --dataset defactify_clean --limit 0   # every miss in that set
  python find_false_negatives.py --per-source 2           # 2 misses from each AI source
  python find_false_negatives.py --rescore                # re-run the model instead of using the cache
  python find_false_negatives.py --model "desklib DeBERTa-v3-L"
"""
import argparse
import json

import pandas as pd
from huggingface_hub import hf_hub_download

from find_false_positives import SEED, rescore, score
from detectors import DETECTORS, THRESHOLDS

N_PER_GEN = 50   # same sample size as the notebook


def load_bias_ai():
    path = hf_hub_download("WxWx/ChatGPT-Detector-Bias", "all_data.json", repo_type="dataset")
    df = pd.DataFrame(json.load(open(path)))
    df = df[df.kind == "AI-Generated"]
    return pd.DataFrame({"dataset": "detector_bias", "source": df.name.values, "text": df.text.values})


def load_defactify_ai(split, tag):
    path = hf_hub_download("Rajarshi-Roy-research/Defactify_Text_Dataset",
                           f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path)
    # Same filtering and per-generator sampling as the notebook, so the same texts come back.
    df = df[~df.Text.str.strip().str.startswith("Error")]
    df = df[df.Text.str.split().str.len() >= 50]
    df = df[df.Label_B != "Human_Story"]
    df = pd.concat(g.sample(N_PER_GEN, random_state=SEED) for _, g in df.groupby("Label_B"))
    return pd.DataFrame({"dataset": tag, "source": df.Label_B.values, "text": df.Text.values})


LOADERS = {
    "detector_bias": load_bias_ai,
    "defactify_clean": lambda: load_defactify_ai("validation", "defactify_clean"),
    "defactify_noisy": lambda: load_defactify_ai("test", "defactify_noisy"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="VoightKampff voi-380M", choices=list(DETECTORS))
    ap.add_argument("--dataset", default="all", choices=["all", *LOADERS])
    ap.add_argument("--rescore", action="store_true", help="run the model instead of reading results/scores.csv")
    ap.add_argument("--limit", type=int, default=10, help="how many misses to print (0 = all)")
    ap.add_argument("--per-source", type=int, default=0,
                    help="instead of --limit, print this many misses from each AI source")
    ap.add_argument("--chars", type=int, default=800, help="characters of each text to print (0 = all)")
    ap.add_argument("--out", default=None, help="optional CSV path for all the false negatives")
    args = ap.parse_args()

    names = list(LOADERS) if args.dataset == "all" else [args.dataset]
    ai = pd.concat([LOADERS[n]() for n in names], ignore_index=True)

    ai["P(AI)"] = rescore(ai.text, args.model) if args.rescore else score(ai.text, args.model)
    thr = THRESHOLDS[args.model]
    ai = ai.sort_values("P(AI)")
    fns = ai[ai["P(AI)"] < thr]

    print(f"{args.model}: threshold P(AI) >= {thr}")
    print(f"{len(fns)} of {len(ai)} AI texts wrongly classified as human")
    print(ai.assign(missed=ai["P(AI)"] < thr)
            .groupby(["dataset", "source"]).missed.agg(["sum", "size"])
            .rename(columns={"sum": "missed", "size": "n"}).to_string(), "\n")

    if args.per_source:
        shown = fns.groupby(["dataset", "source"], sort=False).head(args.per_source)
        shown = shown.sort_values(["dataset", "source", "P(AI)"])
        title = f"FALSE NEGATIVES (up to {args.per_source} per source, lowest P(AI) first)"
    else:
        shown = fns if args.limit == 0 else fns.head(args.limit)
        title = f"FALSE NEGATIVES ({len(shown)} of {len(fns)}, lowest P(AI) first)"

    print("=" * 100, f"\n{title}\n" + "=" * 100)
    for k, (_, r) in enumerate(shown.iterrows(), 1):
        text = r.text if args.chars == 0 else r.text[:args.chars] + ("…" if len(r.text) > args.chars else "")
        print(f"\n[{k}] {r.dataset} | {r.source} | P(AI) = {r['P(AI)']:.3f}\n{text}\n")

    if args.out:
        fns.to_csv(args.out, index=False)
        print(f"saved {len(fns)} rows to {args.out}")


if __name__ == "__main__":
    main()
