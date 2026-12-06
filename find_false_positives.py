"""Retrieve human-written texts that a detector wrongly classifies as AI-generated.

Rebuilds the same human samples used in ai_detector_eval.ipynb:
  * WxWx/ChatGPT-Detector-Bias: all 306 human essays (TOEFL, college, CS224N)
  * Defactify (clean validation split): the 300 sampled human news articles
then prints every text whose P(AI) is at or above the model's decision threshold.

Usage:
  python find_false_positives.py                      # voi-380M, cached scores
  python find_false_positives.py --rescore            # re-run the model instead of using the cache
  python find_false_positives.py --model "desklib DeBERTa-v3-L" --dataset detector_bias
  python find_false_positives.py --near 3             # also show the 3 highest-scoring texts below the threshold
"""
import argparse
import json
import os
import sys

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from detectors import DETECTORS, THRESHOLDS  # noqa: E402

SEED = 42            # same seed and sample size as the notebook
N_HUMAN = 300
SCORES_PATH = "results/scores.csv"


def load_bias_humans():
    path = hf_hub_download("WxWx/ChatGPT-Detector-Bias", "all_data.json", repo_type="dataset")
    df = pd.DataFrame(json.load(open(path)))
    df = df[df.kind == "Human-Written"]
    return pd.DataFrame({"dataset": "detector_bias", "source": df.name.values, "text": df.text.values})


def load_defactify_humans():
    path = hf_hub_download("Rajarshi-Roy-research/Defactify_Text_Dataset",
                           "data/validation-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path)
    # Same filtering and sampling as the notebook, so the same 300 articles come back.
    df = df[~df.Text.str.strip().str.startswith("Error")]
    df = df[df.Text.str.split().str.len() >= 50]
    df = df[df.Label_B == "Human_Story"].sample(N_HUMAN, random_state=SEED)
    return pd.DataFrame({"dataset": "defactify_clean", "source": "Human (news)", "text": df.Text.values})


def score(texts, model):
    if not os.path.exists(SCORES_PATH):
        raise SystemExit(f"{SCORES_PATH} not found: run the notebook first, or pass --rescore")
    cached = pd.read_csv(SCORES_PATH, usecols=["text", model]).drop_duplicates("text").set_index("text")[model]
    missing = ~texts.isin(cached.index)
    if missing.any():
        raise SystemExit(f"{missing.sum()} texts are not in {SCORES_PATH}: pass --rescore")
    return texts.map(cached).values


def rescore(texts, model):
    from detectors import Detector
    det = Detector(model)
    return det.score(texts.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="VoightKampff voi-380M", choices=list(DETECTORS))
    ap.add_argument("--dataset", default="all", choices=["all", "detector_bias", "defactify_clean"])
    ap.add_argument("--rescore", action="store_true", help="run the model instead of reading results/scores.csv")
    ap.add_argument("--near", type=int, default=0, help="also show N highest-scoring texts below the threshold")
    ap.add_argument("--chars", type=int, default=800, help="characters of each text to print (0 = all)")
    ap.add_argument("--out", default=None, help="optional CSV path for the false positives")
    args = ap.parse_args()

    loaders = {"detector_bias": load_bias_humans, "defactify_clean": load_defactify_humans}
    names = list(loaders) if args.dataset == "all" else [args.dataset]
    humans = pd.concat([loaders[n]() for n in names], ignore_index=True)

    humans["P(AI)"] = rescore(humans.text, args.model) if args.rescore else score(humans.text, args.model)
    thr = THRESHOLDS[args.model]
    humans = humans.sort_values("P(AI)", ascending=False)
    fps = humans[humans["P(AI)"] >= thr]

    print(f"{args.model}: threshold P(AI) >= {thr}")
    print(f"{len(fps)} of {len(humans)} human texts wrongly classified as AI")
    print(humans.assign(flagged=humans["P(AI)"] >= thr)
                .groupby(["dataset", "source"]).flagged.agg(["sum", "size"])
                .rename(columns={"sum": "flagged", "size": "n"}).to_string(), "\n")

    def show(rows, title):
        print("=" * 100, f"\n{title}\n" + "=" * 100)
        for k, (_, r) in enumerate(rows.iterrows(), 1):
            text = r.text if args.chars == 0 else r.text[:args.chars] + ("…" if len(r.text) > args.chars else "")
            print(f"\n[{k}] {r.dataset} | {r.source} | P(AI) = {r['P(AI)']:.3f}\n{text}\n")

    show(fps, "FALSE POSITIVES (human text classified as AI)")
    if args.near:
        show(humans[humans["P(AI)"] < thr].head(args.near), f"NEAR MISSES (top {args.near} below threshold)")
    if args.out:
        fps.to_csv(args.out, index=False)
        print(f"saved {len(fps)} rows to {args.out}")


if __name__ == "__main__":
    main()
