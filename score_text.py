"""Score a text with the VoightKampff voi-380M AI-text detector and print P(AI).

The text can be passed as an argument, read from a file, or piped in:
  python score_text.py "Paste the text to check here."
  python score_text.py --file essay.txt
  cat essay.txt | python score_text.py

Output is P(AI) in [0, 1] plus the model's own interpretation, from its bands.json:
  P(AI) < 0.15          -> human
  0.15 <= P(AI) < 0.75  -> AI-edited
  P(AI) >= 0.75         -> AI-generated
and a yes/no verdict, flagged as AI when P(AI) >= 0.4256 (the `flag_min` cut,
set so that 1% of human validation texts are flagged).
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from detectors import Detector, THRESHOLDS  # noqa: E402

MODEL = "VoightKampff voi-380M"
HUMAN_MAX, GENERATED_MIN = 0.15, 0.75


def strip_code_blocks(text):
    # The model card says it was trained with fenced code blocks emptied to a bare ``` pair.
    return re.sub(r"```.*?```", "``````", text, flags=re.DOTALL)


def band(p):
    if p < HUMAN_MAX:
        return "human"
    return "AI-generated" if p >= GENERATED_MIN else "AI-edited"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="text to score (omit to use --file or stdin)")
    ap.add_argument("--file", help="read the text from this file")
    args = ap.parse_args()

    if args.text is not None:
        text = args.text
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        ap.error("give the text as an argument, with --file, or on stdin")
    if not text.strip():
        ap.error("the text is empty")

    detector = Detector(MODEL)
    p = float(detector.score([strip_code_blocks(text)])[0])
    threshold = THRESHOLDS[MODEL]
    n_tokens = len(detector.tok(text)["input_ids"])

    print(f"P(AI)   = {p:.4f}")
    print(f"band    = {band(p)}")
    print(f"verdict = {'AI' if p >= threshold else 'human'}  (flagged when P(AI) >= {threshold})")
    if n_tokens > detector.max_len:
        print(f"note: only the first {detector.max_len} of {n_tokens} tokens were scored")


if __name__ == "__main__":
    main()
