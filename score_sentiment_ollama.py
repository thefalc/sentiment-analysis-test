import argparse
import re
import time
from typing import Optional

import pandas as pd
import requests
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

LABELS = ["positive", "neutral", "negative"]

def normalize_label(x: str) -> Optional[str]:
    if x is None:
        return None
    x = str(x).strip().lower()
    x = re.sub(r"[^a-z]+", "", x)
    if x in ("positive", "pos"):
        return "positive"
    if x in ("negative", "neg"):
        return "negative"
    if x in ("neutral", "neu"):
        return "neutral"
    return None


def ollama_sentiment(text: str, model: str, base_url: str, timeout_s: int = 120, retries: int = 3) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None

    prompt = (
        "Classify the sentiment of the TEXT as exactly one of: positive, neutral, negative.\n"
        "Return ONLY the single word label (no punctuation, no explanation).\n\n"
        f"TEXT: {text}"
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0},
    }

    url = f"{base_url.rstrip('/')}/api/generate"

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout_s)
            r.raise_for_status()
            raw = (r.json().get("response") or "").strip().lower()
            raw = re.sub(r"[^a-z]+", "", raw)
            return normalize_label(raw)
        except Exception as e:
            last_err = e
            time.sleep(0.5 * attempt)

    print(f"[WARN] ollama call failed after {retries} retries: {last_err}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, help="Path to CSV (no header): id,topic,label,text")
    ap.add_argument("--model", default="mistral", help="Ollama model name, e.g. mistral")
    ap.add_argument("--base-url", default="http://localhost:11434", help="Ollama base URL")
    ap.add_argument("--limit", type=int, default=0, help="Limit rows for quick test (0=all)")
    args = ap.parse_args()

    # Read: id, topic, label, text (no header)
    df = pd.read_csv(
        args.path,
        header=None,
        names=["id", "topic", "label", "text"],
        dtype=str,
        encoding="utf-8",
        engine="python",  # handles quotes well
    )

    if args.limit and args.limit > 0:
        df = df.head(args.limit)

    df["gold"] = df["label"].apply(normalize_label)
    eval_df = df[df["gold"].notna()].copy()
    if eval_df.empty:
        raise ValueError("No rows with recognizable labels (Positive/Negative/Neutral).")

    preds = []
    for t in tqdm(eval_df["text"].fillna("").tolist(), desc="Scoring with Ollama"):
        preds.append(ollama_sentiment(t, model=args.model, base_url=args.base_url))

    eval_df["pred"] = preds

    # Option A: drop unknown predictions (cleanest view of model performance when it responds correctly)
    scored = eval_df[eval_df["pred"].isin(LABELS)].copy()
    dropped = len(eval_df) - len(scored)

    y_true = scored["gold"].tolist()
    y_pred = scored["pred"].tolist()

    print("\n=== Results ===")
    print(f"Rows read:      {len(df)}")
    print(f"Rows evaluable: {len(eval_df)} (recognized gold label)")
    print(f"Rows scored:    {len(scored)} (recognized model output)")
    print(f"Rows dropped:   {dropped} (unknown/blank output)")

    acc = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy: {acc:.4f}\n")

    print("Confusion matrix (rows=gold, cols=pred):")
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=["positive", "neutral", "negative"],
        digits=4,
        zero_division=0
    ))


if __name__ == "__main__":
    main()
