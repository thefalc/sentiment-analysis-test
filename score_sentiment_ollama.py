import argparse
import os
import re
import time
from typing import Optional, List, Dict

import pandas as pd
import requests
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from dotenv import load_dotenv
load_dotenv()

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


# --------------------
# Ollama (local)
# --------------------
def ollama_sentiment(text: str, model: str, base_url: str, timeout_s: int = 120, retries: int = 3) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None

    prompt = (
        "Classify the sentiment of the TEXT as exactly one of: positive, neutral, negative.\n"
        "Return ONLY the single word label (no punctuation, no explanation).\n\n"
        f"TEXT: {text}"
    )

    payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}}
    url = f"{base_url.rstrip('/')}/api/generate"

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout_s)
            r.raise_for_status()
            raw = (r.json().get("response") or "").strip()
            return normalize_label(raw)
        except Exception as e:
            last_err = e
            time.sleep(0.5 * attempt)

    print(f"[WARN] ollama call failed after {retries} retries: {last_err}")
    return None


# --------------------
# OpenAI (hosted GPT)
# --------------------
def openai_sentiment(text: str, model: str) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None

    # Lazy import so the script still runs if you don't install openai
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from env

    # Responses API (recommended for new projects) :contentReference[oaicite:2]{index=2}
    resp = client.responses.create(
        model=model,
        input=(
            "Classify the sentiment of the TEXT as exactly one of: positive, neutral, negative.\n"
            "Return ONLY the single word label (no punctuation, no explanation).\n\n"
            f"TEXT: {text}"
        ),
        temperature=0.0,
        max_output_tokens=16,
    )

    # The SDK returns structured output; simplest is to grab the combined text
    out = (resp.output_text or "").strip()
    return normalize_label(out)


def score(df: pd.DataFrame, backend: str, *, ollama_model: str, ollama_base_url: str, openai_model: str) -> Dict[str, object]:
    preds = []
    texts = df["text"].fillna("").tolist()

    for t in tqdm(texts, desc=f"Scoring ({backend})"):
        if backend == "ollama":
            preds.append(ollama_sentiment(t, model=ollama_model, base_url=ollama_base_url))
        elif backend == "openai":
            preds.append(openai_sentiment(t, model=openai_model))
        else:
            raise ValueError("backend must be 'ollama' or 'openai'")

    df = df.copy()
    df["pred"] = preds

    scored = df[df["pred"].isin(LABELS)].copy()
    dropped = len(df) - len(scored)

    y_true = scored["gold"].tolist()
    y_pred = scored["pred"].tolist()

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        digits=4,
        zero_division=0,  # avoids the warning you saw
    )

    return {"acc": acc, "cm": cm, "report": report, "dropped": dropped, "n": len(scored)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, help="CSV (no header): id,topic,label,text")
    ap.add_argument("--limit", type=int, default=0, help="Limit rows for quick test (0=all)")

    ap.add_argument("--backend", choices=["ollama", "openai", "both"], default="both")

    ap.add_argument("--ollama-model", default="mistral")
    ap.add_argument("--ollama-base-url", default="http://localhost:11434")

    ap.add_argument("--openai-model", default="gpt-4o-mini")  # good for classification :contentReference[oaicite:3]{index=3}

    args = ap.parse_args()

    df = pd.read_csv(
        args.path,
        header=None,
        names=["id", "topic", "label", "text"],
        dtype=str,
        encoding="utf-8",
        engine="python",
    )

    if args.limit and args.limit > 0:
        df = df.head(args.limit)

    df["gold"] = df["label"].apply(normalize_label)
    df = df[df["gold"].notna()].copy()
    if df.empty:
        raise ValueError("No rows with recognizable labels (Positive/Negative/Neutral).")

    backends: List[str] = ["ollama", "openai"] if args.backend == "both" else [args.backend]

    results = {}
    for b in backends:
        if b == "openai" and not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set in your environment.")
        results[b] = score(
            df,
            b,
            ollama_model=args.ollama_model,
            ollama_base_url=args.ollama_base_url,
            openai_model=args.openai_model,
        )

    print("\n=== Summary ===")
    for b in backends:
        r = results[b]
        print(f"\nBackend: {b}")
        print(f"  Accuracy: {r['acc']:.4f}")
        print(f"  Scored rows: {r['n']}  Dropped (unknown output): {r['dropped']}")
        print("  Confusion matrix (rows=gold, cols=pred):")
        print(pd.DataFrame(r["cm"], index=LABELS, columns=LABELS))
        print("\n  Classification report:")
        print(r["report"])


if __name__ == "__main__":
    main()
