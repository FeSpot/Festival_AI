from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABELS = ["여유", "보통", "혼잡", "매우혼잡"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="커뮤니티 제보 혼잡도 모델 테스트 평가")
    parser.add_argument(
        "--model-dir",
        default="models/congestion-klue-bert-edge-v2",
    )
    parser.add_argument(
        "--test-file",
        default="data/community/festival_congestion_test.csv",
    )
    parser.add_argument("--output-dir", default="evaluation/community")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.test_file, encoding="utf-8-sig")
    texts = df["text"].astype(str).tolist()
    y_true = df["label_id"].astype(int).to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    predictions = []
    probabilities = []

    with torch.inference_mode():
        for start in range(0, len(texts), args.batch_size):
            batch_texts = texts[start : start + args.batch_size]
            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            predictions.extend(np.argmax(probs, axis=1).tolist())
            probabilities.extend(probs.tolist())

    y_pred = np.array(predictions)
    report = classification_report(
        y_true,
        y_pred,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    result_df = df.copy()
    result_df["predicted_label_id"] = y_pred
    result_df["predicted_label"] = [LABELS[i] for i in y_pred]
    result_df["confidence"] = [max(p) for p in probabilities]
    result_df["correct"] = result_df["label_id"] == result_df["predicted_label_id"]
    result_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n평가 결과 저장 위치: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
