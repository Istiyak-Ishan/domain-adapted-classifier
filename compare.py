"""
Compare Zero-Shot vs Few-Shot vs Fine-Tuned DistilBERT (LoRA) on IMDB sentiment
classification.

    Zero-Shot   -> src.inference.zero_shot        (MLM cloze-prompt, no training)
    Few-Shot    -> src.inference.predict_few_shot  (LoRA adapter, 500 train examples,
                                                     saved_model_fewshot/)
    Fine-Tuned  -> src.inference.predict           (LoRA adapter, full train split,
                                                     saved_model/)

For each approach, this measures on the SAME fixed sample of the IMDB test set:
    - Accuracy, Precision, Recall, F1 (positive class)
    - Latency: avg ms/sample and throughput (samples/sec), timed per-example
      (no batching) so all three are measured the same way.

Outputs:
    reports/comparison_results.json
    reports/comparison_accuracy.png
    reports/comparison_speed.png
    reports/comparison_tradeoff.png   (accuracy vs. speed scatter)

Run from the project root (needs saved_model/ and saved_model_fewshot/ to
already exist, i.e. after train.py and few_shot.py have both been run):

    python -m src.evaluation.compare
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
from datasets import load_dataset

from src.training.save_results import save_json

NUM_SAMPLES = 500
SEED = 42


def load_eval_samples(num_samples=NUM_SAMPLES, seed=SEED):
    """Fixed, shuffled slice of the IMDB test split shared by all three methods."""
    dataset = (
        load_dataset("imdb", split="test")
        .shuffle(seed=seed)
        .select(range(num_samples))
    )
    texts = dataset["text"]
    labels = ["Positive" if label == 1 else "Negative" for label in dataset["label"]]
    return texts, labels


def evaluate_method(name, predict_fn, texts, labels):
    """
    Run predict_fn(text) -> (label_str, confidence) over every sample, timing
    each call individually so latency is measured the same way for all methods.
    """
    print(f"\nEvaluating {name} on {len(texts)} samples...")

    correct = 0
    tp = fp = fn = 0  # positive class = "Positive"
    per_sample_times = []

    for text, true_label in zip(texts, labels):
        start = time.perf_counter()
        pred_label, _ = predict_fn(text)
        per_sample_times.append(time.perf_counter() - start)

        correct += int(pred_label == true_label)
        if pred_label == "Positive" and true_label == "Positive":
            tp += 1
        elif pred_label == "Positive" and true_label == "Negative":
            fp += 1
        elif pred_label == "Negative" and true_label == "Positive":
            fn += 1

    accuracy = correct / len(texts)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    total_time = sum(per_sample_times)
    avg_ms = 1000 * total_time / len(texts)
    throughput = len(texts) / total_time

    results = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_latency_ms": avg_ms,
        "throughput_samples_per_sec": throughput,
        "total_time_sec": total_time,
        "num_samples": len(texts),
    }

    print(
        f"{name:12s} | acc={accuracy:.4f}  f1={f1:.4f}  "
        f"avg_latency={avg_ms:.2f}ms  throughput={throughput:.2f}/s"
    )

    return results


def plot_comparison(all_results):
    reports = Path("reports")
    reports.mkdir(exist_ok=True)

    methods = list(all_results.keys())
    accuracies = [all_results[m]["accuracy"] for m in methods]
    throughputs = [all_results[m]["throughput_samples_per_sec"] for m in methods]
    colors = ["#888888", "#4c72b0", "#55a868"]

    # --- Accuracy comparison ---
    plt.figure(figsize=(8, 5))
    bars = plt.bar(methods, accuracies, color=colors)
    plt.title("Accuracy: Zero-Shot vs Few-Shot vs Fine-Tuned")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(True, axis="y")
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.01, f"{acc:.3f}", ha="center")
    plt.savefig(reports / "comparison_accuracy.png")
    plt.close()

    # --- Speed comparison ---
    plt.figure(figsize=(8, 5))
    bars = plt.bar(methods, throughputs, color=colors)
    plt.title("Inference Speed: Zero-Shot vs Few-Shot vs Fine-Tuned")
    plt.ylabel("Throughput (samples/sec)")
    plt.grid(True, axis="y")
    for bar, tp in zip(bars, throughputs):
        plt.text(bar.get_x() + bar.get_width() / 2, tp + 0.01, f"{tp:.2f}", ha="center")
    plt.savefig(reports / "comparison_speed.png")
    plt.close()

    # --- Accuracy vs. speed trade-off ---
    plt.figure(figsize=(8, 5))
    for m, acc, tp, c in zip(methods, accuracies, throughputs, colors):
        plt.scatter(tp, acc, s=120, color=c, label=m)
        plt.annotate(m, (tp, acc), textcoords="offset points", xytext=(8, 5))
    plt.title("Accuracy vs. Speed Trade-off")
    plt.xlabel("Throughput (samples/sec)")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.savefig(reports / "comparison_tradeoff.png")
    plt.close()

    print("\nPlots saved inside reports/")


def main():
    texts, labels = load_eval_samples()

    # --- Zero-shot: MLM cloze-prompt, no LoRA weights, no training ---
    from src.inference.zero_shot import zero_shot_predict
    zero_shot_results = evaluate_method("Zero-Shot", zero_shot_predict, texts, labels)

    # --- Few-shot: LoRA adapter trained on 500 examples (saved_model_fewshot/) ---
    from src.inference import predict_few_shot as fewshot_module
    fewshot_results = evaluate_method("Few-Shot", fewshot_module.predict, texts, labels)

    # --- Fine-tuned: LoRA adapter trained on the full train split (saved_model/) ---
    from src.inference import predict as finetuned_module
    finetuned_results = evaluate_method("Fine-Tuned", finetuned_module.predict, texts, labels)

    all_results = {
        "Zero-Shot": zero_shot_results,
        "Few-Shot": fewshot_results,
        "Fine-Tuned": finetuned_results,
    }

    save_json(all_results, "comparison_results.json")
    plot_comparison(all_results)

    print("\n" + "=" * 60)
    print(f"{'Method':<12}{'Accuracy':>10}{'F1':>10}{'ms/sample':>12}{'samples/s':>12}")
    print("=" * 60)
    for name, r in all_results.items():
        print(
            f"{name:<12}{r['accuracy']:>10.4f}{r['f1']:>10.4f}"
            f"{r['avg_latency_ms']:>12.2f}{r['throughput_samples_per_sec']:>12.2f}"
        )


if __name__ == "__main__":
    main()