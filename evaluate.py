from classifier import NaiveBayesClassifier


def evaluate(clf: NaiveBayesClassifier, messages: list[tuple[str, str]]) -> dict:
    tp = tn = fp = fn = 0
    for label, text in messages:
        pred, _ = clf.predict(text)
        if pred == 'spam' and label == 'spam':
            tp += 1
        elif pred == 'ham' and label == 'ham':
            tn += 1
        elif pred == 'spam' and label == 'ham':
            fp += 1
        else:
            fn += 1

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion': {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn},
    }


def print_metrics(metrics: dict) -> None:
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    c = metrics['confusion']
    print()
    print("Confusion Matrix:")
    print("                Predicted")
    print("                Spam   Ham")
    print(f"  Actual  Spam  {c['tp']:5d}  {c['fn']:4d}")
    print(f"  Actual   Ham  {c['fp']:5d}  {c['tn']:4d}")
