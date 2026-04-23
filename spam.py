import argparse
import csv
import os
import random

from classifier import NaiveBayesClassifier
from evaluate import evaluate, print_metrics

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'SMSSpamCollection')


def load_dataset(path: str) -> list[tuple[str, str]]:
    messages = []
    with open(path, encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            if len(row) >= 2:
                messages.append((row[0].strip(), row[1]))
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(
        description='SpamSense — Naive Bayes spam classifier, built from scratch.'
    )
    parser.add_argument('message', nargs='?', help='Message text to classify')
    parser.add_argument('-v', '--verbose', action='store_true', help='Show log-score gap')
    parser.add_argument('--eval', action='store_true', help='Evaluate on held-out test split')
    args = parser.parse_args()

    if not os.path.exists(DATA_PATH):
        print(f"Dataset not found at {DATA_PATH}")
        print("Run:  python data/fetch.py")
        return

    messages = load_dataset(DATA_PATH)
    random.seed(42)
    random.shuffle(messages)
    split = int(0.8 * len(messages))
    train_data, test_data = messages[:split], messages[split:]

    clf = NaiveBayesClassifier()
    clf.train(train_data)

    if args.eval:
        metrics = evaluate(clf, test_data)
        print_metrics(metrics)
    elif args.message:
        label, confidence = clf.predict(args.message)
        print(f"Label: {label.upper()}")
        if args.verbose:
            print(f"Confidence (log-score gap): {confidence:.4f}")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
