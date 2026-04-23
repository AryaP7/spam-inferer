import csv
import math
import os
import random

from flask import Flask, jsonify, request, send_from_directory

from classifier import NaiveBayesClassifier
from evaluate import evaluate

app = Flask(__name__, static_folder='static', static_url_path='')

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'SMSSpamCollection')

clf = NaiveBayesClassifier()
_metrics: dict = {}


def load_and_train():
    messages = []
    with open(DATA_PATH, encoding='utf-8') as f:
        for row in csv.reader(f, delimiter='\t'):
            if len(row) >= 2:
                messages.append((row[0].strip(), row[1]))

    random.seed(42)
    random.shuffle(messages)
    split = int(0.8 * len(messages))
    train_data, test_data = messages[:split], messages[split:]

    clf.train(train_data)

    global _metrics
    _metrics = evaluate(clf, test_data)
    _metrics['train_size'] = len(train_data)
    _metrics['test_size'] = len(test_data)
    _metrics['vocab_size'] = len(clf.vocab)


def confidence_pct(raw_gap: float) -> int:
    """Map raw log-score gap to a 50–99 display percentage via sigmoid."""
    return min(99, int(50 + 49 * (1 - math.exp(-raw_gap / 10))))


@app.get('/')
def index():
    return send_from_directory('static', 'index.html')


@app.post('/api/classify')
def classify():
    body = request.get_json(silent=True) or {}
    text = (body.get('message') or '').strip()
    if not text:
        return jsonify({'error': 'message is required'}), 400

    label, gap = clf.predict(text)
    words = clf.explain(text)

    return jsonify({
        'label': label,
        'confidence_pct': confidence_pct(gap),
        'raw_gap': round(gap, 4),
        'top_words': words,
    })


@app.get('/api/stats')
def stats():
    c = _metrics.get('confusion', {})
    return jsonify({
        'accuracy': round(_metrics.get('accuracy', 0) * 100, 2),
        'precision': round(_metrics.get('precision', 0) * 100, 2),
        'recall': round(_metrics.get('recall', 0) * 100, 2),
        'f1': round(_metrics.get('f1', 0) * 100, 2),
        'train_size': _metrics.get('train_size', 0),
        'test_size': _metrics.get('test_size', 0),
        'vocab_size': _metrics.get('vocab_size', 0),
        'confusion': c,
    })


if __name__ == '__main__':
    load_and_train()
    app.run(debug=False, port=5000)
