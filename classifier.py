import math
from collections import defaultdict

from tokenizer import Tokenizer


class NaiveBayesClassifier:
    def __init__(self):
        self.tokenizer = Tokenizer()
        self.spam_counts: dict[str, int] = defaultdict(int)
        self.ham_counts: dict[str, int] = defaultdict(int)
        self.spam_total = 0
        self.ham_total = 0
        self.spam_docs = 0
        self.ham_docs = 0
        self.vocab: set[str] = set()

    def train(self, messages: list[tuple[str, str]]) -> None:
        for label, text in messages:
            tokens = self.tokenizer.tokenize(text)
            self.vocab.update(tokens)
            if label == 'spam':
                self.spam_docs += 1
                for token in tokens:
                    self.spam_counts[token] += 1
                    self.spam_total += 1
            else:
                self.ham_docs += 1
                for token in tokens:
                    self.ham_counts[token] += 1
                    self.ham_total += 1

    def _log_likelihood(self, token: str, counts: dict, total: int) -> float:
        # Laplace (add-1) smoothing: avoids zero probabilities for unseen words
        return math.log((counts[token] + 1) / (total + len(self.vocab)))

    def predict(self, text: str) -> tuple[str, float]:
        tokens = self.tokenizer.tokenize(text)
        total_docs = self.spam_docs + self.ham_docs

        log_spam = math.log(self.spam_docs / total_docs)
        log_ham = math.log(self.ham_docs / total_docs)

        for token in tokens:
            log_spam += self._log_likelihood(token, self.spam_counts, self.spam_total)
            log_ham += self._log_likelihood(token, self.ham_counts, self.ham_total)

        if log_spam > log_ham:
            return 'spam', log_spam - log_ham
        return 'ham', log_ham - log_spam

    def explain(self, text: str, top_n: int = 6) -> list[dict]:
        """Return top_n tokens ranked by their contribution toward the predicted class."""
        tokens = self.tokenizer.tokenize(text)
        label, _ = self.predict(text)
        scored = []
        for token in set(tokens):
            ll_spam = self._log_likelihood(token, self.spam_counts, self.spam_total)
            ll_ham = self._log_likelihood(token, self.ham_counts, self.ham_total)
            # positive = pushes toward spam, negative = pushes toward ham
            delta = ll_spam - ll_ham
            scored.append({'word': token, 'delta': delta})
        scored.sort(key=lambda x: x['delta'] if label == 'spam' else -x['delta'], reverse=True)
        return scored[:top_n]
