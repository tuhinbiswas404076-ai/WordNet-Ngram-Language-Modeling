from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Iterable, Sequence

import nltk
import numpy as np
from nltk.corpus import wordnet as wn
from nltk.lm import KneserNeyInterpolated, Laplace, Vocabulary
from nltk.lm.preprocessing import padded_everygram_pipeline
from nltk.tokenize import RegexpTokenizer

TOKENIZER = RegexpTokenizer(r"[a-z]+(?:'[a-z]+)?")
RANDOM_SEED = 42
INTERPOLATION_WEIGHTS = (0.1, 0.3, 0.6)
MODEL_OPTIONS = (
    "Notebook count backoff",
    "Unigram (Laplace)",
    "Bigram (Laplace)",
    "Trigram (Laplace)",
    "Interpolated",
    "NLTK Laplace (bigram)",
    "NLTK Kneser-Ney (bigram)",
)
SPECIAL_TOKENS = {"<UNK>", "<s>", "</s>"}


def clean_and_tokenize(text: str) -> list[str]:
    return TOKENIZER.tokenize(text.lower())


def build_ngram_counts(
    sentences: Iterable[Sequence[str]], n: int
) -> Counter[tuple[str, ...]]:
    if n < 1:
        raise ValueError("N-gram order must be at least 1.")

    counts: Counter[tuple[str, ...]] = Counter()
    for sentence in sentences:
        padded = ["<s>"] * (n - 1) + list(sentence) + ["</s>"]
        for index in range(len(padded) - n + 1):
            counts[tuple(padded[index : index + n])] += 1
    return counts


def build_context_counts(
    ngram_counts: Counter[tuple[str, ...]],
) -> Counter[tuple[str, ...]]:
    contexts: Counter[tuple[str, ...]] = Counter()
    for gram, count in ngram_counts.items():
        contexts[gram[:-1]] += count
    return contexts


def load_wordnet_sentences() -> tuple[list[list[str]], int, int]:
    try:
        wn.ensure_loaded()
    except LookupError:
        if not nltk.download("wordnet", quiet=True):
            raise RuntimeError(
                "NLTK could not download the WordNet corpus. Check the app's network access."
            )
        wn.ensure_loaded()

    raw_texts: list[str] = []
    synset_count = 0
    for synset in wn.all_synsets():
        synset_count += 1
        raw_texts.append(synset.definition())
        raw_texts.extend(synset.examples())

    sentences = [
        tokens
        for text in raw_texts
        if len(tokens := clean_and_tokenize(text)) >= 3
    ]
    return sentences, synset_count, len(raw_texts)


class WordNetNGramModel:
    def __init__(
        self,
        sentences: Sequence[Sequence[str]],
        synset_count: int = 0,
        raw_text_count: int = 0,
    ) -> None:
        self.sentences = [list(sentence) for sentence in sentences if len(sentence) >= 3]
        if not self.sentences:
            raise ValueError("No WordNet sentences with at least three tokens were found.")

        shuffled = list(self.sentences)
        random.Random(RANDOM_SEED).shuffle(shuffled)
        split_at = int(0.9 * len(shuffled))
        self.train_sentences = shuffled[:split_at]
        self.test_sentences = shuffled[split_at:]
        if not self.train_sentences or not self.test_sentences:
            raise ValueError("The dataset must contain enough sentences for a 90/10 split.")

        self.synset_count = synset_count
        self.raw_text_count = raw_text_count
        self.word_freq: Counter[str] = Counter(
            word for sentence in self.train_sentences for word in sentence
        )
        self.vocab = {
            word for word, count in self.word_freq.items() if count >= 2
        } | SPECIAL_TOKENS
        self.vocab_size = len(self.vocab)
        self.train_data = [self.replace_unk(sentence) for sentence in self.train_sentences]
        self.test_data = [self.replace_unk(sentence) for sentence in self.test_sentences]

        self.unigram_counts = build_ngram_counts(self.train_data, 1)
        self.bigram_counts = build_ngram_counts(self.train_data, 2)
        self.trigram_counts = build_ngram_counts(self.train_data, 3)
        self.bigram_contexts = build_context_counts(self.bigram_counts)
        self.trigram_contexts = build_context_counts(self.trigram_counts)
        self.total_tokens = sum(self.unigram_counts.values())

        self.bigram_next: defaultdict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.trigram_next: defaultdict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        for gram, count in self.bigram_counts.items():
            self.bigram_next[gram[:-1]][gram[-1]] = count
        for gram, count in self.trigram_counts.items():
            self.trigram_next[gram[:-1]][gram[-1]] = count

        self._evaluation: dict[str, dict[str, float]] | None = None
        self._nltk_models: dict[
            str, Laplace | KneserNeyInterpolated
        ] | None = None
        self._nltk_vocab: Vocabulary | None = None
        self._nltk_training_data: list[list[str]] | None = None
        self._nltk_test_data: list[list[str]] | None = None
        self._nltk_evaluation: dict[str, float] | None = None
        self._nltk_continuation_counts: Counter[str] | None = None
        self._nltk_continuation_total = 0

    @classmethod
    def from_wordnet(cls) -> WordNetNGramModel:
        sentences, synset_count, raw_text_count = load_wordnet_sentences()
        return cls(sentences, synset_count, raw_text_count)

    def replace_unk(self, sentence: Sequence[str]) -> list[str]:
        return [word if word in self.vocab else "<UNK>" for word in sentence]

    def p_unigram(self, word: str) -> float:
        count = self.unigram_counts.get((word,), 0)
        return (count + 1) / (self.total_tokens + self.vocab_size)

    def p_bigram_laplace(self, word: str, previous: str) -> float:
        word_count = self.bigram_counts.get((previous, word), 0)
        context_count = self.bigram_contexts.get((previous,), 0)
        return (word_count + 1) / (context_count + self.vocab_size)

    def p_trigram_laplace(
        self, word: str, previous_two: str, previous_one: str
    ) -> float:
        word_count = self.trigram_counts.get((previous_two, previous_one, word), 0)
        context_count = self.trigram_contexts.get((previous_two, previous_one), 0)
        return (word_count + 1) / (context_count + self.vocab_size)

    def p_interpolated(
        self, word: str, previous_two: str, previous_one: str
    ) -> float:
        unigram_weight, bigram_weight, trigram_weight = INTERPOLATION_WEIGHTS
        unigram_probability = self.unigram_counts.get((word,), 0) / self.total_tokens
        bigram_probability = self.bigram_counts.get(
            (previous_one, word), 0
        ) / self.bigram_contexts.get((previous_one,), 1)
        trigram_probability = self.trigram_counts.get(
            (previous_two, previous_one, word), 0
        ) / self.trigram_contexts.get((previous_two, previous_one), 1)
        return (
            unigram_weight * unigram_probability
            + bigram_weight * bigram_probability
            + trigram_weight * trigram_probability
            + 1e-10
        )

    def sentence_logprob(
        self, sentence: str | Sequence[str], model: str = "trigram_laplace"
    ) -> float:
        if isinstance(sentence, str):
            tokens = self.replace_unk(clean_and_tokenize(sentence))
        else:
            tokens = list(sentence)

        padded = ["<s>", "<s>"] + tokens + ["</s>"]
        log_probability = 0.0
        for index in range(2, len(padded)):
            word = padded[index]
            previous_two, previous_one = padded[index - 2 : index]

            if model == "unigram":
                probability = self.p_unigram(word)
            elif model == "bigram_laplace":
                probability = self.p_bigram_laplace(word, previous_one)
            elif model == "trigram_laplace":
                probability = self.p_trigram_laplace(
                    word, previous_two, previous_one
                )
            elif model == "interpolated":
                probability = self.p_interpolated(
                    word, previous_two, previous_one
                )
            else:
                raise ValueError(f"Unknown language model: {model}")

            log_probability += math.log(probability if probability > 0 else 1e-10)
        return log_probability

    def perplexity(
        self, data: Sequence[Sequence[str]], model: str
    ) -> float:
        if not data:
            raise ValueError("Perplexity requires at least one sentence.")
        total_log_probability = sum(
            self.sentence_logprob(sentence, model) for sentence in data
        )
        total_words = sum(len(sentence) + 1 for sentence in data)
        return math.exp(-total_log_probability / total_words)

    def evaluate(self) -> dict[str, dict[str, float]]:
        if self._evaluation is None:
            model_names = (
                "unigram",
                "bigram_laplace",
                "trigram_laplace",
                "interpolated",
            )
            self._evaluation = {
                name: {
                    "train": self.perplexity(self.train_data[:5000], name),
                    "test": self.perplexity(self.test_data, name),
                }
                for name in model_names
            }
        return self._evaluation

    def _ensure_nltk_models(
        self, model_names: Sequence[str] = ("NLTK Laplace", "NLTK Kneser-Ney")
    ) -> None:
        if self._nltk_training_data is None:
            sub_train = self.train_sentences[:20000]
            sub_test = self.test_sentences[:1000]
            sub_frequency = Counter(
                word for sentence in sub_train for word in sentence
            )
            sub_vocab = {
                word for word, count in sub_frequency.items() if count >= 2
            }

            def to_unk(sentence: Sequence[str]) -> list[str]:
                return [
                    word if word in sub_vocab else "<UNK>" for word in sentence
                ]

            training_data = [to_unk(sentence) for sentence in sub_train]
            testing_data = [to_unk(sentence) for sentence in sub_test]
            self._nltk_training_data = training_data
            self._nltk_vocab = Vocabulary(sub_vocab | SPECIAL_TOKENS)
            self._nltk_test_data = testing_data

        model_classes: dict[str, type[Laplace] | type[KneserNeyInterpolated]] = {
            "NLTK Laplace": Laplace,
            "NLTK Kneser-Ney": KneserNeyInterpolated,
        }
        if self._nltk_models is None:
            self._nltk_models = {}
        assert self._nltk_training_data is not None
        assert self._nltk_vocab is not None
        for name in model_names:
            if name not in self._nltk_models:
                model_class = model_classes[name]
                train_ngrams, _ = padded_everygram_pipeline(
                    2, self._nltk_training_data
                )
                language_model = model_class(2, vocabulary=self._nltk_vocab)
                language_model.fit(train_ngrams, self._nltk_vocab)
                self._nltk_models[name] = language_model

    def nltk_comparison(self) -> dict[str, float]:
        self._ensure_nltk_models()
        if self._nltk_evaluation is not None:
            return dict(self._nltk_evaluation)

        assert self._nltk_models is not None
        assert self._nltk_test_data is not None
        results: dict[str, float] = {}
        for name, language_model in self._nltk_models.items():
            ngrams = []
            for sentence in self._nltk_test_data:
                padded = ["<s>"] + sentence + ["</s>"]
                ngrams.extend(nltk.ngrams(padded, 2))
            results[name] = language_model.perplexity(ngrams)
        self._nltk_evaluation = results
        return dict(results)

    def _kneser_ney_scores(
        self,
        language_model: KneserNeyInterpolated,
        context: tuple[str, ...],
        limit: int,
    ) -> dict[str, float]:
        if self._nltk_continuation_counts is None:
            continuation_counts: Counter[str] = Counter()
            for followers in language_model.counts[2].values():
                continuation_counts.update(
                    word for word, count in followers.items() if count > 0
                )
            self._nltk_continuation_counts = continuation_counts
            self._nltk_continuation_total = sum(continuation_counts.values())

        assert self._nltk_vocab is not None
        assert self._nltk_continuation_counts is not None
        if self._nltk_continuation_total <= 0:
            raise RuntimeError("The NLTK Kneser-Ney model has no bigram counts.")

        context_counts = language_model.context_counts(context)
        observed_words = set(context_counts)
        unseen_words = sorted(
            (
                word
                for word in self._nltk_vocab
                if word not in observed_words
            ),
            key=lambda word: self._nltk_continuation_counts.get(word, 0),
            reverse=True,
        )[:limit]
        candidates = observed_words.union(unseen_words)

        context_total = context_counts.N()
        if context_total:
            discount = language_model.estimator.discount
            gamma = (
                discount
                * sum(count > 0 for count in context_counts.values())
                / context_total
            )
        else:
            discount = 0.0
            gamma = 1.0

        scores: dict[str, float] = {}
        for word in self._nltk_vocab:
            if word in candidates:
                alpha = (
                    max(context_counts[word] - discount, 0.0) / context_total
                    if context_total
                    else 0.0
                )
                continuation_probability = (
                    self._nltk_continuation_counts.get(word, 0)
                    / self._nltk_continuation_total
                )
                scores[word] = alpha + gamma * continuation_probability
        return scores

    def predict_next(
        self, text: str, model_name: str, limit: int = 5
    ) -> list[tuple[str, float]]:
        if limit < 1:
            raise ValueError("The number of predictions must be at least 1.")
        if model_name not in MODEL_OPTIONS:
            raise ValueError(f"Unknown prediction model: {model_name}")

        tokens = self.replace_unk(clean_and_tokenize(text))
        previous_two = tokens[-2] if len(tokens) >= 2 else "<s>"
        previous_one = tokens[-1] if tokens else "<s>"

        if model_name == "Notebook count backoff":
            candidates = self.trigram_next.get((previous_two, previous_one))
            if not candidates:
                candidates = self.bigram_next.get((previous_one,))
            if not candidates:
                candidates = Counter(
                    {gram[0]: count for gram, count in self.unigram_counts.items()}
                )
            total = sum(candidates.values())
            scores = {
                word: count / total for word, count in candidates.items()
            } if total else {}
        elif model_name == "Unigram (Laplace)":
            scores = {word: self.p_unigram(word) for word in self.vocab}
        elif model_name == "Bigram (Laplace)":
            scores = {
                word: self.p_bigram_laplace(word, previous_one)
                for word in self.vocab
            }
        elif model_name == "Trigram (Laplace)":
            scores = {
                word: self.p_trigram_laplace(
                    word, previous_two, previous_one
                )
                for word in self.vocab
            }
        elif model_name == "Interpolated":
            scores = {
                word: self.p_interpolated(word, previous_two, previous_one)
                for word in self.vocab
            }
        else:
            nltk_name = (
                "NLTK Laplace"
                if model_name == "NLTK Laplace (bigram)"
                else "NLTK Kneser-Ney"
            )
            self._ensure_nltk_models((nltk_name,))
            assert self._nltk_models is not None
            assert self._nltk_vocab is not None
            language_model = self._nltk_models[nltk_name]
            nltk_context = self._nltk_vocab.lookup((previous_one,))
            if nltk_name == "NLTK Kneser-Ney":
                assert isinstance(language_model, KneserNeyInterpolated)
                scores = self._kneser_ney_scores(
                    language_model, nltk_context, limit
                )
            else:
                scores = {
                    word: language_model.score(word, nltk_context)
                    for word in self._nltk_vocab
                }

        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]

    def generate(
        self, seed_text: str = "", max_words: int = 15, temperature: float = 1.0
    ) -> str:
        if max_words < 0:
            raise ValueError("Maximum generated words cannot be negative.")
        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero.")

        tokens = self.replace_unk(clean_and_tokenize(seed_text))
        history = ["<s>", "<s>"] + tokens
        output = list(tokens)
        for _ in range(max_words):
            previous_two, previous_one = history[-2:]
            candidates = self.trigram_next.get((previous_two, previous_one))
            if not candidates:
                candidates = self.bigram_next.get((previous_one,))
            if not candidates:
                break

            words = list(candidates)
            probabilities = np.asarray(
                [candidates[word] ** (1.0 / temperature) for word in words],
                dtype=float,
            )
            probabilities /= probabilities.sum()
            next_word = str(np.random.choice(words, p=probabilities))
            if next_word == "</s>":
                break
            if next_word != "<UNK>":
                output.append(next_word)
            history.append(next_word)
        return " ".join(output)
