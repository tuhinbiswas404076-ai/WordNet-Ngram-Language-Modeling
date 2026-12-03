import unittest
from unittest.mock import patch

from src.ngram_model import WordNetNGramModel


class WordNetNGramModelTests(unittest.TestCase):
    def setUp(self) -> None:
        sentences = [
            ["a", "small", "animal"],
            ["a", "small", "bird"],
            ["a", "large", "animal"],
            ["a", "large", "bird"],
            ["a", "small", "animal"],
            ["a", "large", "animal"],
            ["a", "small", "bird"],
            ["a", "large", "bird"],
            ["a", "small", "animal"],
            ["a", "large", "animal"],
        ]
        self.model = WordNetNGramModel(sentences)

    def test_bigram_laplace_distribution_sums_to_one(self) -> None:
        probability_sum = sum(
            self.model.p_bigram_laplace(word, "a") for word in self.model.vocab
        )
        self.assertAlmostEqual(probability_sum, 1.0)

    def test_interpolation_uses_notebook_weights(self) -> None:
        probability = self.model.p_interpolated("small", "<s>", "a")
        self.assertGreater(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_notebook_backoff_returns_ranked_probabilities(self) -> None:
        predictions = self.model.predict_next("a small", "Notebook count backoff")
        self.assertEqual(predictions[0][0], "animal")
        self.assertGreater(predictions[0][1], predictions[1][1])
        self.assertAlmostEqual(sum(probability for _, probability in predictions), 1.0)

    def test_nltk_prediction_does_not_run_perplexity_comparison(self) -> None:
        with patch.object(
            self.model,
            "nltk_comparison",
            side_effect=AssertionError("Prediction should not evaluate perplexity."),
        ):
            predictions = self.model.predict_next(
                "a large", "NLTK Laplace (bigram)"
            )

        self.assertEqual(len(predictions), 5)
        self.assertTrue(all(score > 0 for _, score in predictions))
        self.assertEqual(set(self.model._nltk_models or {}), {"NLTK Laplace"})

    def test_kneser_ney_prediction_matches_nltk_scores(self) -> None:
        predictions = self.model.predict_next(
            "a small", "NLTK Kneser-Ney (bigram)"
        )
        assert self.model._nltk_models is not None
        assert self.model._nltk_vocab is not None
        language_model = self.model._nltk_models["NLTK Kneser-Ney"]
        expected = sorted(
            (
                (word, language_model.score(word, ("small",)))
                for word in self.model._nltk_vocab
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:5]

        self.assertEqual(predictions, expected)

    def test_generation_rejects_nonpositive_temperature(self) -> None:
        with self.assertRaises(ValueError):
            self.model.generate("a small", temperature=0)

    def test_perplexity_rejects_empty_data(self) -> None:
        with self.assertRaises(ValueError):
            self.model.perplexity([], "unigram")


if __name__ == "__main__":
    unittest.main()
