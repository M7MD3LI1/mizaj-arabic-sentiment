import unittest

import pandas as pd

from mizaj.data import clean_dataframe
from mizaj.model import build_model, predict_text

POSITIVE = [
    "يوم جميل وسعيد جدا", "انا مبسوط وفرحان النهارده", "فيلم رائع وممتاز",
    "احب هذا المكان الجميل", "خبر سعيد ومفرح للجميع", "تجربه ممتازه وخدمه رائعه",
    "الجو حلو والصحبه احلى", "نجاح كبير وفرحه عظيمه",
]
NEGATIVE = [
    "يوم سيء ومتعب جدا", "انا زعلان وحزين النهارده", "فيلم ممل وسيء",
    "اكره الزحمه والحر الشديد", "خبر محزن ومؤلم للجميع", "تجربه سيئه وخدمه بطيئه",
    "الجو وحش والتعب شديد", "فشل كبير وحزن عظيم",
]


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        texts = POSITIVE + NEGATIVE
        labels = ["positive"] * len(POSITIVE) + ["negative"] * len(NEGATIVE)
        cls.model = build_model("logistic_regression")
        cls.model.fit(texts, labels)

    def test_predicts_obvious_positive(self):
        result = predict_text(self.model, "يوم سعيد وجميل، انا فرحان جدا")
        self.assertEqual(result["label"], "positive")

    def test_predicts_obvious_negative(self):
        result = predict_text(self.model, "يوم سيء ومتعب، انا حزين جدا")
        self.assertEqual(result["label"], "negative")

    def test_probabilities_sum_to_one(self):
        result = predict_text(self.model, "الجو جميل")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=3)
        self.assertEqual(set(result["probabilities"]), {"negative", "positive"})

    def test_unknown_model_kind_rejected(self):
        with self.assertRaises(ValueError):
            build_model("not-a-model")


class TestCleanDataframe(unittest.TestCase):
    def test_dedup_and_conflict_removal(self):
        frame = pd.DataFrame(
            {
                "tweet": [
                    "يوم جميل", "يوم جميل",        # exact duplicate
                    "يوم جميييل",                   # duplicate after normalization
                    "خبر عادي", "خبر عادي",         # conflicting labels
                    "!!!",                          # empty after normalization
                    "يوم سيء",
                ],
                "label": [1, 1, 1, 1, 0, 1, 0],
            }
        )
        cleaned, stats = clean_dataframe(frame)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(stats["texts_with_conflicting_labels"], 1)
        self.assertEqual(stats["duplicate_rows_removed"], 2)
        self.assertEqual(stats["rows_empty_after_normalization"], 1)
        self.assertEqual(
            stats["label_counts"], {"negative": 1, "positive": 1}
        )


if __name__ == "__main__":
    unittest.main()
