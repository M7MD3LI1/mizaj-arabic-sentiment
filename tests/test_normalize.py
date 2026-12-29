import unittest

from mizaj.normalize import normalize_text, tokenize


class TestNormalize(unittest.TestCase):
    def test_diacritics_removed(self):
        self.assertEqual(normalize_text("السَّلَامُ عَلَيْكُم"), "السلام عليكم")

    def test_tatweel_removed(self):
        self.assertEqual(normalize_text("جمـــيل"), "جميل")

    def test_alef_forms_unified(self):
        self.assertEqual(normalize_text("أحمد إبراهيم آمن"), "احمد ابراهيم امن")
        self.assertEqual(normalize_text("إلى الأبد"), "الي الابد")

    def test_ya_and_alef_maqsura(self):
        self.assertEqual(normalize_text("على الشاطئ"), "علي الشاطي")

    def test_ta_marbuta(self):
        self.assertEqual(normalize_text("مدرسة جميلة"), "مدرسه جميله")

    def test_elongation_collapsed_but_double_letter_kept(self):
        self.assertEqual(normalize_text("سعييييد جدااا"), "سعيد جدا")
        self.assertEqual(normalize_text("الله"), "الله")

    def test_urls_and_mentions_removed_hashtag_word_kept(self):
        out = normalize_text("يوم حلو #يوم_جميل @someone https://example.com/x")
        self.assertEqual(out, "يوم حلو يوم جميل")

    def test_punctuation_and_emoji_removed(self):
        self.assertEqual(normalize_text("رائع!!! 😍😍"), "رايع")  # ئ -> ي

    def test_negation_is_kept(self):
        self.assertIn("مش", tokenize("مش حلو خالص"))
        self.assertIn("لا", tokenize("لا أحب هذا"))

    def test_empty_and_none(self):
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(None), "")
        self.assertEqual(tokenize("!!!"), [])


if __name__ == "__main__":
    unittest.main()
