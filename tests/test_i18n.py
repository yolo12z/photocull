import unittest

from photocull.i18n import TRANSLATIONS, set_language, tr, tr_dynamic


class I18nTest(unittest.TestCase):
    def tearDown(self):
        set_language("zh_CN")

    def test_english_values_are_unique(self):
        """英文译文重复会让反向映射串标签，必须保持唯一。"""
        values = list(TRANSLATIONS.values())
        self.assertEqual(len(values), len(set(values)))

    def test_dynamic_messages_translate(self):
        set_language("en_US")
        self.assertEqual(tr_dynamic("已撤销 2 个自动命名"), "Reverted 2 auto names.")
        self.assertEqual(
            tr_dynamic("按命名记忆（相似度 ≥ 0.62）自动回填姓名"),
            "Filled names from naming memory (similarity ≥ 0.62).",
        )
        self.assertEqual(
            tr_dynamic("ArcFace 模型不存在：C:/models/w600k_mbf.onnx"),
            "ArcFace model not found: C:/models/w600k_mbf.onnx",
        )
        self.assertEqual(tr_dynamic("没有可撤销的自动命名"), "No auto-naming to undo")
        self.assertEqual(tr_dynamic("未知提示"), "未知提示")

    def test_chinese_mode_keeps_dynamic_text(self):
        set_language("zh_CN")
        self.assertEqual(tr_dynamic("已撤销 2 个自动命名"), "已撤销 2 个自动命名")
        self.assertEqual(tr("没有可撤销的自动命名"), "没有可撤销的自动命名")


if __name__ == "__main__":
    unittest.main()
