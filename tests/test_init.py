import unittest

import src.transformer


class TestTransformerPackage(unittest.TestCase):
    def test_package_import_exposes_documentation(self):
        self.assertIsNotNone(src.transformer.__doc__)
        self.assertIn("Transformer components", src.transformer.__doc__)


if __name__ == "__main__":
    unittest.main()
