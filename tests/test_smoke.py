import unittest

from main import get_status_message


class TestProjectSetup(unittest.TestCase):
    def test_status_message(self):
        self.assertEqual(
            get_status_message(),
            "Judy_Abbot setup OK!",
        )


if __name__ == "__main__":
    unittest.main()
