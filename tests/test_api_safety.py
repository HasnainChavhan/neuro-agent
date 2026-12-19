import io
import unittest
from src.api.safety import matches_key, read_bounded, safe_filename


class TestSafety(unittest.TestCase):
    def test_filenames(self):
        allowed = (".pdf", ".txt")
        self.assertEqual(safe_filename("../../report.PDF", allowed), ("report.PDF", ".pdf"))
        self.assertEqual(safe_filename("C:\\users\\report.txt", allowed), ("report.txt", ".txt"))
        for name in ("", "a.exe", "a\x00.txt"):
            with self.assertRaises(ValueError):
                safe_filename(name, allowed)

    def test_bounded_read(self):
        self.assertEqual(read_bounded(io.BytesIO(b"abc"), 3), b"abc")
        for data in (b"", b"abcd"):
            with self.assertRaises(ValueError):
                read_bounded(io.BytesIO(data), 3)

    def test_key(self):
        self.assertTrue(matches_key("my-key", "my-key"))
        self.assertFalse(matches_key("my-key", "wrong"))
        self.assertFalse(matches_key("my-key", None))
        self.assertFalse(matches_key("", ""))


if __name__ == "__main__":
    unittest.main()
