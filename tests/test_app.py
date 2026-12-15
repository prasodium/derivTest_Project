"""Headless test of the Streamlit chat UI (offline mode, no credits). Skipped if streamlit is absent."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # streamlit is optional
    AppTest = None


@unittest.skipIf(AppTest is None, "streamlit not installed")
class ChatAppTests(unittest.TestCase):
    def start(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        at.run()
        at.sidebar.radio[0].set_value("offline").run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_answers_with_citation(self):
        at = self.start()
        at.chat_input[0].set_value("Is a screenshot accepted as proof of address?").run()
        self.assertFalse(at.exception, at.exception)
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("Screenshots are not accepted", text)
        self.assertIn("`D4`", text)  # sources line
        self.assertEqual(len(at.chat_message), 2)

    def test_off_topic_falls_back(self):
        at = self.start()
        at.chat_input[0].set_value("What's the weather in Paris tomorrow?").run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("enough evidence" in w.value for w in at.warning))

    def test_history_is_kept(self):
        at = self.start()
        at.chat_input[0].set_value("Can support approve my withdrawal manually?").run()
        at.chat_input[0].set_value("What should I do if I lost access to my email?").run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.chat_message), 4)


if __name__ == "__main__":
    unittest.main()
