import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from joke import build_workflow


class JokeWorkflowTests(unittest.TestCase):
    def test_joke_with_question_mark_passes_directly(self):
        llm = Mock()
        llm.invoke.return_value = SimpleNamespace(content="Why did the bee buzz?")

        state = build_workflow(llm).invoke({"topic": "bees"})

        self.assertEqual(state["joke"], "Why did the bee buzz?")
        self.assertNotIn("improved_joke", state)
        llm.invoke.assert_called_once()

    def test_joke_with_exclamation_mark_passes_directly(self):
        llm = Mock()
        llm.invoke.return_value = SimpleNamespace(content="A bee's knees!")

        state = build_workflow(llm).invoke({"topic": "bees"})

        self.assertEqual(state["joke"], "A bee's knees!")
        self.assertNotIn("improved_joke", state)
        llm.invoke.assert_called_once()

    def test_joke_without_punctuation_is_improved_then_polished(self):
        llm = Mock()
        llm.invoke.side_effect = [
            SimpleNamespace(content="A bee went to school"),
            SimpleNamespace(content="It wanted to improve its spelling"),
            SimpleNamespace(content="It got a real buzz from the spelling bee"),
        ]

        state = build_workflow(llm).invoke({"topic": "bees"})

        self.assertEqual(state["improved_joke"], "It wanted to improve its spelling")
        self.assertEqual(state["final_joke"], "It got a real buzz from the spelling bee")
        self.assertEqual(llm.invoke.call_count, 3)


if __name__ == "__main__":
    unittest.main()
