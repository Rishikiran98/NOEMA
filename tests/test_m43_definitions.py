"""Definition check: names an answer relies on whose definition was never shown (M4.3 follow-up).
The replies are scripted; nothing here is a model result."""
import tempfile
import unittest
from pathlib import Path

from cpu_first.core import Completion
from cpu_platform import definitions
from cpu_platform.contract import request_from_dict
from cpu_platform.qabench import extract_answer
from cpu_platform.repo_index import RepoIndex
from cpu_platform.repo_qa import RepoQA
from cpu_platform.retrieval import Retriever

FILES = {
    "app/config.py": 'DEFAULT_PRESET = "tiny-model"\nLIMITS: dict = {\n    "a": 1,\n}\nTIMEOUT = 3\n',
    "app/fit.py": ("from .config import DEFAULT_PRESET\n\n\ndef preset_fits(preset, memory):\n"
                   "    if memory is None:\n        return preset == DEFAULT_PRESET\n    return preset.size < memory\n"),
    "app/words.py": "def normalize_words(text):\n    return [_strip_plural(w) for w in text.split()]\n",
    "app/local.py": "def run():\n    hidden_local = 5\n    return hidden_local\n",
    "tests/test_fit.py": 'DEFAULT_PRESET = "fake"\nONLY_IN_TESTS = 1\n',
    "secret.env": "API_VALUE = 'x'\n",
    **{f"app/many{n}.py": f"def setup():\n    return {n}\n" for n in range(4)},
}
QUESTION = "Which preset fits when memory is None?"


class Replies:
    model = "scripted stand-in (not a model)"

    def __init__(self, *texts):
        self.texts, self.prompts, self.options = list(texts), [], []

    def chat(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        self.options.append(kwargs)
        return Completion(self.texts.pop(0), 0.5, 10, 5, None)


class Definitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name) / "repo"
        for name, text in FILES.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        with RepoIndex(root, Path(cls.tmp.name) / "i.sqlite") as index:
            index.update()
            cls.retriever = Retriever(index)       # used after the index is closed, as in the server
        cls.shown = {f"E{n}": h for n, h in enumerate(cls.retriever.search("preset_fits", k=1), 1)}

    def spans(self, name):
        return [(h.path, h.start_line, h.end_line) for h in definitions.find(name, self.retriever)]

    def ask(self, model, *, calls=2, follow=True, final=extract_answer):
        request = request_from_dict({"question": QUESTION, "task": "repo_ask", "repo": {"path": "r"},
                                     "budget": {"max_model_calls": calls}})
        return RepoQA(model, top_k=1, record_repository_state=False, follow_definitions=follow).ask(
            request, self.retriever, final_answer=final, temperature=0.7, seed=4)

    def test_finds_functions_and_module_constants(self):
        self.assertEqual(self.spans("preset_fits"), [("app/fit.py", 4, 7)])
        self.assertEqual(self.spans("LIMITS"), [("app/config.py", 2, 4)])
        self.assertEqual(self.spans("DEFAULT_PRESET"), [("app/config.py", 1, 1)])      # not the test's copy
        self.assertEqual(self.spans("ONLY_IN_TESTS"), [("tests/test_fit.py", 2, 2)])
        self.assertEqual(self.spans("hidden_local"), [])                               # a local variable
        self.assertEqual(self.spans("API_VALUE"), [])                                  # never read: a secret file
        self.assertIn("tiny-model", definitions.find("DEFAULT_PRESET", self.retriever)[0].text)

    def test_which_names_are_looked_up(self):
        reply = "`preset_fits` compares it with `DEFAULT_PRESET`, says some_other."
        self.assertEqual(definitions.names_in(reply), ["preset_fits", "DEFAULT_PRESET", "some_other"])
        self.assertEqual(definitions.names_in(reply, "config.DEFAULT_PRESET"), ["DEFAULT_PRESET"])
        self.assertEqual(definitions.names_in(reply, "256"), [])
        self.assertEqual(definitions.names_in(reply, "not a name"), [])

    def test_gaps(self):
        def missing(answer, **kw):
            return [h.symbol for h in definitions.missing(answer, self.shown, self.retriever, **kw)]
        self.assertEqual(missing("`preset_fits` uses `DEFAULT_PRESET`"), ["DEFAULT_PRESET"])   # the first is shown
        self.assertEqual(missing("", final="preset_fits"), [])
        self.assertEqual(missing("`setup`"), [])                                       # four definitions: a guess
        self.assertEqual(missing("`no_such_name`"), [])
        self.assertEqual(len(missing("`LIMITS` `TIMEOUT` `DEFAULT_PRESET`", max_names=2)), 2)

    def test_asks_again_with_the_definition(self):
        model = Replies("It is the default.\nANSWER: DEFAULT_PRESET", "It is set in [E2:1].\nANSWER: tiny-model")
        result = self.ask(model)
        self.assertEqual(extract_answer(result.answer), "tiny-model")
        self.assertNotIn("tiny-model", model.prompts[0])
        self.assertIn('DEFAULT_PRESET = "tiny-model"', model.prompts[1])
        self.assertEqual(model.options[0], model.options[1])
        self.assertEqual((result.cost.model_calls, result.cost.prompt_tokens, result.cost.model_wall_seconds), (2, 20, 1.0))
        evidence = {e.id: e for e in result.evidence}
        self.assertEqual(evidence["E2"].retrieved_by, "definition:DEFAULT_PRESET")
        self.assertIn("DEFAULT_PRESET", evidence["draft"].excerpt)
        self.assertTrue(any(c.claim == "lines 1-1 exist in app/config.py" and c.result == "verified"
                            for c in result.checked_claims))

    def test_one_call_when_there_is_no_gap_or_it_is_off_or_over_budget(self):
        for kwargs, reply in (({}, "ANSWER: preset_fits"), ({"follow": False}, "ANSWER: DEFAULT_PRESET"),
                              ({"calls": 1}, "ANSWER: DEFAULT_PRESET")):
            with self.subTest(kwargs=kwargs):
                result = self.ask(Replies(reply), **kwargs)
                self.assertEqual((result.answer, result.cost.model_calls), (reply, 1))
                self.assertEqual(any(n.item == "definition follow-up" for n in result.not_run), "calls" in kwargs)

    def test_an_empty_second_reply_keeps_the_first(self):
        result = self.ask(Replies("ANSWER: DEFAULT_PRESET", " "))
        self.assertEqual((result.answer, result.cost.model_calls), ("ANSWER: DEFAULT_PRESET", 2))

    def test_a_reply_without_a_final_answer_uses_the_names_it_mentions(self):
        model = Replies("`DEFAULT_PRESET` is not shown.\nANSWER: NOT FOUND", "ANSWER: tiny-model")
        self.assertEqual(self.ask(model).answer, "ANSWER: tiny-model")
        model = Replies("It must equal `DEFAULT_PRESET`.", "It is tiny-model.")
        self.assertEqual(self.ask(model, final=None).answer, "It is tiny-model.")


if __name__ == "__main__":
    unittest.main()
