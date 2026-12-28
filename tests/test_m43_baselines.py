"""M4.2 and M4.3 tests: the frozen repository-QA benchmark, its grader, and the three-way
comparison (model alone, model + retrieval, NOEMA) with scripted stand-ins, which are not models."""
import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from cpu_first.core import Completion, ModelTransportError
from cpu_platform import baselines as bl
from cpu_platform import bugbench as bb
from cpu_platform import qabench as qb
from cpu_platform.repo_index import RepoIndex
from cpu_platform.retrieval import Retriever
from cpu_platform.sandbox import DevBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
QA_DIR = REPO_ROOT / "data" / "repoqa"
BUG_DIR = REPO_ROOT / "data" / "bugbench"


def dev():
    return DevBackend(acknowledge_not_isolated=True)


def quiet(*args):
    pass


class Grading(unittest.TestCase):
    def q(self, kind, *accept):
        return {"answer_type": kind, "accept": list(accept)}

    def test_reads_the_last_answer_line(self):
        for text, want in (("ANSWER: 3\nwait\nANSWER: 4", "4"), ("**ANSWER:** `_stem`", "_stem"),
                           ("answer: _stem.", "_stem"), ("ANSWER: 0.6 [a/b.py:3-4]", "0.6"),
                           ("ANSWER: NOT FOUND", None), ("The answer is 4", None), ("", None), (None, None)):
            with self.subTest(text=text):
                self.assertEqual(qb.extract_answer(text), want)

    def test_numbers(self):
        self.assertTrue(qb.is_correct("3,600", self.q("integer", "3600")))
        self.assertTrue(qb.is_correct("0.60", self.q("number", "0.6")))
        for wrong in ("3600 seconds or 60", "about 3600", "36", "nan", "inf", None):
            with self.subTest(wrong=wrong):
                self.assertFalse(qb.is_correct(wrong, self.q("integer", "3600")))
        self.assertFalse(qb.is_correct("2.5", self.q("integer", "2")))

    def test_names(self):
        q = self.q("name", "decode_text")
        for right in ("decode_text", "decode_text()", "cpu_platform.repo_index.decode_text"):
            self.assertTrue(qb.is_correct(right, q), right)
        for wrong in ("decode", "decode_text or language_of", "x_decode_text"):
            self.assertFalse(qb.is_correct(wrong, q), wrong)
        self.assertTrue(qb.is_correct("qwen3-0.6b", self.q("name", "qwen3-0.6b")))


class FrozenQuestions(unittest.TestCase):
    def test_acceptance(self):
        manifest, questions = qb.load(None, QA_DIR)
        self.assertGreaterEqual(len(questions), 50)
        self.assertFalse(set(manifest["dev"]) & set(manifest["eval"]))
        self.assertEqual(qb.assign_splits(questions, manifest["split_seed"]),
                         {"dev": manifest["dev"], "eval": manifest["eval"]})
        self.assertTrue(all(q["gold"] and q["accept"] for q in questions))

    def test_gold_lines_exist_at_the_pinned_state(self):
        commit = qb.load(None, QA_DIR)[0]["repos"]["noema"]["commit"]
        have = subprocess.run(["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
                              capture_output=True)
        if have.returncode != 0:
            self.skipTest(f"NOEMA commit {commit} not in this clone")
        self.assertEqual(qb.check(QA_DIR, REPO_ROOT), [])

    def test_changed_vendored_source_is_refused(self):
        manifest, _ = qb.load(None, QA_DIR)
        source = REPO_ROOT / manifest["repos"]["more_itertools"]["path"]
        with tempfile.TemporaryDirectory() as tmp:
            root, dest = Path(tmp) / "root", Path(tmp) / "out"
            copy = root / manifest["repos"]["more_itertools"]["path"]
            shutil.copytree(source, copy, ignore=shutil.ignore_patterns("__pycache__"))
            qb.materialize_pinned(manifest, "more_itertools", dest / "same", root)
            changed = copy / "more_itertools" / "more.py"
            changed.write_bytes(changed.read_bytes() + b"# edited\n")
            with self.assertRaisesRegex(SystemExit, "differs from the source"):
                qb.materialize_pinned(manifest, "more_itertools", dest / "changed", root)

    def test_a_changed_file_is_refused_and_freeze_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("manifest.json", "questions.jsonl"):
                (out / name).write_bytes((QA_DIR / name).read_bytes())
            with self.assertRaises(SystemExit):
                qb.freeze("0" * 40, out_dir=out)
            (out / "questions.jsonl").write_text((out / "questions.jsonl").read_text(encoding="utf-8") + "\n{}\n",
                                                 encoding="utf-8")
            with self.assertRaises(SystemExit):
                qb.load(None, out)

    def test_questions_are_not_indexed(self):
        self.assertIn("data/repoqa/", (REPO_ROOT / ".noemaignore").read_text(encoding="utf-8").splitlines())


class Script:
    """Replies in order to repository prompts; a fixed reply when it sees no repository."""
    model = "scripted stand-in (not a model)"

    def __init__(self, repository, alone="ANSWER: NOT FOUND", latency=0.01):
        self.repository, self.alone, self.latency = list(repository), alone, latency
        self.calls = []

    def chat(self, system, prompt, **kwargs):
        self.calls.append((system, prompt, kwargs))
        text = self.alone if system in (bl.ALONE_QA_PROMPT, bl.ALONE_FIX_PROMPT) else self.repository.pop(0)
        return Completion(text, self.latency, 10, 5, None)


GOOD = "It is cited [more_itertools/more.py:1-3].\nANSWER: {}"
BAD = "It is cited [more_itertools/nowhere.py:1-3].\nANSWER: {}"


class Questions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "qa.jsonl"
        manifest, questions = qb.load("dev", QA_DIR)
        self.q = next(q for q in questions if q["repo"] == "more_itertools")
        self.right = self.q["accept"][0]
        self.wrong = "999" if self.q["answer_type"] != "name" else "something_else"

    def run_one(self, model, **kwargs):
        return bl.run_qa("dev", model, self.out, clock=bl.Clock(), ids=[self.q["id"]], bench_dir=QA_DIR,
                         root=REPO_ROOT, log=quiet, **kwargs)

    def test_citation_checks_can_overrule_the_vote(self):
        model = Script([BAD.format(self.wrong), GOOD.format(self.right), BAD.format(self.wrong),
                        GOOD.format(self.right)])
        (row,) = self.run_one(model)
        self.assertEqual({a: row["arms"][a]["correct"] for a in bl.ARMS},
                         {"model_alone": False, "model_retrieval": False, "noema": True})
        self.assertTrue(row["arms"]["noema"]["citations_checked"])
        self.assertEqual(row["arms"]["noema"]["cost"], row["arms"]["model_retrieval"]["cost"])

    def test_noema_can_also_lose(self):
        # Clean citations are no proof: here the well-cited answer is the wrong one.
        model = Script([GOOD.format(self.wrong), BAD.format(self.right), BAD.format(self.right)])
        summary = bl.summarize(self.run_one(model))
        self.assertEqual(summary["paired"]["noema_minus_model_retrieval"]["difference"], -1)
        self.assertEqual(summary["citations"]["checked"]["correct"], 0)

    def test_stops_when_two_answers_agree(self):
        for reply in (GOOD, BAD):
            with self.subTest(reply=reply):
                self.out.unlink(missing_ok=True)
                (row,) = self.run_one(Script([reply.format(self.right)] * 2))
                self.assertEqual(row["arms"]["noema"]["samples"], 2)

    def test_a_second_look_is_charged_and_the_other_arm_gets_its_budget(self):
        class Slow(Script):
            def chat(self, *args, **kwargs):
                time.sleep(0.05)
                return super().chat(*args, **kwargs)

        # islice_extended is defined in the repository; the question's excerpts do not define it.
        name = {**self.q, "answer_type": "name", "accept": ["found_it"]}
        gap = "It is `islice_extended`.\nANSWER: islice_extended"
        model = Slow([gap, "ANSWER: found_it"] * 2 + [gap] * 8)
        with mock.patch.object(qb, "load", return_value=(qb.load("dev", QA_DIR)[0], [name])):
            (row,) = self.run_one(model)
        noema, plain = row["arms"]["noema"], row["arms"]["model_retrieval"]
        self.assertEqual((noema["correct"], noema["samples"], row["followed"]), (True, 2, 2))
        self.assertEqual((plain["correct"], row["single_answer"]["correct"]), (False, False))
        self.assertGreater(plain["samples"], 2)
        self.assertLessEqual(plain["cost"], noema["cost"] * 1.1)
        self.assertIn("asked again on 1 / 1 questions (2 samples); 2 sample answers",
                      bl.render(bl.summarize([row]), "t"))

    def test_rows_of_the_earlier_method_are_not_mixed_in(self):
        self.out.write_text(json.dumps({"id": self.q["id"], "cost_unit": "wall_seconds"}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "another version"):
            self.run_one(Script([]), resume=True)
        self.out.write_text(json.dumps({"id": "not asked now", "cost_unit": "wall_seconds"}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "another version"):
            self.run_one(Script([]), resume=True)

    def sample(self, model, **question):
        manifest = qb.load("dev", QA_DIR)[0]
        tmp = Path(tempfile.mkdtemp(dir=self.tmp.name))
        base = qb.materialize_pinned(manifest, "more_itertools", tmp / "repo", REPO_ROOT)
        with RepoIndex(base, tmp / "i.sqlite") as index:
            index.update()
            return bl._repo_sample(model, Retriever(index), {**self.q, **question}, 0, bl.Clock(), 512, str(base))

    def test_a_question_without_excerpts_is_a_missing_answer(self):
        row = self.sample(Script([]), question="zzqqxx?")
        self.assertEqual((row["answer"], row["draft"], row["followed"], row["gold_cited"]), (None, None, False, False))

    def test_the_first_answers_citations_are_counted(self):
        gold = self.q["gold"][0]
        cite = f"[{gold['path']}:{gold['start']}-{gold['end']}]"
        for first, second, want in ((cite, "", True), ("", cite, False)):
            with self.subTest(first=first):
                row = self.sample(Script([f"{first}\nANSWER: islice_extended", f"{second}\nANSWER: found_it"]),
                                  answer_type="name")
                self.assertEqual((row["followed"], row["answer"], row["gold_cited"]), (True, "found_it", want))

    def test_a_failed_second_look_stops_the_run(self):
        class Fails(Script):
            def chat(self, *args, **kwargs):
                if not self.repository:
                    raise ModelTransportError("refused")
                return super().chat(*args, **kwargs)

        with self.assertRaises(ModelTransportError):
            self.sample(Fails(["ANSWER: islice_extended"]), answer_type="name")

    def test_without_clean_citations_the_vote_is_returned_and_marked(self):
        (row,) = self.run_one(Script([f"ANSWER: {self.right}"] * 4))
        self.assertTrue(row["arms"]["noema"]["correct"])
        self.assertFalse(row["arms"]["noema"]["citations_checked"])

    def test_what_each_arm_is_shown(self):
        model = Script([GOOD.format(self.right)] * 2)
        self.run_one(model)
        gold_file = self.q["gold"][0]["path"]
        for system, prompt, _ in model.calls:
            self.assertIn(self.q["question"], prompt)
            self.assertNotIn(str(self.q["gold"]), prompt)
            self.assertEqual("<excerpt" in prompt, system != bl.ALONE_QA_PROMPT)
            if system == bl.ALONE_QA_PROMPT:
                self.assertNotIn(gold_file, prompt)
        seeds = [k["seed"] for s, _, k in model.calls if s != bl.ALONE_QA_PROMPT]
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_a_model_error_stops_and_resume_continues(self):
        class Down:
            model = "down"

            def chat(self, *args, **kwargs):
                raise ModelTransportError("refused")

        self.assertEqual(self.run_one(Down()), [])
        self.assertEqual(len(self.run_one(Script([GOOD.format(self.right)] * 2), resume=True)), 1)
        self.assertEqual(len(self.run_one(Script([]), resume=True)), 1)      # nothing left to ask
        with self.assertRaises(SystemExit):                                  # never overwritten silently
            self.run_one(Script([]))


class Matching(unittest.TestCase):
    def test_budget(self):
        self.assertTrue(bl.fits(0, 0, 0, 4))               # always one sample
        self.assertTrue(bl.fits(10, 1, 20, 4))
        self.assertFalse(bl.fits(10, 1, 19, 4))
        self.assertFalse(bl.fits(4, 4, 100, 4))

    def test_majority(self):
        self.assertEqual(bl.majority(["a", "b", "b", None, None, None]), "b")
        self.assertEqual(bl.majority(["a", "b"]), "a")
        self.assertIsNone(bl.majority([None, None]))

    def test_paired_interval(self):
        same = bl.paired([1, 0, 1], [1, 0, 1])
        self.assertEqual((same["difference"], same["bootstrap95"]), (0, [0, 0]))
        better = bl.paired([1] * 30 + [0] * 10, [0] * 20 + [1] * 10 + [0] * 10)
        self.assertEqual((better["difference"], better["only_first"], better["only_second"]), (0.5, 20, 0))
        self.assertTrue(0.3 < better["bootstrap95"][0] < 0.5 < better["bootstrap95"][1] < 0.7)


def bug_row(ident, repo, candidates, exact=False, seconds=100.0, **extra):
    return {"id": ident, "repo": repo, "candidates": candidates, "solved": "passed" in candidates,
            "exact_restore": exact, "model_seconds": seconds * 0.9, "total_seconds": seconds, "error": None,
            "not_caught_here": False, **extra}


class Bugs(unittest.TestCase):
    def test_replay(self):
        rows = [bug_row("a", "r", ["passed"], exact=True),
                bug_row("b", "r", ["targeted_failed", "passed"], exact=True),
                bug_row("c", "r", ["does_not_apply", "no_diff", "passed"]),
                bug_row("d", "r", ["full_failed"] * 4), bug_row("e", "r", ["error"]),
                bug_row("f", "r", [], not_caught_here=True)]
        got = {r["id"]: (r["single_answer"]["correct"], r["arms"]["model_retrieval"]["correct"],
                         r["arms"]["noema"]["correct"]) for r in bl.replay(rows)}
        self.assertEqual(got, {"a": (True, True, True), "b": (False, False, True), "c": (False, True, True),
                               "d": (False, False, False), "e": (False, False, False)})
        summary = bl.summarize(bl.replay(rows))
        self.assertEqual(summary["exact_restore"], {"model_retrieval": 1, "noema": 2, "single_answer": 1})
        self.assertIn("NOT RUN", bl.render(summary, "t"))
        self.assertIn("CPU-seconds: NOT MEASURED", bl.render(summary, "t"))

    def test_suspended_time_is_not_a_budget(self):
        rows = [bug_row("a", "r", ["passed"], seconds=100), bug_row("b", "r", ["passed"], seconds=300),
                bug_row("c", "r", ["passed"], seconds=80_000)]
        self.assertEqual(bl._budgets(rows)["c"], 300)
        self.assertEqual(bl.summarize(bl.replay(rows))["mean_cost"]["noema"], 200)

    def run_alone(self, reply, seconds=100.0):
        _, mutants = bb.load("dev", BUG_DIR)
        m = next(m for m in mutants if m["repo"] == "more_itertools")
        model = Script([], alone=reply(m))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "bugbench.jsonl"
            source.write_text(json.dumps(bug_row(m["id"], m["repo"], ["passed"], seconds=seconds)) + "\n", encoding="utf-8")
            rows = bl.run_bugs(source, model, Path(tmp) / "out.jsonl", backend_factory=dev, max_samples=2,
                               bench_dir=BUG_DIR, root=REPO_ROOT, log=quiet)
        return m, model, rows

    def test_model_alone_is_graded_by_the_tests(self):
        m, model, rows = self.run_alone(lambda m: f"```diff\n{m['reference_fix']}```")
        alone = rows[0]["arms"]["model_alone"]
        self.assertEqual((alone["correct"], alone["exact"], alone["samples"]), (True, True, 2))
        for _, prompt, _ in model.calls:                   # it sees failures, not the repository
            self.assertNotIn("<excerpt", prompt)
            self.assertNotIn(m["reference_fix"], prompt)

    def test_model_alone_without_a_patch_fails_and_respects_the_budget(self):
        _, model, rows = self.run_alone(lambda m: "I cannot see the code.", seconds=0.015)
        alone = rows[0]["arms"]["model_alone"]
        self.assertEqual((alone["correct"], alone["samples"], alone["usable"]), (False, 1, 0))

    def test_the_first_test_run_counts_towards_the_model_alone_cost(self):
        from cpu_platform import testrun
        real = testrun.run_tests

        def slow(*args, **kwargs):
            time.sleep(0.5)
            return real(*args, **kwargs)

        with mock.patch.object(testrun, "run_tests", slow):
            _, _, rows = self.run_alone(lambda m: "I cannot see the code.", seconds=0.5)
        alone = rows[0]["arms"]["model_alone"]
        self.assertEqual(alone["samples"], 1)              # nothing left of the budget for a second one
        self.assertGreaterEqual(alone["cost"], 0.5)


class CommandLine(unittest.TestCase):
    def test_eval_needs_approval(self):
        for argv in (["qa", "--split", "eval", "--out", "x"],
                     ["bugs", "--split", "eval", "--results", "r", "--out", "x"],
                     ["qa", "--split", "eval", "--out", "x", "--i-have-approval-for-eval", "--resume"]):
            err = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                bl.main(argv)
            self.assertRegex(err.getvalue(), re.compile("approval|--resume is for dev"))


if __name__ == "__main__":
    unittest.main()
