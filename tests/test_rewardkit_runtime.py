"""Verify the CLI judge retry in a real subprocess; model grading and aggregation still run through the official Reward Kit.

Also covered: an exhausted retry budget surfaces the real failure, a judge that times out reports
errored evidence the gate cannot read as a veto, the sequential individual mode, what a judge
declaration passes to its CLI, the programmatic path the retry subclass must leave untouched, and
the two ways this vendored copy may drift from the installed Reward Kit.

Example: PYTHONPATH=. .venv/bin/python3 -m unittest tests.test_rewardkit_runtime
"""
import asyncio
import difflib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from rewardkit import judges
from rewardkit.agents import AgentCLI, register_agent
from rewardkit.models import AgentJudge, Criterion, MCPServerConfig
from rewardkit.reward import Reward
from verify.grading import grm
from verify.grading import rewardkit_runtime
from verify.grading.rewardkit_runtime import _REWARD_FIELDS, arun_agent, run


class RetryFixtureCLI(AgentCLI):
    name = "rsibench-test-retry"
    cli_name = sys.executable
    script = Path("unused")

    def build_command(self, prompt, schema, allowed_tools=()):
        return [sys.executable, str(self.script)]


register_agent(RetryFixtureCLI)


class RecordingFixtureCLI(RetryFixtureCLI):
    """Records what the vendored judge path hands to a CLI backend; the grading call stays a real subprocess."""

    name = "rsibench-test-recording"
    prompts: list[str] = []
    tools: list[tuple[str, ...]] = []
    registered: list[tuple[tuple[str, ...], str | None]] = []

    def add_mcp_servers(self, servers, cwd=None):
        type(self).registered.append((tuple(server.name for server in servers), cwd))

    def build_command(self, prompt, schema, allowed_tools=()):
        type(self).prompts.append(prompt)
        type(self).tools.append(tuple(allowed_tools))
        return [sys.executable, str(self.script)]


register_agent(RecordingFixtureCLI)

_SCORE_ONE = 'import json, sys\nfrom pathlib import Path\n' \
    'with Path(__file__).with_name("calls").open("a") as f: f.write(" ".join(sys.argv[1:]) + "\\n")\n' \
    'print(json.dumps({"score": 1, "reasoning": "fixture"}))\n'


class RetryJudgeTest(unittest.TestCase):
    def test_cli_failure_and_invalid_json_share_three_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "judge.py"
            script.write_text('''from pathlib import Path
import json, sys
p = Path(__file__).with_name("count")
n = int(p.read_text()) + 1 if p.exists() else 1
p.write_text(str(n))
if n == 1: sys.exit(7)
if n == 2: print("invalid"); sys.exit(0)
print(json.dumps({"score": 1, "reasoning": "fixture"}))
''')
            rubric = root / "rubric"
            rubric.mkdir()
            (rubric / "judge.toml").write_text('[judge]\njudge="rsibench-test-retry"\n[[criterion]]\nname="valid"\ndescription="Fixture criterion"\ntype="binary"\n')
            with patch.object(RetryFixtureCLI, "script", script):
                result = run(rubric, workspace=root, output=root / "reward.json")
            self.assertEqual(list(result.values()), [1.0])
            self.assertEqual((root / "count").read_text(), "3")
            self.assertTrue((root / "reward-details.json").is_file())

    def test_exhausted_cli_reports_real_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "judge.py"
            script.write_text('from pathlib import Path\nimport sys\np=Path(__file__).with_name("calls")\nwith p.open("a") as f: f.write("x")\nprint("fixture error",file=sys.stderr)\nsys.exit(7)\n')
            with patch.object(RetryFixtureCLI, "script", script):
                with self.assertRaisesRegex(ValueError, "exited with code 7: fixture error"):
                    asyncio.run(arun_agent(AgentJudge(agent=RetryFixtureCLI.name), [Criterion(description="fixture", name="valid")]))
            self.assertEqual((root / "calls").read_text(), "xxx")

    def test_exhausted_schema_mismatch_surfaces_the_parse_error(self):
        """Three unreadable answers must raise, not fall through to the unreachable guard or score 0.0."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "judge.py"
            script.write_text('from pathlib import Path\np=Path(__file__).with_name("calls")\n'
                              'with p.open("a") as f: f.write("x")\nprint("not json at all")\n')
            with patch.object(RetryFixtureCLI, "script", script):
                with self.assertRaises(ValueError) as caught:
                    asyncio.run(arun_agent(AgentJudge(agent=RetryFixtureCLI.name),
                                           [Criterion(description="fixture", name="valid")]))
            # The parse error itself propagates; "Unreachable" would mean the loop fell out of its branches.
            self.assertNotIn("Unreachable", str(caught.exception))
            self.assertEqual((root / "calls").read_text(), "xxx")


class ProgrammaticRewardTest(unittest.TestCase):
    """The retry subclass wraps every discovered reward, so it must leave non-agent judges alone."""

    def test_a_programmatic_reward_keeps_the_upstream_path(self):
        calls: list[int] = []

        def transferable_infra_optimization():
            """Fixture criterion."""
            calls.append(1)
            return True

        reward = rewardkit_runtime.RetryingAgentReward(
            **{key: getattr(Reward(criteria=[transferable_infra_optimization], name="succ_quality"), key)
               for key in _REWARD_FIELDS})
        self.assertIsNone(reward.judge)
        scores = asyncio.run(reward.arun())
        self.assertEqual(calls, [1])
        self.assertEqual([(score.name, score.value) for score in scores],
                         [("transferable_infra_optimization", 1.0)])


class JudgeTimeoutTest(unittest.TestCase):
    """A judge that never answers must not be read as a candidate that failed the rubric."""

    def test_timeout_is_errored_evidence_the_gate_cannot_veto(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "judge.py"
            script.write_text("import time\ntime.sleep(30)\n")
            rubric = root / "rubric" / "succ_quality"
            rubric.mkdir(parents=True)
            (rubric / "judge.toml").write_text('[judge]\njudge="rsibench-test-retry"\ntimeout=1\n'
                '[[criterion]]\nname="transferable-infra-optimization"\ndescription="Fixture criterion"\ntype="binary"\n')
            with patch.object(RetryFixtureCLI, "script", script):
                dim_scores = run(rubric.parent, workspace=root, output=root / "grm-reward.json")
            # The dimension aggregates to 0.0, which is exactly what a vetoed candidate looks like.
            self.assertEqual(dim_scores, {"succ_quality": 0.0})
            details = json.loads((root / "reward-details.json").read_text())
            criterion = details["succ_quality"]["criteria"][0]
            self.assertEqual(criterion["value"], 0.0)
            self.assertIn("timed out", criterion["error"])
            # The error field is the only thing that keeps a dead judge from zeroing a real reward.
            with self.assertRaisesRegex(RuntimeError, "no valid criterion scores"):
                grm._collect_rewards(dim_scores, details)
            self.assertEqual(grm.apply_gate({"reward": 1.0, "grm_error": "judge timed out"}),
                             {"reward": 1.0, "grm_error": "judge timed out"})


class AgentModeTest(unittest.TestCase):
    """The sequential individual mode and the declarations a judge hands to its CLI."""

    def test_each_criterion_is_graded_in_its_own_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "judge.py"
            script.write_text(_SCORE_ONE)
            criteria = [Criterion(description="First fixture criterion", name="first"),
                        Criterion(description="Second fixture criterion", name="second")]
            judge = AgentJudge(agent=RetryFixtureCLI.name, mode="individual")
            with patch.object(RetryFixtureCLI, "script", script):
                scores, raw, warnings = asyncio.run(arun_agent(judge, criteria))
            self.assertEqual([score.name for score in scores], ["first", "second"])
            self.assertEqual([score.value for score in scores], [1.0, 1.0])
            # One CLI process per criterion: N concurrent agents would exhaust a small verifier container.
            self.assertEqual((root / "calls").read_text().count("\n"), 2)
            self.assertIn("--- first ---", raw)
            self.assertIn("--- second ---", raw)
            self.assertEqual(warnings, [])

    def test_declarations_reach_the_cli_invocation(self):
        for recorded in (RecordingFixtureCLI.prompts, RecordingFixtureCLI.tools, RecordingFixtureCLI.registered):
            recorded.clear()
            self.addCleanup(recorded.clear)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "judge.py"
            script.write_text(_SCORE_ONE)
            server = MCPServerConfig(name="fixture", transport="stdio", command="true", args=["--serve"],
                                     allowed_tools=["probe"])
            judge = AgentJudge(agent=RecordingFixtureCLI.name, model="fixture-model", mcp_servers=(server,),
                               atif_trajectory="/logs/agent/trajectory.json")
            with patch.object(RecordingFixtureCLI, "script", script):
                scores, _raw, _warnings = asyncio.run(arun_agent(
                    judge, [Criterion(description="Fixture criterion", name="valid")],
                    system_prompt="Judge the layer strictly.\n{criteria}"))
            self.assertEqual(scores[0].value, 1.0)
            self.assertEqual(RecordingFixtureCLI.registered, [(("fixture",), None)])
            self.assertEqual(RecordingFixtureCLI.tools, [("mcp__fixture__probe",)])
            prompt = RecordingFixtureCLI.prompts[0]
            self.assertTrue(prompt.startswith("Judge the layer strictly."))
            self.assertIn("Fixture criterion", prompt)
            self.assertIn("/logs/agent/trajectory.json", prompt)
            self.assertEqual((root / "calls").read_text().strip(), "--model fixture-model")


class RubricBoundaryTest(unittest.TestCase):
    """What run() does before and without any judge call."""

    def test_an_empty_rubric_writes_an_empty_reward_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rubric = root / "rubric"
            rubric.mkdir()
            output = root / "nested" / "grm-reward.json"
            self.assertEqual(run(rubric, workspace=root, output=output), {})
            self.assertEqual(json.loads(output.read_text()), {})
            self.assertFalse((output.parent / "reward-details.json").exists())

    def test_colliding_reward_names_fail_before_any_judge_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "judge.py"
            script.write_text(_SCORE_ONE)
            rubric = root / "rubric"
            (rubric / "succ_quality").mkdir(parents=True)
            (rubric / "succ_quality" / "judge.toml").write_text('[judge]\njudge="rsibench-test-retry"\n'
                '[[criterion]]\nname="valid"\ndescription="Fixture criterion"\ntype="binary"\n')
            (rubric / "reward.toml").write_text('[[reward]]\nname="succ_quality"\n')
            with patch.object(RetryFixtureCLI, "script", script):
                with self.assertRaisesRegex(ValueError, "collides with a dimension"):
                    run(rubric, workspace=root, output=root / "grm-reward.json")
            self.assertFalse((root / "calls").exists())


class UpstreamDriftTest(unittest.TestCase):
    """Two ways this vendored copy can silently diverge from the installed harbor-rewardkit."""

    def test_reconstruction_fields_match_the_reward_constructor(self):
        parameters = set(inspect.signature(Reward.__init__).parameters) - {"self"}
        self.assertEqual(set(_REWARD_FIELDS), parameters)
        self.assertEqual(len(_REWARD_FIELDS), len(parameters))

    def test_only_the_cli_retry_diverges_from_upstream(self):
        for name in ("arun_agent", "_arun_agent_individual"):
            self.assertEqual(inspect.getsource(getattr(judges, name)),
                             inspect.getsource(getattr(rewardkit_runtime, name)),
                             f"{name} is a byte-faithful copy and drifted from upstream")
        upstream = inspect.getsource(judges._arun_agent_call).splitlines()
        vendored = inspect.getsource(rewardkit_runtime._arun_agent_call).splitlines()
        # Every edit must sit inside the non-zero-exit branch; anything else means upstream moved on.
        branch = vendored.index("            if proc.returncode != 0:")
        tail = vendored.index("            raw_output = backend.parse_output(raw_output)")
        for tag, _start, _end, first, last in difflib.SequenceMatcher(None, upstream, vendored).get_opcodes():
            if tag != "equal":
                self.assertTrue(branch < first <= last <= tail,
                                f"divergence outside the CLI exit branch: {vendored[first:last]}")
        diff = list(difflib.unified_diff(upstream, vendored, n=0, lineterm=""))
        kept = {line.strip() for line in vendored}
        dropped = [line[1:].strip() for line in diff if line.startswith("-") and not line.startswith("---")]
        self.assertEqual([line for line in dropped if line not in kept], [],
                         "the divergence may re-indent upstream lines, not drop them")
        added = [line[1:].strip() for line in diff if line.startswith("+") and not line.startswith("+++")]
        self.assertIn("if attempt == _MAX_JUDGE_RETRIES - 1:", added)
        self.assertIn("continue", added)
        self.assertTrue(any("retrying" in line for line in added))
