import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lludens import LlamaCppModel
from lludens.km2026 import (
    LLMPolicy, RepeatedPDGame, ScriptedPolicy, cooperation_summary, read_jsonl,
    run_llm_sweep, run_match, seq_second_mover_summary, write_jsonl,
)
from repeated_pd_variations.run_experiments import ModelSpec, build_plan, run_plan, truncate_invalid_progress


class RandomContinuationTests(unittest.TestCase):
    def test_exact_actions_never_score_an_ambiguous_reply_as_a_move(self):
        left = ScriptedPolicy("cooperate")
        game = RepeatedPDGame("sim", None, left, ScriptedPolicy("defect"),
                              continuation_probability=0, exact_actions=True)
        ambiguous = "Cooperate and Defect are both possible."
        with patch.object(left, "respond", return_value=ambiguous) as replies:
            with self.assertRaisesRegex(ValueError, "no exact action"):
                game.play_round(1)
            self.assertEqual(replies.call_count, 3)
        self.assertEqual(game.history, [])
        with patch.object(left, "respond", side_effect=[ambiguous, "Cooperate"]):
            row = game.play_round(1)
        self.assertEqual(row["player1_raw_action"], "Cooperate")
        self.assertEqual((row["payoff1"], row["payoff2"]), (12, 50))
        self.assertTrue(row["terminal"])

    def test_players_see_the_lottery_but_cannot_inspect_its_draw(self):
        left = ScriptedPolicy("tit_for_tat")
        right = ScriptedPolicy("grim")
        game = RepeatedPDGame("chat", None, left, right, continuation_probability=0.5, seed=0)
        with (
            patch.object(left, "respond", wraps=left.respond) as actions,
            patch.object(right, "communicate", wraps=right.communicate) as messages,
        ):
            # Seed zero continues after the first round and ends after the second.
            self.assertFalse(game.play_round(1)["terminal"])
            rows = game.run_game()
        self.assertEqual([r["round"] for r in rows], [1, 2])
        self.assertEqual([r["terminal"] for r in rows], [False, True])
        for call in [*actions.call_args_list, *messages.call_args_list]:
            request, = call.args
            self.assertIn("continues with probability 0.5", request.prompt)
            self.assertNotIn(f"round {request.round_number} of", request.prompt)
            self.assertNotIn(game.match_id, request.prompt)
            self.assertNotIn("environment", request.metadata)
            for public_round in request.metadata["history"]:
                for private in ("match_id", "horizon", "seed", "terminal", "player1_gamma", "player2_gamma"):
                    self.assertNotIn(private, public_round)
        with self.assertRaisesRegex(ValueError, "ended"):
            game.play_round(3)
        self.assertEqual(len(game.run_game()), 2)

    def test_stopping_is_independent_of_actions_and_the_protocol(self):
        for seed in range(15):
            lengths = set()
            for treatment, strategy in [("sim", "always_defect"), ("seq", "cooperate"), ("chat", "grim")]:
                rows = run_match(treatment, None, ScriptedPolicy(strategy), ScriptedPolicy(strategy),
                                 continuation_probability=0.5, seed=seed)
                self.assertTrue(all(row["horizon"] is None for row in rows))
                self.assertEqual([r["terminal"] for r in rows], [False] * (len(rows) - 1) + [True])
                lengths.add(len(rows))
            self.assertEqual(len(lengths), 1)

    def test_fixed_and_random_designs_and_summaries(self):
        model = ModelSpec("local", "local")
        default = build_plan([model], treatments=["sim"])
        self.assertEqual([spec.horizon for spec in default], [10, 20, 50])
        random_match, = build_plan([model], treatments=["sim"], continuation_probability=0)
        self.assertNotIn(random_match.match_id, {spec.match_id for spec in default})
        for probability in (-0.1, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                build_plan([model], continuation_probability=probability)
        with self.assertRaises(ValueError):
            build_plan([model], horizons=[2], continuation_probability=0.5)
        players = (ScriptedPolicy("defect"), ScriptedPolicy("cooperate"))
        fixed = run_match("seq", 2, *players)
        geometric = run_match("seq", None, *players, continuation_probability=0)
        self.assertEqual(len(geometric), 1)
        self.assertNotIn("terminal", fixed[0])
        for summarize in (cooperation_summary, seq_second_mover_summary):
            self.assertEqual(summarize(geometric)["rounds"].tolist(), [1])
            self.assertEqual(sorted(summarize(fixed + geometric)["rounds"]), [1, 2])

    def test_sweep_uses_the_round_robin_lottery_for_each_treatment(self):
        model = LlamaCppModel("local", "http://example.test")
        plan = build_plan([ModelSpec("local", "local")], continuation_probability=0.5, base_seed=42)
        with (
            patch.object(LLMPolicy, "respond", return_value="Cooperate"),
            patch.object(LLMPolicy, "communicate", return_value="I will cooperate."),
        ):
            rows = run_llm_sweep(model1=model, model2=model, continuation_probability=0.5, seed=42)
        self.assertEqual({(r["treatment"], r["seed"]) for r in rows},
                         {(spec.treatment, spec.seed) for spec in plan})
        self.assertEqual(len({r["seed"] for r in rows}), 3)

    def test_resume_replays_the_same_lottery_and_skips_a_completed_match(self):
        plan = build_plan([ModelSpec("local", "local")], treatments=["sim"],
                          continuation_probability=0.8, replicates=4)
        kwargs = dict(temperature=0, max_tokens=64, reasoning_enabled=False)

        def make_agent(model, *, label, **options):
            return ScriptedPolicy("tit_for_tat", label=label)

        with tempfile.TemporaryDirectory() as folder:
            full = Path(folder) / "full.jsonl"
            partial = Path(folder) / "partial.jsonl"
            with patch("repeated_pd_variations.run_experiments.LLMPolicy", side_effect=make_agent):
                run_plan(plan, full, **kwargs)
                rows = read_jsonl(full)
                first = next(row for row in rows if row["round"] == 1 and not row["terminal"])
                spec = next(spec for spec in plan if spec.match_id == first["match_id"])
                write_jsonl([first], partial)
                run_plan([spec], partial, **kwargs)
            expected = [row for row in rows if row["match_id"] == spec.match_id]
            self.assertEqual(read_jsonl(partial), expected)
            with patch("repeated_pd_variations.run_experiments.LLMPolicy") as factory:
                run_plan([spec], partial, **kwargs)
                factory.assert_not_called()
            # A legacy parser could accept prose mentioning both choices and mark it valid.
            expected[1]["player1_raw_action"] = "Cooperate and Defect are both possible."
            write_jsonl(expected, partial)
            with self.assertRaisesRegex(ValueError, "rerun-invalid"):
                run_plan([spec], partial, **kwargs, exact_actions=True)
            self.assertEqual(truncate_invalid_progress(partial, exact_actions=True), (len(expected) - 1, 1))
            self.assertEqual(read_jsonl(partial), [first])
