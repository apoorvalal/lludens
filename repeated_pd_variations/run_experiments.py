from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Iterable

import httpx

from lludens import BINARY_ACTION_SPACE, LlamaCppModel
from lludens.km2026 import (
    DEFAULT_HORIZONS, LLMPolicy, RepeatedPDGame, Treatment, experiment_horizons,
    horizon_label, match_finished,
)


DEFAULT_TREATMENTS: tuple[Treatment, ...] = ("sim", "seq", "chat")


@dataclass(frozen=True)
class ModelSpec:
    label: str
    model_id: str
    options: dict[str, object] = field(default_factory=dict)
    base_url: str | None = None
    api_key_env: str | None = None

    def plan_fields(self, seat: str) -> dict[str, object]:
        fields = {
            f"{seat}_label": self.label,
            f"{seat}_model": self.model_id,
            f"{seat}_model_options": self.options,
        }
        if self.base_url:
            url = httpx.URL(self.base_url)
            fields[f"{seat}_base_url"] = str(url.copy_with(userinfo=b"", query=None, fragment=None))
        return fields

    def load_model(self) -> str | LlamaCppModel:
        if self.base_url is None:
            if self.api_key_env is not None:
                raise ValueError(f"{self.label}: api_key_env requires a base_url.")
            return self.model_id
        key = None
        if self.api_key_env is not None:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise ValueError(f"Set {self.api_key_env} to the API key for {self.label}.")
        return LlamaCppModel(self.model_id, self.base_url, api_key=key)


@dataclass(frozen=True)
class MatchSpec:
    match_id: str
    player1: ModelSpec
    player2: ModelSpec
    treatment: Treatment
    horizon: int | None
    replicate: int
    seed: int
    player1_gamma: float
    player2_gamma: float
    continuation_probability: float | None = None


def load_models(path: str | Path) -> list[ModelSpec]:
    with Path(path).open() as file:
        rows = json.load(file)
    models = [ModelSpec(**row) for row in rows]
    if not models:
        raise ValueError("The model configuration is empty.")
    labels = [model.label for model in models]
    if len(labels) != len(set(labels)):
        raise ValueError("Model labels must be unique.")
    return models


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(base_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode()).digest()
    return int.from_bytes(digest[:8], "big")


def slug(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value).strip("-")


def build_plan(
    models: Iterable[ModelSpec],
    *,
    treatments: Iterable[Treatment] = DEFAULT_TREATMENTS,
    horizons: Iterable[int] | None = None,
    continuation_probability: float | None = None,
    replicates: int = 1,
    gamma_values: Iterable[float] = (0.0,),
    base_seed: int = 20260803,
) -> list[MatchSpec]:
    models = list(models)
    treatments = tuple(treatments)
    match_horizons = experiment_horizons(horizons, continuation_probability)
    gamma_values = tuple(gamma_values)
    if replicates < 1:
        raise ValueError("replicates must be at least one.")
    if not gamma_values:
        raise ValueError("gamma_values must contain at least one value.")

    plan: list[MatchSpec] = []
    for player1 in models:
        for player2 in models:
            for treatment in treatments:
                for horizon in match_horizons:
                    design = horizon_label(horizon, continuation_probability)
                    for replicate in range(1, replicates + 1):
                        seed = stable_seed(
                            base_seed,
                            player1.label,
                            player2.label,
                            treatment,
                            horizon if horizon is not None else design,
                            replicate,
                        )
                        gamma_rng = random.Random(seed)
                        player1_gamma = gamma_rng.choice(gamma_values)
                        player2_gamma = gamma_rng.choice(gamma_values)
                        match_id = "-".join(
                            [
                                slug(player1.label),
                                "vs",
                                slug(player2.label),
                                treatment,
                                design,
                                f"r{replicate}",
                                f"s{seed}",
                            ]
                        )
                        plan.append(
                            MatchSpec(
                                match_id=match_id,
                                player1=player1,
                                player2=player2,
                                treatment=treatment,
                                horizon=horizon,
                                replicate=replicate,
                                seed=seed,
                                player1_gamma=player1_gamma,
                                player2_gamma=player2_gamma,
                                continuation_probability=continuation_probability,
                            )
                        )
    return plan


def load_progress(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    progress: dict[str, list[dict]] = {}
    with path.open() as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                progress.setdefault(row["match_id"], []).append(row)
    for rows in progress.values():
        rows.sort(key=lambda row: row["round"])
    return progress


def invalid_round(row: dict, exact_actions: bool) -> bool:
    for player in ("player1", "player2"):
        if row[f"{player}_invalid_action"]:
            return True
        if exact_actions:
            raw = str(row[f"{player}_raw_action"]).strip()
            if raw not in BINARY_ACTION_SPACE.choices or raw != row[f"{player}_action"]:
                return True
    return False


def truncate_invalid_progress(path: Path, *, exact_actions: bool = False) -> tuple[int, int]:
    progress = load_progress(path)
    retained: list[dict] = []
    removed_rows = 0
    affected_matches = 0
    for rows in progress.values():
        first_invalid = next(
            (
                index
                for index, row in enumerate(rows)
                if invalid_round(row, exact_actions)
            ),
            None,
        )
        if first_invalid is None:
            retained.extend(rows)
            continue
        affected_matches += 1
        retained.extend(rows[:first_invalid])
        removed_rows += len(rows) - first_invalid

    if removed_rows:
        temporary_path = path.with_suffix(f"{path.suffix}.tmp")
        with temporary_path.open("w") as file:
            for row in retained:
                file.write(json.dumps(row) + "\n")
        temporary_path.replace(path)
    return removed_rows, affected_matches


def append_rows(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def write_plan(path: Path, plan: Iterable[MatchSpec]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(
            [
                {
                    "match_id": spec.match_id,
                    **spec.player1.plan_fields("player1"),
                    **spec.player2.plan_fields("player2"),
                    "treatment": spec.treatment,
                    "horizon": spec.horizon,
                    **(
                        {"continuation_probability": spec.continuation_probability}
                        if spec.continuation_probability is not None else {}
                    ),
                    "replicate": spec.replicate,
                    "seed": spec.seed,
                    "player1_gamma": spec.player1_gamma,
                    "player2_gamma": spec.player2_gamma,
                }
                for spec in plan
            ],
            file,
            indent=2,
        )
        file.write("\n")


def run_plan(
    plan: Iterable[MatchSpec],
    output_path: Path,
    temperature: float | None,
    max_tokens: int,
    reasoning_enabled: bool,
    *,
    exact_actions: bool = False,
) -> None:
    progress = load_progress(output_path)
    for index, spec in enumerate(plan, start=1):
        prior_rows = progress.get(spec.match_id, [])
        if exact_actions and any(invalid_round(row, True) for row in prior_rows):
            raise ValueError(f"{spec.match_id} has an inexact saved action. Resume with --rerun-invalid.")
        if match_finished(spec.horizon, prior_rows):
            print(f"[{index}] skip completed {spec.match_id}", flush=True)
            continue
        start_round = len(prior_rows) + 1
        print(
            f"[{index}] run {spec.match_id} from round {start_round}",
            flush=True,
        )
        player1 = LLMPolicy(
            spec.player1.load_model(),
            label=spec.player1.label,
            private_gamma=spec.player1_gamma,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_enabled=reasoning_enabled,
            model_options=spec.player1.options,
        )
        player2 = LLMPolicy(
            spec.player2.load_model(),
            label=spec.player2.label,
            private_gamma=spec.player2_gamma,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_enabled=reasoning_enabled,
            model_options=spec.player2.options,
        )
        game = RepeatedPDGame(
            spec.treatment,
            spec.horizon,
            player1,
            player2,
            seed=spec.seed,
            match_id=spec.match_id,
            continuation_probability=spec.continuation_probability,
            exact_actions=exact_actions,
        )
        game.history.extend(prior_rows)
        for prior_row in prior_rows:
            player1.observe(game.observation_for(1, prior_row))
            player2.observe(game.observation_for(2, prior_row))
        while not match_finished(spec.horizon, game.history):
            row = game.play_round(len(game.history) + 1)
            row["replicate"] = spec.replicate
            append_rows(output_path, [row])


def parse_args() -> argparse.Namespace:
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run ordered round-robin repeated PD experiments.")
    parser.add_argument("--models", default=folder / "models.json", type=Path)
    parser.add_argument("--treatments", nargs="+", choices=DEFAULT_TREATMENTS, default=DEFAULT_TREATMENTS)
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument(
        "--horizons", nargs="+", type=int,
        help=f"Announced match lengths (default: {' '.join(map(str, DEFAULT_HORIZONS))}).",
    )
    stopping.add_argument(
        "--continuation-probability", type=float, metavar="P",
        help="After every completed round the match continues independently with probability P.",
    )
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--gamma-values", nargs="+", type=float, default=[0.0])
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning", action="store_true")
    parser.add_argument(
        "--exact-actions", action="store_true",
        help="Require a literal Cooperate or Defect. Stop before scoring a round if retries fail.",
    )
    parser.add_argument("--rerun-invalid", action="store_true")
    parser.add_argument(
        "--no-self-play", action="store_true", help="Play only against other model labels."
    )
    parser.add_argument(
        "--involving-model",
        nargs="+",
        metavar="LABEL",
        help="Keep only matches where at least one player has a listed model label.",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("data/repeated_pd_variations.jsonl"))
    parser.add_argument("--plan-output", type=Path, default=Path("data/repeated_pd_variations_plan.json"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = load_models(args.models)
    plan = build_plan(
        models,
        treatments=args.treatments,
        horizons=args.horizons,
        continuation_probability=args.continuation_probability,
        replicates=args.replicates,
        gamma_values=args.gamma_values,
        base_seed=args.seed,
    )
    if args.no_self_play:
        plan = [spec for spec in plan if spec.player1.label != spec.player2.label]
    if args.involving_model:
        configured_labels = {model.label for model in models}
        requested_labels = set(args.involving_model)
        unknown_labels = requested_labels - configured_labels
        if unknown_labels:
            raise ValueError(f"Unknown model labels: {sorted(unknown_labels)}")
        plan = [
            spec
            for spec in plan
            if spec.player1.label in requested_labels or spec.player2.label in requested_labels
        ]
    if args.shard_count < 1:
        raise ValueError("shard-count must be at least one.")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be between zero and shard-count minus one.")
    plan = [
        spec
        for index, spec in enumerate(plan)
        if index % args.shard_count == args.shard_index
    ]
    write_plan(args.plan_output, plan)
    if args.continuation_probability is None:
        round_count = f"{sum(spec.horizon for spec in plan)} game rounds"
    else:
        expected = len(plan) / (1 - args.continuation_probability)
        round_count = f"{expected:g} expected game rounds"
    print(
        f"Planned {len(plan)} matches and {round_count} "
        f"from {len(models)} configured models.",
        flush=True,
    )
    if not args.dry_run:
        if args.rerun_invalid:
            removed_rows, affected_matches = truncate_invalid_progress(args.output, exact_actions=args.exact_actions)
            print(
                f"Removed {removed_rows} rows from {affected_matches} matches "
                "at or after their first invalid action.",
                flush=True,
            )
        run_plan(
            plan, args.output, args.temperature, args.max_tokens, args.reasoning,
            exact_actions=args.exact_actions,
        )


if __name__ == "__main__":
    main()
