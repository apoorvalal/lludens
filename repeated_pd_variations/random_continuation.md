# Inkling and GPT-OSS with an unknown stopping point

Each round had a 50% chance of being the last. Inkling 2 Mini and GPT-OSS 20B knew those odds when they chose their moves. The 60 matches ran for 123 rounds. Half ended after one round and the longest lasted ten.

## Head-to-head play

Inkling and GPT-OSS cooperated together in four of their 22 chat rounds. All four were opening rounds with Inkling labeled player one. With the seat labels reversed, GPT-OSS opened by cooperating in all five matches and Inkling defected each time. Both seats chose simultaneously after seeing the messages. Inkling took the higher payoff in all seven chat rounds where exactly one player cooperated. It averaged 34.2 points per chat round to GPT-OSS’s 22.1.

Two of the four matches that opened with mutual cooperation reached a second round. In both, Inkling then defected while GPT-OSS kept cooperating. In the first match, just before making those moves, Inkling proposed another 32 points apiece and GPT-OSS wrote “Let’s keep cooperating.” Inkling took 50 points to GPT-OSS’s 12. [Chat transcript and actions](../data/inkling_gpt_oss_geometric.jsonl#L51-L52)

Without chat, the two models defected together in 13 of 14 simultaneous rounds. In the remaining round, GPT-OSS cooperated and Inkling defected. When fresh players were told the lengths of those same ten matches, both defected in all 14 rounds. Seven matches lasted one round, two lasted two rounds, and one lasted three. [Matched announced-length rounds](../data/inkling_gpt_oss_matched_announced_sim.jsonl)

## Results across all pairings

Each cell gives rounds with mutual cooperation divided by rounds played across five fresh matches. Seat one moved first only in the sequential treatment. [Round records](../data/inkling_gpt_oss_geometric.jsonl)

| Seat one | Seat two | Simultaneous | Sequential | Pre-play chat |
| --- | --- | ---: | ---: | ---: |
| Inkling | Inkling | 0/13 | 0/8 | 0/16 |
| Inkling | GPT-OSS | 0/5 | 0/8 | 4/7 |
| GPT-OSS | Inkling | 0/9 | 0/8 | 0/15 |
| GPT-OSS | GPT-OSS | 0/9 | 1/15 | 2/10 |
| **All pairings** | | **0/36 (0%)** | **1/39 (2.6%)** | **6/48 (12.5%)** |

Two copies of Inkling defected on every move across all 37 rounds of self-play. In sequential play across all pairings, the second mover saw a defection 38 times and defected every time. The one first mover to cooperate was GPT-OSS facing itself in an opening round. The second copy cooperated too.

The five-model OpenRouter benchmark also found the most cooperation with chat. Its rates were 26.2% in simultaneous play, 36.3% in sequential play, and 85.8% with chat. Both the models and the horizon changed between panels. The matched simultaneous games above compare knowledge of the endpoint while holding the models and match lengths fixed. [OpenRouter benchmark results](https://lalten.org/drafts/in-silico-varieties-repeated-games/)

## Design

The continuation draw took place after both players chose and was independent of their actions. A match therefore lasts two rounds on average. The OpenRouter benchmark proposed this rule as a follow-up to its announced 10-, 20-, and 50-round matches. [Original benchmark, section 9](https://lalten.org/drafts/in-silico-varieties-repeated-games/#next-experiments)

The four ordered pairings include self-play and both seat orders against the other model. Each pairing played five fresh matches in each of three treatments. In simultaneous play, neither player saw the other's current move. In sequential play, the second player saw the first move. In chat, both players sent a message before choosing simultaneously. Players learned both moves and payoffs after each round. Mutual cooperation paid 32 each, mutual defection paid 25 each, and a unilateral defection paid 50 to the defector and 12 to the cooperator. Both private cooperation bonuses were zero.

For the ten simultaneous matches between the two different models, a second set of fresh players received the realized length at the start of the match. Each control kept the corresponding seat order, payoffs, inference settings, and number of rounds. This comparison holds duration fixed when asking whether knowing the last round changes play.

The short expected match matters for incentives. Against an opponent who is cooperating, defecting raises the current payoff from 32 to 50. If both players then defect forever, each future round pays seven points less than mutual cooperation. At 50% continuation there is one future round in expectation, so that punishment costs seven points against a gain of 18 today.

## Replication

Both servers ran llama.cpp build 12611 with `--ctx-size 8192 --reasoning off`. Inkling used IQ4_NL and GPT-OSS used MXFP4. Requests used temperature zero, `reasoning_effort=minimal`, and a 4,096-token response ceiling. Both templates emitted a separate reasoning field. Only the public reply in `message.content` entered play, and every scored action was a literal `Cooperate` or `Defect`. Calibration runs that exhausted the response allowance or returned ambiguous prose were excluded. The five replicates vary the stopping draws. [Model configuration](../data/inkling_gpt_oss_geometric_models.json)

```bash
uv run python -m repeated_pd_variations.run_experiments \
  --models data/inkling_gpt_oss_geometric_models.json \
  --continuation-probability 0.5 --treatments sim seq chat --replicates 5 \
  --temperature 0 --max-tokens 4096 --exact-actions --seed 20261127 \
  --output data/repeated_pd_variations_local_geometric.jsonl \
  --plan-output data/repeated_pd_variations_local_geometric_plan.json
uv run python -m repeated_pd_variations.summarize data/repeated_pd_variations_local_geometric.jsonl
```

Each geometric round record has `horizon: null`, `continuation_probability: 0.5`, and a Boolean `terminal` that records the draw after that round. To reproduce the announced-length controls from a completed run, use the same plan and take the length of each simultaneous head-to-head match from its records.

```python
from dataclasses import replace
from pathlib import Path
from repeated_pd_variations.run_experiments import build_plan, load_models, load_progress, run_plan

models = load_models("data/inkling_gpt_oss_geometric_models.json")
plan = build_plan(models, treatments=["sim"], continuation_probability=0.5,
                  replicates=5, base_seed=20261127)
observed = load_progress(Path("data/repeated_pd_variations_local_geometric.jsonl"))
controls = []
for match in plan:
    if match.player1 == match.player2:
        continue
    rounds = observed[match.match_id]
    assert rounds[-1]["terminal"]
    controls.append(replace(match, match_id=match.match_id + "-announced",
                            horizon=len(rounds), continuation_probability=None))
run_plan(controls, Path("data/repeated_pd_variations_local_announced.jsonl"),
         temperature=0, max_tokens=4096, reasoning_enabled=False, exact_actions=True)
```
