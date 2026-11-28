import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from lludens import LlamaCppModel, TotreLLM
from lludens.km2026 import read_jsonl
from repeated_pd_variations.run_experiments import ModelSpec, build_plan, run_plan, write_plan


class LlamaCppTests(unittest.TestCase):
    def test_match_routes_aliases_credentials_and_history_per_seat(self):
        left = ModelSpec(
            "left", "shared-id", options={"top_k": 12},
            base_url="https://left.test/prefix/v1/?token=private-query", api_key_env="LEFT_KEY",
        )
        right = ModelSpec("right", "shared-id", base_url="http://right.test:8080")
        plan = build_plan([left, right], treatments=["sim"], horizons=[2])
        match = next(spec for spec in plan if spec.player1 == left and spec.player2 == right)
        requests = []

        def reply(_transport, request):
            body = json.loads(request.content)
            requests.append((request, body))
            action = "Cooperate" if request.url.host == "left.test" else "Defect"
            return httpx.Response(
                200, json={"choices": [{"message": {"reasoning_content": "Defect", "content": action}}]}
            )

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "rounds.jsonl"
            plan_file = Path(folder) / "plan.json"
            with (
                patch.dict(os.environ, LEFT_KEY="left-only", OPENAI_API_KEY="unrelated"),
                patch.object(httpx.HTTPTransport, "handle_request", reply),
            ):
                write_plan(plan_file, [match])
                run_plan([match], output, temperature=0, max_tokens=64, reasoning_enabled=False)
            rows = read_jsonl(output)
            plan_text = plan_file.read_text()
            self.assertNotIn("left-only", plan_text)
            self.assertNotIn("private-query", plan_text)

        self.assertEqual([(r["payoff1"], r["payoff2"]) for r in rows], [(12, 50)] * 2)
        self.assertEqual(len(requests), 4)
        for index, (request, body) in enumerate(requests):
            left_seat = index % 2 == 0
            path = "/prefix/v1/chat/completions" if left_seat else "/v1/chat/completions"
            self.assertEqual(request.url.path, path)
            self.assertEqual(request.url.params.get("token"), "private-query" if left_seat else None)
            auth = "Bearer left-only" if left_seat else None
            self.assertEqual(request.headers.get("Authorization"), auth)
            self.assertEqual(body["model"], "shared-id")
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(body["max_tokens"], 64)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body.get("top_k"), 12 if left_seat else None)
            messages = body["messages"]
            self.assertEqual(messages[0]["role"], "system")
            if index < 2:
                self.assertEqual(len(messages), 2)
                self.assertNotIn("Round 1 completed.", messages[-1]["content"])
            else:
                self.assertEqual(messages[2]["role"], "assistant")
                self.assertEqual(messages[2]["content"], "Cooperate" if left_seat else "Defect")
                self.assertIn("Round 1 completed.", messages[-1]["content"])

    def test_failed_request_keeps_the_observation_for_retry(self):
        url = "https://example.test/prefix/v1/chat/completions"
        agent = TotreLLM(LlamaCppModel("alias", url))
        agent.observe("The other player cooperated.")
        request = httpx.Request("POST", url)
        replies = [
            httpx.Response(503, request=request),
            httpx.Response(200, request=request, json={"choices": [{"message": {"content": "Cooperate"}}]}),
        ]
        with patch("lludens.llama_cpp.httpx.post", side_effect=replies) as post:
            with self.assertRaises(httpx.HTTPStatusError):
                agent.interact("Your move?")
            self.assertEqual(agent.interact("Your move?"), "Cooperate")
        first, second = post.call_args_list
        self.assertEqual(first, second)
        self.assertEqual(first.args, (url,))
        self.assertIn("The other player cooperated.", first.kwargs["json"]["messages"][-1]["content"])
        self.assertEqual(len(agent.get_history()), 1)

    def test_missing_endpoint_key_and_registered_model_lookup(self):
        protected = ModelSpec("local", "alias", base_url="http://example.test", api_key_env="MISSING_KEY")
        with patch.dict(os.environ, clear=True):
            with self.assertRaisesRegex(ValueError, "MISSING_KEY"):
                protected.load_model()
        with patch("lludens.agent.llm.get_model") as lookup:
            agent = TotreLLM(ModelSpec("hosted", "plugin/model").load_model())
        lookup.assert_called_once_with("plugin/model")
        self.assertEqual(agent.label, "plugin/model")
