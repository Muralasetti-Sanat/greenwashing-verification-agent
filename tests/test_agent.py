"""Tests the agent loop with a scripted model, so no API key is needed."""

import json
from types import SimpleNamespace as NS

from greenwashing.agent import verify_claim
from greenwashing.demo import demo_registry


class ScriptedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.messages = NS(create=self.create)

    def create(self, **kwargs):
        self.seen.append(list(kwargs["messages"]))
        return self.replies.pop(0)


def tool_use(name, args):
    return NS(stop_reason="tool_use",
              content=[NS(type="tool_use", id="t1", name=name, input=args)])


def final(text):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=text)])


def test_tool_result_is_sent_back_and_traced():
    client = ScriptedClient([
        tool_use("get_emissions", {"parent_name": "Northvale Power PLC"}),
        final('Answer: {"verdict": "SUPPORTED", "confidence": 0.9}')])
    result = verify_claim("claim", "Northvale Power PLC", demo_registry(),
                          client=client)
    assert result["verdict"] == "SUPPORTED"
    assert result["tool_calls"][0]["output"]["facilities"] == 24
    sent = json.loads(client.seen[1][-1]["content"][0]["content"])
    assert sent["company"] == "Northvale Power PLC"


def test_bad_json_is_reported_not_hidden():
    result = verify_claim("c", "x", demo_registry(),
                          client=ScriptedClient([final("not json")]))
    assert result["verdict"] == "PARSE_ERROR"
    assert result["evidence_tier"] == "NONE"


def test_loop_stops_after_max_turns():
    replies = [tool_use("lookup_company", {"name": "x y z"})] * 2
    result = verify_claim("c", "x", demo_registry(),
                          client=ScriptedClient(replies), max_turns=2)
    assert result["verdict"] == "MAX_TURNS"
    assert len(result["tool_calls"]) == 2
