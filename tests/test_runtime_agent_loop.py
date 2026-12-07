from email.message import Message
import json
from urllib.error import HTTPError

from omnishop.runtime.agent_loop import AgentLoop, LoopHooks
from omnishop.runtime.artifacts import VerifiedArtifact, build, save
from omnishop.runtime.checkpoint_execution import CheckpointExecution
from omnishop.runtime.execution import ExecutionLimits, TurnBudget
from omnishop.runtime.step_store import StepStore
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec
from omnishop.runtime.tool_runner import ToolAttemptRunner


class ScriptedLoopModel:
    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)
        self.requests = []
        self.usage = {"requests": 0}
        self.last_request = {}

    def decide(self, policy, messages):
        self.requests.append((policy, messages))
        self.usage["requests"] += 1
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            self.last_request = {}
            raise outcome
        self.last_request = {"prompt_tokens": 10, "completion_tokens": 5}
        return outcome


def _generic_tools():
    registry = ToolRegistry([
        ToolSpec("echo", "1.0.0", {"text": "text to echo"}, ("text",), "public", "read", True,
                 lambda args: isinstance(args, dict) and set(args) == {"text"} and isinstance(args["text"], str)),
        ToolSpec("submit_ticket", "1.0.0", {"title": "ticket title"}, ("title",), "owned_orders", "write", False,
                 lambda args: isinstance(args, dict) and set(args) == {"title"} and isinstance(args["title"], str)),
    ])
    executor = ToolExecutor(registry, {
        "echo": lambda args: {"status": "ok", "data": {"echoed": args["text"]}, "evidence_refs": ["echo:1"]},
        "submit_ticket": lambda args: {"status": "ok", "data": {"ticket": args["title"]}, "evidence_refs": ["ticket:1"]},
    })
    return registry, executor


def _empty_frame(policy="Generic agent policy."):
    return {
        "policy": policy,
        "messages": [],
        "turn": [{"role": "user", "content": "Run generic task"}],
        "available_refs": [],
        "refs": [],
        "trace": [],
        "seen": [],
        "memory": [],
        "step": 0,
    }


def test_generic_agent_loop_self_corrects_invalid_reply_contract():
    registry, executor = _generic_tools()
    model = ScriptedLoopModel(
        {"action": "tool", "name": "echo", "arguments": {"text": "ping"}},
        {"action": "reply", "status": "ok", "text": "Forgot citations"},
        {"action": "reply", "status": "ok", "text": "Fixed reply", "citations": ["echo:1"]},
    )
    limits = ExecutionLimits()
    loop = AgentLoop(model, registry, ToolAttemptRunner(executor), limits)
    model_calls, events = [], []
    reply = loop.run_steps(
        _empty_frame(),
        budget=TurnBudget(limits),
        tools=executor.discover(owner_id="u1", order_read_granted=False),
        access_provider=lambda: {"owner_id": "u1", "order_read_granted": False, "follow_read_granted": False},
        model_calls=model_calls,
        execution_events=events,
    )
    assert reply.status == "ok"
    assert reply.text == "Fixed reply"
    assert reply.citations == ["echo:1"]
    assert events[-1]["reply_only"] is True
    assert events[-1]["reply_correction_reason"] == "invalid_reply_contract"
    assert "invalid_reply_contract" in model.requests[-1][0]


def test_generic_agent_loop_retries_http_429_with_backoff_sleep():
    registry, executor = _generic_tools()
    headers = Message()
    headers["Retry-After"] = "1.5"
    rate_limit = HTTPError("https://example.invalid", 429, "Too Many Requests", headers, None)
    model = ScriptedLoopModel(
        rate_limit,
        {"action": "reply", "status": "conversation", "text": "Recovered after 429.", "citations": []},
    )
    sleeps = []
    limits = ExecutionLimits()
    loop = AgentLoop(model, registry, ToolAttemptRunner(executor), limits, sleep=sleeps.append)
    reply = loop.run_steps(
        _empty_frame(),
        budget=TurnBudget(limits),
        tools=executor.discover(owner_id="u1", order_read_granted=False),
        access_provider=lambda: {"owner_id": "u1", "order_read_granted": False, "follow_read_granted": False},
        model_calls=[],
        execution_events=[],
    )
    assert reply.status == "conversation"
    assert sleeps == [1.5]


def test_generic_agent_loop_suspends_on_confirmation_hook(tmp_path):
    registry, executor = _generic_tools()
    artifact_file = tmp_path / "artifact.json"
    doc = build(tmp_path, {
        "source": {"files": [], "config": {"fixture": True}},
        "prompt": {"files": [], "config": {"fixture": True}},
        "tools": {"files": [], "config": {name: spec.declaration() for name, spec in registry.specs.items()}},
        "model": {"files": [], "config": {"fixture": True}},
        "retrieval": {"files": [], "config": {"fixture": True}},
        "knowledge": {"files": [], "config": {"fixture": True}},
        "policy": {"files": [], "config": {"fixture": True}},
        "budget": {"files": [], "config": {"fixture": True}},
        "evaluation": {"files": [], "config": {"fixture": True}},
    })
    save(doc, artifact_file)
    artifact = VerifiedArtifact(artifact_file, root=tmp_path)
    store = StepStore(tmp_path / "steps.sqlite")
    checkpoints = CheckpointExecution(executor, store, artifact)
    limits = ExecutionLimits()
    budget = TurnBudget(limits)
    assert checkpoints.start(
        "u1",
        input_sha256="a" * 64,
        limits=limits,
        resume_binding={"order_reads": True},
        remaining=budget.remaining(),
    )

    hooks = LoopHooks(
        after_tool_call=lambda name, req, eff, res, ev: (
            {"ticket": res["data"]["ticket"]} if name == "submit_ticket" and res["status"] == "ok" else None
        ),
    )
    model = ScriptedLoopModel({"action": "tool", "name": "submit_ticket", "arguments": {"title": "Refund"}})
    loop = AgentLoop(model, registry, ToolAttemptRunner(checkpoints), limits, hooks=hooks)
    frame = _empty_frame()
    reply = loop.run_steps(
        frame,
        budget=budget,
        tools=executor.discover(owner_id="u1", order_read_granted=True),
        access_provider=lambda: {"owner_id": "u1", "order_read_granted": True, "follow_read_granted": False},
        model_calls=[],
        execution_events=[],
        checkpoints=checkpoints,
        resumable_turns=True,
        build_checkpoint_frame=lambda step: frame | {"step": step},
    )
    assert reply.status == "waiting_confirmation"
    assert reply.diagnostics == {"confirmation": {"ticket": "Refund"}}
    assert store.inspect(checkpoints.run_id, "u1")["state"] == "waiting_confirmation"
