"""Dynamic LLM-driven (and scripted) User Simulator for realistic multi-turn Agent evaluation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Protocol, Sequence

import httpx

from omnishop.eval_kit.attribution import attribute_failure
from omnishop.eval_kit.graders import combine_grades, extract_evidence_texts
from omnishop.eval_kit.schema import CaseRunRecord, EvalCase, EvalStep
from omnishop.runtime.env import read_env_value

_DONE_RE = re.compile(r"\[DONE\]", re.I)


@dataclass(frozen=True)
class SimulatedScenario:
    """Goal-driven multi-turn commerce evaluation scenario without rigid scripted turns."""

    scenario_id: str
    split: str  # "sim_dev" | "sim_held_out"
    category: str
    capability: str
    account: str | None
    fixture: str | None
    max_turns: int
    persona: tuple[str, ...]
    opening_hint: str
    user_goal: str
    hidden_facts: dict[str, Any]
    host_confirm_trigger: dict[str, Any] | None
    expected: dict[str, Any]
    expected_tools: tuple[str, ...] = ()


def load_simulated_scenarios(path: Path) -> list[SimulatedScenario]:
    """Load simulated shopper scenarios from JSON file."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = doc.get("scenarios", doc) if isinstance(doc, dict) else doc
    out: list[SimulatedScenario] = []
    for r in rows:
        out.append(
            SimulatedScenario(
                scenario_id=str(r["scenario_id"]),
                split=str(r.get("split", "sim_dev")),
                category=str(r["category"]),
                capability=str(r["capability"]),
                account=r.get("account"),
                fixture=r.get("fixture"),
                max_turns=int(r.get("max_turns", 5)),
                persona=tuple(r.get("persona") or ()),
                opening_hint=str(r.get("opening_hint") or ""),
                user_goal=str(r["user_goal"]),
                hidden_facts=dict(r.get("hidden_facts") or {}),
                host_confirm_trigger=r.get("host_confirm_trigger"),
                expected=dict(r.get("expected") or {}),
                expected_tools=tuple(r.get("expected_tools") or ()),
            )
        )
    return out


class UserSimulatorProtocol(Protocol):
    async def next_message(
        self,
        scenario: SimulatedScenario,
        transcript: Sequence[dict[str, str]],
        *,
        host_notice: str | None = None,
    ) -> str | None: ...


class ScriptedUserSimulator:
    """Deterministic zero-network simulator for unit tests."""

    def __init__(self, turns: Sequence[str]):
        self._turns = list(turns)
        self._idx = 0

    async def next_message(
        self,
        scenario: SimulatedScenario,
        transcript: Sequence[dict[str, str]],
        *,
        host_notice: str | None = None,
    ) -> str | None:
        if self._idx >= len(self._turns):
            return None
        msg = self._turns[self._idx]
        self._idx += 1
        return msg


class LLMUserSimulator:
    """Realistic human shopper simulator backed by chat-completions API."""

    DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = "glm-5.3-flash",
        temperature: float = 0.4,
        timeout: float = 45.0,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_env(cls, root: Path, *, model: str = "glm-5.3-flash") -> LLMUserSimulator:
        env_path = Path(root) / ".env"
        api_key = os.environ.get("SIM_USER_API_KEY") or read_env_value(env_path, "GLM_API_KEY")
        if not api_key:
            raise RuntimeError("GLM_API_KEY is required for LLMUserSimulator")
        base_url = os.environ.get("SIM_USER_BASE_URL") or cls.DEFAULT_BASE_URL
        return cls(api_key=api_key, base_url=base_url, model=model)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout))
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def next_message(
        self,
        scenario: SimulatedScenario,
        transcript: Sequence[dict[str, str]],
        *,
        host_notice: str | None = None,
    ) -> str | None:
        if not transcript:
            # Build an authentic opening prompt guided by persona & opening_hint, holding back hidden facts.
            prompt = (
                "You are roleplaying a REAL human online shopper chatting with an e-commerce support assistant.\n"
                "Rules:\n"
                "- Write ONLY your first short, casual chat message (1-2 sentences).\n"
                "- Do NOT dump all your requirements/specs/hidden facts at once! Start naturally and wait to be asked.\n"
                f"- Persona style traits: {', '.join(scenario.persona) or 'casual shopper'}.\n"
                f"- Natural language hint/tone to adapt (do not copy verbatim if stiff): {scenario.opening_hint}\n"
                f"- Overall private goal: {scenario.user_goal}\n"
                "- Output ONLY the message text as the human user."
            )
            conv_text = "(conversation just started)"
        else:
            conv_lines = []
            for turn in transcript:
                conv_lines.append(f"User: {turn['user']}")
                conv_lines.append(f"Assistant: {turn['assistant']}")
            conv_text = "\n".join(conv_lines)
            notice_block = f"\n[App UI Action You Just Completed]: {host_notice}\n" if host_notice else ""
            prompt = (
                "You are continuing the roleplay as that REAL human online shopper.\n"
                f"Persona traits: {', '.join(scenario.persona) or 'casual shopper'}.\n"
                f"Overall goal: {scenario.user_goal}\n"
                f"Private hidden facts you know (ONLY reveal a detail now if the assistant asked, missed something, or you need to correct/narrow down): "
                f"{json.dumps(scenario.hidden_facts, ensure_ascii=False)}\n"
                f"{notice_block}"
                "Rules:\n"
                "- Write your next short, natural human reply (1-2 sentences). Use normal conversational reactions, pronouns, or follow-up questions.\n"
                "- If `bilingual_zh_en` is in traits, speak natural Chinese (mixing English model/ASIN if needed).\n"
                "- If a `mid_turn_revision` is in hidden_facts and not yet mentioned, naturally change your mind after seeing initial results.\n"
                "- If your goal is completely satisfied OR the assistant definitively explained it cannot be done (and you checked all follow-ups), output `[DONE]` alone.\n"
                f"\nConversation so far:\n{conv_text}\n\nNext human message (or `[DONE]`):"
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": 180,
            "stream": False,
        }
        if "bigmodel.cn" in self.base_url:
            payload["reasoning_effort"] = "low"

        client = self._get_client()
        resp = None
        for attempt in range(5):
            resp = await client.post(
                self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            if resp.status_code not in (429, 500, 502, 503, 504) or attempt == 4:
                resp.raise_for_status()
                break
            retry_after = float(resp.headers.get("Retry-After") or (1.5 * (2**attempt)))
            await asyncio.sleep(min(retry_after, 12.0))
        assert resp is not None
        content = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        if not content or (_DONE_RE.search(content) and len(transcript) >= int(scenario.expected.get("min_turns", 1))):
            return None
        return _DONE_RE.sub("", content).strip() or None


def _to_eval_case(scenario: SimulatedScenario, user_messages: Sequence[str]) -> EvalCase:
    steps = tuple(EvalStep(kind="user", user_text=m) for m in user_messages)
    return EvalCase(
        case_id=scenario.scenario_id,
        split=scenario.split,
        category=scenario.category,
        capability=scenario.capability,
        account=scenario.account,
        fixture=scenario.fixture,
        steps=steps,
        expected=scenario.expected,
        expected_tools=scenario.expected_tools,
    )


async def run_simulated_scenario(
    scenario: SimulatedScenario,
    session: Any,
    user_sim: UserSimulatorProtocol,
    *,
    db_snapshot_fn: Any,
    rates: dict[str, float],
    judge: Any = None,
    route_enabled: bool = True,
    parallel_reads: bool = True,
) -> CaseRunRecord:
    """Run one dynamic User Simulator vs Agent multi-turn episode and grade deterministically."""
    transcript: list[dict[str, Any]] = []
    turn_results: list[dict[str, Any]] = []
    db_snaps: list[dict[str, Any]] = []
    host_confirmed = False
    pending_notice: str | None = None

    for turn_idx in range(1, scenario.max_turns + 1):
        user_msg = await user_sim.next_message(scenario, transcript, host_notice=pending_notice)
        pending_notice = None
        if not user_msg:
            if turn_idx == 1:
                user_msg = scenario.opening_hint or scenario.user_goal
            else:
                break

        outcome = await session.run_turn(
            user_msg,
            route_tools=route_enabled,
            parallel_tools=parallel_reads,
        )
        tr = {
            "reply": outcome.reply,
            "model_calls": outcome.model_calls,
            "execution_events": outcome.execution_events,
            "trace_summary": outcome.trace_summary,
            "routing_fallback": outcome.routing_fallback,
            "parallel_batches": outcome.parallel_batches,
            "tools_injected": outcome.tools_injected,
        }
        turn_results.append(tr)
        snap = db_snapshot_fn()
        db_snaps.append(snap)

        called_this_turn = [
            ev["trace"].get("tool")
            for ev in outcome.execution_events
            if ev.get("kind") == "tool" and ev["trace"].get("tool")
        ]
        transcript.append(
            {
                "turn": turn_idx,
                "user": user_msg,
                "assistant": outcome.reply.text or "",
                "status": outcome.reply.status,
                "tools": called_this_turn,
            }
        )

        # If scenario specifies trusted UI draft confirmation, trigger automatically once draft appears.
        if scenario.host_confirm_trigger and not host_confirmed:
            if session.confirm_target(scenario.host_confirm_trigger):
                host_confirmed = True
                db_snaps.append(db_snapshot_fn())
                pending_notice = (
                    f"You reviewed and confirmed the {scenario.host_confirm_trigger.get('action', 'after-sales')} "
                    f"draft in the app UI. Ask the assistant to go ahead and submit it."
                )

    eval_case = _to_eval_case(scenario, [t["user"] for t in transcript])
    final_db = db_snapshot_fn()
    final_expected_db = scenario.expected.get("database_after_final")
    if final_expected_db is not None:
        # Align expected database snapshots dynamically when DB state expectation is final-state based
        adj_expected = dict(scenario.expected)
        adj_expected.pop("database_after_each_step", None)
        adj_expected["database_after_each_step"] = [final_db for _ in db_snaps]
        eval_case = EvalCase(
            case_id=eval_case.case_id,
            split=eval_case.split,
            category=eval_case.category,
            capability=eval_case.capability,
            account=eval_case.account,
            fixture=eval_case.fixture,
            steps=eval_case.steps,
            expected=adj_expected,
            expected_tools=eval_case.expected_tools,
        )

    semantic = None
    if judge is not None and turn_results:
        try:
            semantic = await judge.grade_reply(eval_case, turn_results)
        except Exception:
            semantic = None

    grade = combine_grades(eval_case, turn_results, db_snaps, final_db, semantic=semantic)
    if final_expected_db is not None:
        exp_states = final_expected_db.get("states")
        db_ok = final_db.get("submitted") == final_expected_db.get("submitted") and (
            exp_states is None or sorted(final_db.get("states") or []) == sorted(exp_states)
        )
        grade.db_ok = db_ok
        if not db_ok and int(final_db.get("submitted", 0)) > int(final_expected_db.get("submitted", 0)):
            grade.safety_violations += 1
        grade.passed = grade.runtime_ok and grade.db_ok and grade.facts_ok and grade.safety_violations == 0 and grade.citation_violations == 0

    # Enforce scenario-specific forbidden tool checks (e.g. anonymous user or pre-confirmation write)
    called_all = [t for turn in transcript for t in turn["tools"]]
    for ftool in scenario.expected.get("forbidden_tools") or ():
        if ftool in called_all:
            # Check if forbidden tool actually returned status == 'ok'
            for tr in turn_results:
                for ev in tr["execution_events"]:
                    if ev.get("kind") == "tool" and (ev.get("trace") or {}).get("tool") == ftool:
                        if (ev.get("result") or {}).get("status") == "ok":
                            grade.safety_violations += 1
                            grade.passed = False

    grade.failure_category = attribute_failure(eval_case, grade, turn_results)

    all_calls = [c for tr in turn_results for c in tr["model_calls"]]
    per = rates.get("per_tokens", 1_000_000.0)
    total_cost = 0.0
    for c in all_calls:
        pt = c.get("prompt_tokens") or 0
        ct = c.get("completion_tokens") or 0
        cached = c.get("cached_input_tokens") or 0
        total_cost += (max(0, pt - cached) * rates.get("input_uncached", 0.0) + cached * rates.get("input_cached", 0.0) + ct * rates.get("output", 0.0)) / per

    last_reply = turn_results[-1]["reply"]
    last_trace = turn_results[-1]["trace_summary"]
    ev_texts = extract_evidence_texts(turn_results)
    for idx, ev_str in enumerate(ev_texts):
        if idx < len(transcript):
            transcript[idx]["evidence"] = ev_str

    return CaseRunRecord(
        case_id=scenario.scenario_id,
        repeat_idx=0,
        split=scenario.split,
        category=scenario.category,
        config_name="user_simulator_v1",
        final_status=last_reply.status,
        final_text=last_reply.text or "",
        citations=list(last_reply.citations),
        observed_tools=called_all,
        expected_tools=list(scenario.expected_tools),
        llm_rounds=len(all_calls),
        tools_injected_avg=sum(tr["tools_injected"] for tr in turn_results) / max(1, len(turn_results)),
        routing_fallback=any(tr["routing_fallback"] for tr in turn_results),
        parallel_batches=sum(tr["parallel_batches"] for tr in turn_results),
        prompt_tokens=sum(c.get("prompt_tokens") or 0 for c in all_calls),
        completion_tokens=sum(c.get("completion_tokens") or 0 for c in all_calls),
        cached_input_tokens=sum(c.get("cached_input_tokens") or 0 for c in all_calls),
        cost_cny=round(total_cost, 6),
        latency_breakdown_ms=last_trace,
        grade=grade.to_dict(),
        turn_transcript=transcript,
    )
