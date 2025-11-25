from typing import Any, Dict, List, Sequence
from bedrock_agentcore.memory import MemoryClient
from bedrock_agentcore.memory.integrations.strands.config import AgentCoreMemoryConfig
from bedrock_agentcore.memory.integrations.strands.session_manager import AgentCoreMemorySessionManager

__all__ = ["build_session_manager", "get_last_k_turns"]


def build_session_manager(
    region: str,
    memory_id: str,
    actor_id: str,
    session_id: str,
) -> AgentCoreMemorySessionManager:
    """
    Returns a Strands session manager wired to AgentCore Memory.
    Short-term memory is automatic per (memoryId, actorId, sessionId).
    """
    # NOTE: The client isn't strictly needed here but keeps the door open for future extensions.
    _ = MemoryClient(region_name=region)

    # Minimal config for broad SDK compatibility (omit retrieval_config by default).
    agentcore_memory_config = AgentCoreMemoryConfig(
        memory_id=memory_id,
        actor_id=actor_id,
        session_id=session_id,
        # Optional: if you want to use retrieval for short-term memory
        # If your installed SDK supports RetrievalConfig as a direct object parameter,
        # you may add: retrieval_config=RetrievalConfig(last_k_turns=6)
        # Only after confirming the signature in your version.
    )

    session_manager = AgentCoreMemorySessionManager(
        agentcore_memory_config=agentcore_memory_config,
        region_name=region,
    )
    return session_manager




def _normalize_turns(turns_any: Any) -> List[Dict[str, Any]]:
    """
    Normalizes the output of get_last_k_turns into a flat List[Dict].
    Supports both List[Dict] and List[List[Dict]] variants.
    """
    flat: List[Dict[str, Any]] = []

    # Case A: already a list of dicts
    if isinstance(turns_any, list) and all(isinstance(t, dict) for t in turns_any):
        return turns_any  # type: ignore[return-value]

    # Case B: list of lists of dicts
    if isinstance(turns_any, list) and all(isinstance(t, list) for t in turns_any):
        for group in turns_any:
            for item in group:
                if isinstance(item, dict):
                    flat.append(item)
        return flat

    # Unknown shape -> empty
    return flat


def _extract_line_from_turn(turn: Dict[str, Any]) -> str:
    """
    Builds a 'ROLE: text' line from a single turn dict, handling both direct and union payloads.
    """
    role = (
        turn.get("role")
        or turn.get("conversational", {}).get("role")
        or ""
    ).upper()

    text = (
        turn.get("text")
        or turn.get("conversational", {}).get("content", {}).get("text")
    )

    if role and text:
        return f"{role}: {text}"
    return ""


def get_last_k_turns(
    region: str,
    memory_id: str,
    actor_id: str,
    session_id: str,
    k: int = 6,
) -> List[str]:
    """
    Optional helper for telemetry/debugging: returns the last K utterances as "ROLE: text".
    The agent itself already uses memory automatically via the session manager.
    """
    client = MemoryClient(region_name=region)

    # Preferred high-level helper if available
    try:
        turns_any: Any = client.get_last_k_turns(
            memory_id=memory_id,
            actor_id=actor_id,
            session_id=session_id,
            k=k,
        )
        normalized = _normalize_turns(turns_any)
        lines: List[str] = []
        for t in normalized:
            line = _extract_line_from_turn(t)
            if line:
                lines.append(line)
        return lines[-k:]  # always return List[str]

    except Exception:
        # Fallback to raw list_events if helper is missing/incompatible
        try:
            resp: Any = client.list_events(
                memory_id=memory_id,
                actor_id=actor_id,
                session_id=session_id,
            )

            # Some SDKs return {"events": [...]} dict; others might return a bare list.
            events: Sequence[Dict[str, Any]]
            if isinstance(resp, dict):
                events_raw = resp.get("events", [])
                events = events_raw if isinstance(events_raw, list) else []
            elif isinstance(resp, list):
                events = resp
            else:
                events = []

            lines: List[str] = []
            for ev in events:
                payload = ev.get("payload") or []
                # Normalize payload to list
                if isinstance(payload, dict):
                    payload = [payload]
                if not isinstance(payload, list):
                    continue

                for item in payload:
                    if not isinstance(item, dict):
                        continue
                    conv = item.get("conversational")
                    if not isinstance(conv, dict):
                        continue
                    role = (conv.get("role") or "").upper()
                    content = conv.get("content") or {}
                    text = content.get("text")
                    if role and text:
                        lines.append(f"{role}: {text}")

            return lines[-k:]  # always return List[str]
        except Exception:
            return []

    # Final guard in case of unforeseen path
    return []
