"""Compiled ReAct graph lifecycle with injectable checkpointer."""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from smartflight.agent.agent import builder
from smartflight.services.app_store import checkpoint_db_path

logger = logging.getLogger(__name__)

_SERDE = JsonPlusSerializer()
_graph = None
_checkpointer = None
_checkpoint_conn: sqlite3.Connection | None = None


def build_graph(checkpointer: Any | None = None):
    """Compile the shared StateGraph with the given checkpointer (MemorySaver by default)."""
    cp = checkpointer if checkpointer is not None else MemorySaver(serde=_SERDE)
    return builder.compile(checkpointer=cp)


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def set_graph(graph) -> None:
    global _graph
    _graph = graph


def get_checkpointer():
    return _checkpointer


def init_sqlite_graph(db_path: str | None = None):
    """Open checkpoints.sqlite and compile a process-wide graph."""
    global _graph, _checkpointer, _checkpoint_conn
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = db_path or str(checkpoint_db_path())
    if _checkpoint_conn is not None:
        try:
            _checkpoint_conn.close()
        except Exception:
            logger.exception("Closing previous checkpoint connection failed")
        _checkpoint_conn = None
    _checkpoint_conn = sqlite3.connect(path, check_same_thread=False)
    _checkpointer = SqliteSaver(_checkpoint_conn, serde=_SERDE)
    _checkpointer.setup()
    _graph = build_graph(_checkpointer)
    # Keep agent.graph alias in sync for modules that imported the symbol early.
    import smartflight.agent.agent as agent_mod
    import smartflight.services.nlu as nlu_mod

    agent_mod.graph = _graph
    agent_mod.memory = _checkpointer
    nlu_mod.graph = _graph
    logger.info("SQLite checkpointer ready", extra={"path": path})
    return _graph


def close_sqlite_graph() -> None:
    global _graph, _checkpointer, _checkpoint_conn
    if _checkpoint_conn is not None:
        try:
            _checkpoint_conn.close()
        except Exception:
            logger.exception("Checkpoint connection close failed")
    _checkpoint_conn = None
    _checkpointer = None
    _graph = build_graph()
    import smartflight.agent.agent as agent_mod
    import smartflight.services.nlu as nlu_mod

    agent_mod.graph = _graph
    agent_mod.memory = MemorySaver(serde=_SERDE)
    nlu_mod.graph = _graph


def delete_thread(thread_id: str) -> None:
    cp = _checkpointer
    if cp is None or not thread_id:
        return
    try:
        if hasattr(cp, "delete_thread"):
            cp.delete_thread(thread_id)
    except Exception:
        logger.exception("Checkpoint thread delete failed", extra={"thread_id": thread_id})
