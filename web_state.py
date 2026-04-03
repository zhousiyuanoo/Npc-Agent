import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Dict, Optional, Any

from agent import CharacterAgent
from multi_agent_group import MultiCharacterGroup


@dataclass
class SingleChatSession:
    session_id: str
    character_name: str
    agent: CharacterAgent


@dataclass
class GroupChatSession:
    session_id: str
    group: MultiCharacterGroup
    paused: bool = False
    running: bool = False
    task: Optional[asyncio.Task] = None
    subscribers: Dict[str, asyncio.Queue] = field(default_factory=dict)


class WebRuntimeState:
    def __init__(self):
        self.single_sessions: Dict[str, SingleChatSession] = {}
        self.group_sessions: Dict[str, GroupChatSession] = {}

    def new_session_id(self) -> str:
        return uuid.uuid4().hex

    def create_single_session(self, character_name: str, agent: CharacterAgent) -> SingleChatSession:
        session = SingleChatSession(session_id=self.new_session_id(), character_name=character_name, agent=agent)
        self.single_sessions[session.session_id] = session
        return session

    def create_group_session(self, group: MultiCharacterGroup) -> GroupChatSession:
        session = GroupChatSession(session_id=self.new_session_id(), group=group)
        self.group_sessions[session.session_id] = session
        return session

    async def publish_group_event(self, session: GroupChatSession, event: Dict[str, Any]):
        dead_keys = []
        for key, queue in session.subscribers.items():
            try:
                queue.put_nowait(event)
            except Exception:
                dead_keys.append(key)
        for key in dead_keys:
            session.subscribers.pop(key, None)
