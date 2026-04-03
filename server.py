import asyncio
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from llama_index.core import SimpleDirectoryReader
from llama_index.core.base.llms.types import ChatMessage

from bootstrap import (
    CHARACTERS_DIR,
    DOCUMENTS_DIR,
    ensure_directories,
    init_agent,
    load_character_cards,
)
from character_card import CharacterCard
from character_extractor import CharacterExtractor
from memory_manager import EmotionStateManager
from multi_agent_group import MultiCharacterGroup
from web_state import WebRuntimeState, GroupChatSession


app = FastAPI(title="NPC-Agent Web API")
state = WebRuntimeState()


class SingleSessionCreateReq(BaseModel):
    character_name: str


class SingleChatReq(BaseModel):
    session_id: str
    message: str


class GroupSessionCreateReq(BaseModel):
    character_names: List[str]
    topic: Optional[str] = None


class GroupMessageReq(BaseModel):
    session_id: str
    user_message: str
    target: str = "所有人"


class GroupAutoStartReq(BaseModel):
    session_id: str
    interval_seconds: float = 1.5


class GroupSessionReq(BaseModel):
    session_id: str


class ExtractSaveReq(BaseModel):
    characters: List[Dict[str, Any]]


def ok(data: Any = None, message: str = "ok"):
    return JSONResponse({"code": 0, "message": message, "data": data})


def role_text(role: Any) -> str:
    return role.value if hasattr(role, "value") else str(role)


def normalize_history(messages: List[ChatMessage]) -> List[Dict[str, str]]:
    result = []
    for msg in messages:
        result.append({"role": role_text(msg.role), "content": msg.content or ""})
    return result


def get_group_session_or_404(session_id: str) -> GroupChatSession:
    session = state.group_sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="群聊会话不存在")
    return session


async def run_group_auto_loop(session: GroupChatSession, interval_seconds: float):
    group = session.group
    session.running = True
    try:
        while session.running:
            if session.paused:
                await asyncio.sleep(0.25)
                continue
            for name in group.agents:
                await group._update_anger_from_history(name)
            any_speech = False
            for name in group.agents:
                group.states[name].times_mentioned = group._count_mentions(name)
                if group._should_speak(name):
                    speech = await group.generate_speech(name)
                    group.states[name].last_spoke_index = len(group.group_history)
                    group.group_history.append(ChatMessage(role="assistant", content=f"{name}: {speech}"))
                    await state.publish_group_event(
                        session,
                        {"type": "message", "role": "assistant", "name": name, "content": speech},
                    )
                    any_speech = True
                    for other in group.agents:
                        if other != name:
                            narration = await group.process_conflict(name, other, speech)
                            if narration:
                                group.group_history.append(ChatMessage(role="system", content=narration))
                                await state.publish_group_event(
                                    session,
                                    {"type": "message", "role": "system", "name": "system", "content": narration},
                                )
            if not any_speech:
                await state.publish_group_event(
                    session,
                    {"type": "message", "role": "system", "name": "system", "content": "本轮无人发言。"},
                )
            await asyncio.sleep(max(0.2, interval_seconds))
    except asyncio.CancelledError:
        pass
    finally:
        session.running = False
        session.paused = False
        session.task = None
        await state.publish_group_event(
            session,
            {"type": "status", "role": "system", "name": "system", "content": "自动聊天已停止。"},
        )


@app.on_event("startup")
async def startup():
    ensure_directories()


web_dir = Path("./web")
web_dir.mkdir(parents=True, exist_ok=True)
app.mount("/web", StaticFiles(directory=str(web_dir)), name="web")


@app.get("/")
async def index():
    index_path = web_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="前端页面不存在")
    return FileResponse(str(index_path))


@app.get("/api/characters")
async def api_characters():
    cards = load_character_cards()
    data = []
    for name, card in cards.items():
        data.append(
            {
                "name": name,
                "source": card.source,
                "role": card.role,
                "personality": card.personality,
                "interests": card.interests,
            }
        )
    return ok(data=data)


@app.post("/api/single/session")
async def api_single_session(req: SingleSessionCreateReq):
    cards = load_character_cards()
    card = cards.get(req.character_name)
    if card is None:
        raise HTTPException(status_code=404, detail="角色不存在")
    agent = init_agent(req.character_name, card)
    session = state.create_single_session(req.character_name, agent)
    return ok({"session_id": session.session_id, "character_name": session.character_name})


@app.post("/api/single/chat")
async def api_single_chat(req: SingleChatReq):
    session = state.single_sessions.get(req.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="单聊会话不存在")
    reply = await session.agent.chat(req.message)
    history = normalize_history(session.agent.memory_manager.get_chat_history())
    return ok({"reply": reply, "history": history})


@app.get("/api/single/history")
async def api_single_history(session_id: str):
    session = state.single_sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="单聊会话不存在")
    history = normalize_history(session.agent.memory_manager.get_chat_history())
    return ok({"history": history})


@app.post("/api/group/session")
async def api_group_session(req: GroupSessionCreateReq):
    cards = load_character_cards()
    if not req.character_names:
        raise HTTPException(status_code=400, detail="至少选择一个角色")
    group = MultiCharacterGroup()
    for name in req.character_names:
        card = cards.get(name)
        if card is None:
            raise HTTPException(status_code=404, detail=f"角色不存在: {name}")
        agent = init_agent(name, card)
        emotion_mgr = EmotionStateManager(name)
        group.register_agent(name, agent, card, emotion_mgr)
    if req.topic:
        group.set_topic(req.topic)
    session = state.create_group_session(group)
    return ok({"session_id": session.session_id, "character_names": req.character_names, "topic": req.topic or ""})


@app.post("/api/group/message")
async def api_group_message(req: GroupMessageReq):
    session = get_group_session_or_404(req.session_id)
    group = session.group
    if req.target == "所有人":
        responses = await group.user_send_to_all(req.user_message)
        for name, content in responses:
            await state.publish_group_event(
                session,
                {"type": "message", "role": "assistant", "name": name, "content": content},
            )
        data = [{"name": name, "content": content} for name, content in responses]
        return ok({"responses": data})
    response = await group.user_send_to_character(req.target, req.user_message)
    if response:
        await state.publish_group_event(
            session,
            {"type": "message", "role": "assistant", "name": req.target, "content": response},
        )
    return ok({"response": response})


@app.post("/api/group/auto/start")
async def api_group_auto_start(req: GroupAutoStartReq):
    session = get_group_session_or_404(req.session_id)
    if session.task and not session.task.done():
        return ok({"running": True, "paused": session.paused}, message="自动聊天已在运行")
    session.running = True
    session.paused = False
    session.task = asyncio.create_task(run_group_auto_loop(session, req.interval_seconds))
    await state.publish_group_event(
        session,
        {"type": "status", "role": "system", "name": "system", "content": "自动聊天已启动。"},
    )
    return ok({"running": True, "paused": False})


@app.post("/api/group/auto/pause")
async def api_group_auto_pause(req: GroupSessionReq):
    session = get_group_session_or_404(req.session_id)
    if not session.running:
        return ok({"running": False, "paused": False}, message="自动聊天未运行")
    session.paused = True
    await state.publish_group_event(
        session,
        {"type": "status", "role": "system", "name": "system", "content": "自动聊天已暂停。"},
    )
    return ok({"running": True, "paused": True})


@app.post("/api/group/auto/resume")
async def api_group_auto_resume(req: GroupSessionReq):
    session = get_group_session_or_404(req.session_id)
    if not session.running:
        return ok({"running": False, "paused": False}, message="自动聊天未运行")
    session.paused = False
    await state.publish_group_event(
        session,
        {"type": "status", "role": "system", "name": "system", "content": "自动聊天已恢复。"},
    )
    return ok({"running": True, "paused": False})


@app.post("/api/group/auto/stop")
async def api_group_auto_stop(req: GroupSessionReq):
    session = get_group_session_or_404(req.session_id)
    session.running = False
    session.paused = False
    if session.task and not session.task.done():
        session.task.cancel()
    session.group.stop_auto_chat()
    return ok({"running": False, "paused": False})


@app.get("/api/group/history")
async def api_group_history(session_id: str):
    session = get_group_session_or_404(session_id)
    items = []
    for msg in session.group.group_history:
        role = role_text(msg.role)
        content = msg.content or ""
        if role == "assistant" and ":" in content:
            name, speech = content.split(":", 1)
            items.append({"role": role, "name": name.strip(), "content": speech.strip()})
        else:
            items.append({"role": role, "name": role, "content": content})
    return ok({"history": items})


@app.get("/api/group/events")
async def api_group_events(session_id: str):
    session = get_group_session_or_404(session_id)
    subscriber_id = uuid.uuid4().hex
    queue: asyncio.Queue = asyncio.Queue()
    session.subscribers[subscriber_id] = queue

    async def event_stream():
        try:
            yield "data: " + json.dumps({"type": "status", "content": "connected"}, ensure_ascii=False) + "\n\n"
            while True:
                event = await queue.get()
                yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
        finally:
            session.subscribers.pop(subscriber_id, None)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/extract/upload")
async def api_extract_upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".txt", ".pdf"}:
        raise HTTPException(status_code=400, detail="仅支持 TXT/PDF")
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件过大，限制 20MB")

    temp_path = None
    full_text = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            temp_path = tmp.name
        if suffix == ".pdf":
            reader = SimpleDirectoryReader(input_files=[temp_path])
            docs = reader.load_data()
            full_text = "\n".join([doc.text for doc in docs])
        else:
            full_text = data.decode("utf-8", errors="ignore")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

    extractor = CharacterExtractor()
    try:
        characters = await extractor.extract_characters(full_text)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception:
        raise HTTPException(status_code=500, detail="角色提取失败，请稍后重试")
    return ok({"characters": characters, "text_length": len(full_text)})


@app.post("/api/extract/save")
async def api_extract_save(req: ExtractSaveReq):
    ensure_directories()
    saved_count = 0
    for raw_item in req.characters:
        item = dict(raw_item)
        if not item.get("name"):
            continue
        item.setdefault("source", "未知")
        item.setdefault("role", "")
        item.setdefault("personality", "")
        item.setdefault("speaking_style", "")
        item.setdefault("background", "")
        item.setdefault("key_knowledge", [])
        item.setdefault("relationships", {})
        item.setdefault("catchphrases", [])
        item.setdefault("forbidden_topics", [])
        item.setdefault("talkativeness", 0.5)
        item.setdefault("emotional_stability", 0.5)
        item.setdefault("aggressiveness", 0.2)
        item.setdefault("listening_threshold", 1)
        item.setdefault("interests", [])
        card = CharacterCard(**item)
        file_path = CHARACTERS_DIR / f"{card.name}.json"
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(card.model_dump(), file, ensure_ascii=False, indent=2)
        doc_dir = DOCUMENTS_DIR / card.name
        doc_dir.mkdir(parents=True, exist_ok=True)
        intro_path = doc_dir / "extracted_intro.txt"
        with open(intro_path, "w", encoding="utf-8") as file:
            file.write(f"从上传文件提取的角色信息：\n性格：{card.personality}\n背景：{card.background}")
        saved_count += 1
    return ok({"saved_count": saved_count})
