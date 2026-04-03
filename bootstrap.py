import json
import math
from pathlib import Path
from typing import Dict

from character_card import CharacterCard
from knowledge_base import CharacterKnowledgeBase
from memory_manager import CharacterMemoryManager, EmotionStateManager
from agent import CharacterAgent


CHARACTERS_DIR = Path("./data/characters")
DOCUMENTS_DIR = Path("./data/documents")
STORAGE_DIR = Path("./storage")


def ensure_directories():
    for directory in [CHARACTERS_DIR, DOCUMENTS_DIR, STORAGE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def load_character_cards() -> Dict[str, CharacterCard]:
    ensure_directories()
    characters = {}
    for json_file in CHARACTERS_DIR.glob("*.json"):
        with open(json_file, "r", encoding="utf-8") as file:
            card_data = json.load(file)
            normalized_data = dict(card_data)
            raw_threshold = normalized_data.get("listening_threshold", 1)
            try:
                if isinstance(raw_threshold, bool):
                    raise ValueError
                threshold = float(raw_threshold)
                if math.isnan(threshold):
                    raise ValueError
                normalized_data["listening_threshold"] = max(1, math.ceil(threshold))
            except (TypeError, ValueError):
                normalized_data["listening_threshold"] = 1
            characters[normalized_data["name"]] = CharacterCard(**normalized_data)
    return characters


def init_agent(character_name: str, card: CharacterCard) -> CharacterAgent:
    ensure_directories()
    kb = CharacterKnowledgeBase(character_name, str(STORAGE_DIR / "indexes"))
    doc_dir = DOCUMENTS_DIR / character_name
    if doc_dir.exists() and any(doc_dir.iterdir()):
        if not (STORAGE_DIR / "indexes" / character_name).exists():
            kb.build_index_from_documents(str(doc_dir))
        else:
            kb.load_index()
    memory_mgr = CharacterMemoryManager(character_name, f"{character_name}_session")
    memory_mgr.create_memory()
    emotion_mgr = EmotionStateManager(character_name)
    agent = CharacterAgent(card, kb, memory_mgr, emotion_mgr)
    return agent
