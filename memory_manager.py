import os
import json
from typing import List, Optional
from llama_index.core.memory import Memory
from llama_index.core.memory.memory_blocks import VectorMemoryBlock
from llama_index.core.memory.memory_blocks import FactExtractionMemoryBlock as SummaryMemoryBlock
from llama_index.core.llms import ChatMessage
from config import Config


class CharacterMemoryManager:
    """角色记忆管理器：管理角色的对话历史，支持向量检索和摘要记忆"""
    
    def __init__(self, character_name: str, session_id: str = None):
        self.character_name = character_name
        # 会话 ID，默认为角色名 + default_session
        self.session_id = session_id or f"{character_name}_default_session"
        self.memory: Optional[Memory] = None
        self.persist_path = os.path.join(Config.MEMORY_PERSIST_PATH, character_name)
        os.makedirs(self.persist_path, exist_ok=True)

    def create_memory(self) -> Memory:
        """创建记忆实例，配置向量记忆块和摘要记忆块"""
        memory_blocks = []
        vector_store_path = os.path.join(self.persist_path, "vector_store.json")
        try:
            from llama_index.core.vector_stores.simple import SimpleVectorStore
            if os.path.exists(vector_store_path):
                vector_store = SimpleVectorStore.from_persist_path(vector_store_path)
            else:
                vector_store = SimpleVectorStore()
            vector_block = VectorMemoryBlock(vector_store=vector_store)
            memory_blocks.append(vector_block)
        except Exception:
            pass
        try:
            summary_block = SummaryMemoryBlock.from_defaults()
        except AttributeError:
            summary_block = SummaryMemoryBlock()
        memory_blocks.append(summary_block)
        self.memory = Memory.from_defaults(
            session_id=self.session_id,
            token_limit=Config.MEMORY_TOKEN_LIMIT,
            memory_blocks=memory_blocks
        )
        return self.memory

    def add_messages(self, messages: List[ChatMessage]):
        """添加消息到记忆中"""
        if self.memory:
            self.memory.put_messages(messages)

    def get_chat_history(self) -> List[ChatMessage]:
        """获取完整的对话历史"""
        if self.memory:
            return self.memory.get()
        return []

    def persist(self):
        """持久化记忆到磁盘（JSON 格式）"""
        if self.memory:
            for block in getattr(self.memory, "memory_blocks", []):
                vector_store = getattr(block, "vector_store", None)
                if vector_store is not None and hasattr(vector_store, "persist"):
                    vector_store.persist(persist_path=os.path.join(self.persist_path, "vector_store.json"))
            memory_data = {
                "session_id": self.session_id,
                "chat_history": [msg.dict() for msg in self.memory.get()]
            }
            save_path = os.path.join(self.persist_path, f"{self.session_id}.json")
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(memory_data, f, ensure_ascii=False, indent=2)

    def load_persisted(self) -> Optional[Memory]:
        """从磁盘加载已持久化的记忆"""
        load_path = os.path.join(self.persist_path, f"{self.session_id}.json")
        if os.path.exists(load_path):
            with open(load_path, 'r', encoding='utf-8') as f:
                memory_data = json.load(f)
            
            # 重建记忆对象并恢复对话历史
            self.memory = self.create_memory()
            for msg_dict in memory_data.get("chat_history", []):
                msg = ChatMessage(**msg_dict)
                self.memory.put_messages([msg])
            return self.memory
        return None


class EmotionStateManager:
    """
    情绪状态管理器：管理角色的情绪状态（怒气值、兴奋度等）
    支持实时调整和持久化保存
    """

    def __init__(self, character_name: str):
        self.character_name = character_name
        self.persist_path = os.path.join(Config.EMOTION_PERSIST_PATH, f"{character_name}.json")
        os.makedirs(Config.EMOTION_PERSIST_PATH, exist_ok=True)
        self.anger_level = 0.0  # 怒气值：0-1 之间
        self.excitement = 0.0  # 兴奋度：可扩展用于其他情绪维度
        self.load()  # 启动时加载已有状态

    def update_anger(self, delta: float):
        """更新怒气值（自动限制在 0-1 范围内）"""
        self.anger_level = max(0.0, min(1.0, self.anger_level + delta))
        self.save()

    def decay_anger(self, amount: float = 0.05):
        """怒气自然衰减（默认每次减少 0.05）"""
        self.anger_level = max(0.0, self.anger_level - amount)
        self.save()

    def save(self):
        """保存情绪状态到磁盘"""
        data = {"anger_level": self.anger_level, "excitement": self.excitement}
        with open(self.persist_path, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def load(self):
        """从磁盘加载情绪状态"""
        if os.path.exists(self.persist_path):
            with open(self.persist_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.anger_level = data.get("anger_level", 0.0)
                self.excitement = data.get("excitement", 0.0)
