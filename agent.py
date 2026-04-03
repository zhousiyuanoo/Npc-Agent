from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool, RetrieverTool
from typing import List
from llama_index.core.llms import ChatMessage

from llama_index.llms.dashscope import DashScope

from character_card import CharacterCard
from knowledge_base import CharacterKnowledgeBase
from memory_manager import CharacterMemoryManager, EmotionStateManager
from config import Config


class CharacterAgent:
    """角色代理类：封装角色的核心能力，包括对话、知识检索、记忆和情绪管理"""
    
    def __init__(
            self,
            character_card: CharacterCard,
            knowledge_base: CharacterKnowledgeBase,
            memory_manager: CharacterMemoryManager,
            emotion_manager: EmotionStateManager
    ):
        # 角色核心组件初始化
        self.character_card = character_card  # 角色人设卡片
        self.knowledge_base = knowledge_base  # 知识库（用于检索背景知识）
        self.memory_manager = memory_manager  # 记忆管理器（存储对话历史）
        self.emotion_manager = emotion_manager  # 情绪管理器（管理怒气等状态）

        # 初始化大语言模型，使用角色卡片生成系统提示词
        self.llm = DashScope(
            api_key=Config.DASHSCOPE_API_KEY,
            model=Config.DEFAULT_MODEL,
            temperature=Config.TEMPERATURE,
            system_prompt=character_card.to_system_prompt()
        )
        # 构建工具集（知识检索、关系回忆、情绪查询等）
        self.tools = self._build_tools()
        # 创建智能体实例
        self.agent = FunctionAgent(
            llm=self.llm,
            tools=self.tools,
            system_prompt=character_card.to_system_prompt()
        )

    def _build_tools(self) -> List[FunctionTool]:
        """构建角色可用的工具列表"""
        tools = []
        # 如果知识库已初始化，添加检索工具
        if self.knowledge_base.index:
            retriever_tool = self.knowledge_base.get_retriever_tool()
            tools.append(retriever_tool)

        # 工具 1：回忆与其他角色的关系
        @FunctionTool.from_defaults
        def recall_relationship(character_name: str) -> str:
            if character_name in self.character_card.relationships:
                return f"我对{character_name}的印象是：{self.character_card.relationships[character_name]}"
            return f"我对此人印象模糊，不太了解与{character_name}的关系。"

        tools.append(recall_relationship)

        # 工具 2：查询当前怒气值
        @FunctionTool.from_defaults
        def get_current_anger() -> str:
            return f"我当前的怒气值是{self.emotion_manager.anger_level:.2f}"

        tools.append(get_current_anger)

        return tools

    async def chat(self, user_message: str) -> str:
        """与角色进行对话，自动管理记忆"""
        # 获取当前对话历史
        chat_history = self.memory_manager.get_chat_history()
        # 执行智能体对话
        response = await self.agent.run(user_message, memory=self.memory_manager.memory)
        # 将新对话添加到记忆中
        self.memory_manager.add_messages([
            ChatMessage(role="user", content=user_message),
            ChatMessage(role="assistant", content=str(response))
        ])
        return str(response)

    def persist_memory(self):
        """持久化记忆和情绪状态到磁盘"""
        self.memory_manager.persist()
        self.emotion_manager.save()