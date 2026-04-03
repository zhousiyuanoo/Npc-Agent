import asyncio
import random
import re
from typing import List, Dict, Optional, Callable, Awaitable
from agent import CharacterAgent
from character_card import CharacterCard
from memory_manager import EmotionStateManager
from llama_index.core.llms import ChatMessage


class CharacterRuntimeState:
    """角色运行时状态：存储在群聊中的动态状态（不持久化）"""

    def __init__(self, card: CharacterCard, emotion_mgr: EmotionStateManager):
        self.card = card  # 角色卡片引用
        self.emotion = emotion_mgr  # 情绪管理器
        self.last_spoke_index = -1  # 上次发言在历史记录中的索引
        self.times_mentioned = 0  # 在最近消息中被提及的次数


class MultiCharacterGroup:
    """多角色群聊管理器：管理多个角色的群聊互动，支持自主对话和冲突检测"""
    
    def __init__(self):
        self.agents: Dict[str, CharacterAgent] = {}  # 角色代理字典 {名字：Agent}
        self.states: Dict[str, CharacterRuntimeState] = {}  # 运行时状态字典
        self.group_history: List[ChatMessage] = []  # 群聊历史记录
        self.auto_chat_running = False  # 自动对话运行标志
        self.current_topic: Optional[str] = None  # 当前话题引导

    def register_agent(self, name: str, agent: CharacterAgent, card: CharacterCard, emotion_mgr: EmotionStateManager):
        """注册一个角色到群聊中"""
        self.agents[name] = agent
        self.states[name] = CharacterRuntimeState(card, emotion_mgr)

    def set_topic(self, topic: str):
        """设置当前讨论的话题"""
        self.current_topic = topic

    def _count_mentions(self, name: str) -> int:
        """统计最近 5 条消息中该角色被提及的次数"""
        recent = self.group_history[-5:]
        count = 0
        for msg in recent:
            if msg.role == "assistant" and re.search(rf'@{name}\b', msg.content):
                count += 1
        return count

    def _should_speak(self, name: str) -> bool:
        """
        判断角色是否应该发言（基于概率模型）
        
        考虑因素：
        - 基础话痨程度
        - 沉默时间（越久越可能发言）
        - 被提及次数（被点名更可能回复）
        - 怒气值（高怒气更容易发言）
        - 话题匹配度
        - 倾听阈值
        """
        state = self.states[name]
        card = state.card
        
        # 基础概率由话痨程度决定
        base_prob = card.talkativeness * 0.8
        
        # 沉默时间越长，发言概率越高
        last_idx = state.last_spoke_index
        if last_idx >= 0:
            silent_streak = len(self.group_history) - last_idx - 1
            base_prob += min(0.3, silent_streak * 0.05)
        else:
            base_prob += 0.2  # 从未发过言，增加初始概率

        # 被提及会增加回复欲望
        if state.times_mentioned > 0:
            base_prob += min(0.6, state.times_mentioned * 0.3)

        # 怒气值高时更容易爆发
        if state.emotion.anger_level > 0.6:
            base_prob += 0.4

        # 话题匹配度检查
        if self.current_topic:
            recent_text = " ".join([m.content for m in self.group_history[-5:]])
            if self.current_topic in recent_text or self.current_topic in str(card.interests):
                base_prob += 0.2

        # 倾听阈值：消息太少时降低发言概率（除非被直接点名）
        if len(self.group_history) < card.listening_threshold and state.times_mentioned == 0:
            base_prob *= 0.3

        # 确保概率不超过 1.0
        prob = min(1.0, base_prob)
        return random.random() < prob

    async def _update_anger_from_history(self, name: str):
        """根据最近的群聊历史更新角色的怒气值"""
        state = self.states[name]
        recent = self.group_history[-5:]
        for msg in recent:
            if msg.role == "assistant":
                content = msg.content
                # 检测直接攻击或挑衅
                if re.search(rf'@{name}\s*.*(笨蛋 | 傻 | 去死 | 约架 | 揍 | 垃圾)', content, re.I):
                    delta = 0.2 * (1 + state.card.aggressiveness)
                    state.emotion.update_anger(delta)
                # 检测批评
                if re.search(rf'@{name}\s*.*(不行 | 错误 | 可笑 | 幼稚)', content, re.I):
                    state.emotion.update_anger(0.1)
        # 怒气自然衰减
        state.emotion.decay_anger(0.05)

    async def generate_speech(self, name: str) -> str:
        """
        生成角色的发言内容
        
        Args:
            name: 角色名
            
        Returns:
            生成的发言文本
        """
        agent = self.agents[name]
        state = self.states[name]
        card = state.card

        # 获取最近 8 条群聊历史作为上下文
        recent = self.group_history[-8:]
        context = "\n".join([f"{m.role}: {m.content}" for m in recent])

        # 根据怒气值生成情绪提示
        emotion_prompt = ""
        if state.emotion.anger_level > 0.7:
            emotion_prompt = "你现在非常愤怒，可能会与人争吵甚至约架。"
        elif state.emotion.anger_level > 0.4:
            emotion_prompt = "你有些不悦，语气可能会有点冲。"

        # 高攻击性角色在高怒气时增加冲突提示
        conflict_hint = ""
        if card.aggressiveness > 0.6 and state.emotion.anger_level > 0.5:
            conflict_hint = "你可以直接挑衅某人，甚至说出'咱们出去打一架'之类的话。"

        # 话题引导提示
        topic_hint = ""
        if self.current_topic:
            topic_hint = f"当前讨论的话题是：{self.current_topic}，请围绕这个话题发言。"

        prompt = f"""群聊历史：
{context}

{emotion_prompt}
{conflict_hint}
{topic_hint}

根据你的性格（话痨程度{card.talkativeness}，攻击性{card.aggressiveness}），自然地发言。如果你要回应某人，用 @名字 开头。
不要添加额外解释，直接输出你说的话。"""

        response = await agent.chat(prompt)
        return response

    async def process_conflict(self, name1: str, name2: str, speech: str) -> Optional[str]:
        """
        检测是否触发约架事件，返回旁白描述
        
        Args:
            name1: 发言角色名
            name2: 被提及的角色名
            speech: 发言内容
            
        Returns:
            冲突旁白描述，如果不构成冲突则返回 None
        """
        state1 = self.states[name1]
        state2 = self.states[name2]
        
        # 双方攻击性都高时才可能触发冲突
        if state1.card.aggressiveness > 0.7 and state2.card.aggressiveness > 0.7:
            if "约架" in speech or "打一架" in speech or "单挑" in speech:
                # 增加双方怒气
                state1.emotion.update_anger(0.3)
                state2.emotion.update_anger(0.3)
                return f"【系统旁白】{name1} 和 {name2} 的冲突一触即发，两人怒目相视，气氛紧张到了极点！"
        return None

    async def auto_chat_loop(self, rounds: int, on_message_callback: Callable[[str, str], Awaitable[None]]):
        """
        自动群聊循环
        
        Args:
            rounds: 轮次数
            on_message_callback: 消息回调函数 (角色名，消息内容)，用于实时推送
        """
        self.auto_chat_running = True
        for _ in range(rounds):
            if not self.auto_chat_running:
                break
            
            # 每轮更新所有角色的怒气值
            for name in self.agents:
                await self._update_anger_from_history(name)
            
            speeches = []
            for name in self.agents:
                # 更新被提及次数
                self.states[name].times_mentioned = self._count_mentions(name)
                
                # 判断是否发言
                if self._should_speak(name):
                    speech = await self.generate_speech(name)
                    speeches.append((name, speech))
                    
                    # 检测是否引发冲突
                    for other in self.agents:
                        if other != name:
                            conflict_narration = await self.process_conflict(name, other, speech)
                            if conflict_narration:
                                # 添加系统旁白到历史记录
                                self.group_history.append(ChatMessage(role="system", content=conflict_narration))
                                await on_message_callback("system", conflict_narration)
                    
                    # 记录发言到历史
                    self.states[name].last_spoke_index = len(self.group_history)
                    self.group_history.append(ChatMessage(role="assistant", content=f"{name}: {speech}"))
                    await on_message_callback(name, speech)
            
            if not speeches:
                # 可选：增加系统提示避免冷场
                pass
            
            await asyncio.sleep(1.5)  # 轮次间隔
        
        self.auto_chat_running = False

    def stop_auto_chat(self):
        """停止自动群聊"""
        self.auto_chat_running = False

    # === 用户交互方法 ===
    
    async def user_send_to_all(self, user_message: str) -> List[tuple]:
        """
        用户向全体角色发送消息，获取回复
        
        Args:
            user_message: 用户消息
            
        Returns:
            回复列表 [(角色名，回复内容), ...]
        """
        # 添加用户消息到历史
        self.group_history.append(ChatMessage(role="user", content=user_message))
        responses = []
        
        for name, agent in self.agents.items():
            # 更新怒气（用户消息可能挑衅）
            await self._update_anger_from_history(name)
            
            # 角色可以选择是否回复
            if self._should_speak(name):
                speech = await self.generate_speech(name)
                responses.append((name, speech))
                self.states[name].last_spoke_index = len(self.group_history)
                self.group_history.append(ChatMessage(role="assistant", content=f"{name}: {speech}"))
        
        return responses

    async def user_send_to_character(self, char_name: str, user_message: str) -> Optional[str]:
        """
        用户私聊指定角色
        
        Args:
            char_name: 角色名
            user_message: 消息内容
            
        Returns:
            角色的回复，如果角色选择不回复则返回 None
        """
        if char_name not in self.agents:
            return None
        
        # 标记为私聊消息
        self.group_history.append(ChatMessage(role="user", content=f"（对{char_name}说）{user_message}"))
        await self._update_anger_from_history(char_name)
        
        if self._should_speak(char_name):
            speech = await self.generate_speech(char_name)
            self.states[char_name].last_spoke_index = len(self.group_history)
            self.group_history.append(ChatMessage(role="assistant", content=f"{char_name}: {speech}"))
            return speech
        return None

    def get_history_display(self) -> List[str]:
        """获取格式化的聊天记录用于显示"""
        return [f"{msg.role}: {msg.content}" for msg in self.group_history]