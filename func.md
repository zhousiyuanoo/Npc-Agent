# 功能复用索引

## Manager

### CharacterMemoryManager（memory_manager.py）
- create_memory：创建 LlamaIndex Memory，优先挂载向量记忆块，若向量存储不兼容则自动降级为仅摘要/事实提取记忆块。
- add_messages：批量写入对话消息到记忆。
- get_chat_history：读取当前会话历史。
- persist：持久化会话历史与向量存储到磁盘。
- load_persisted：从磁盘恢复会话历史并重建记忆实例。

### EmotionStateManager（memory_manager.py）
- update_anger：更新怒气值并限制范围。
- decay_anger：执行怒气自然衰减。
- save：持久化情绪状态。
- load：加载情绪状态。

## Service

### bootstrap（bootstrap.py）
- ensure_directories：统一初始化数据与存储目录。
- load_character_cards：加载角色卡配置，并将 listening_threshold 非整数输入归一化为合法整型阈值。
- init_agent：初始化角色 Agent（知识库、记忆、情绪）。

### WebRuntimeState（web_state.py）
- create_single_session：创建单聊会话状态。
- create_group_session：创建群聊会话状态。
- publish_group_event：向群聊订阅端广播实时事件。

### server（server.py）
- 提供单聊、群聊、上传提取三类 REST API。
- 提供群聊自主循环的开始/暂停/恢复/停止控制接口。
- 提供 SSE 实时事件流接口（/api/group/events）。

### CharacterExtractor（character_extractor.py）
- extract_characters：调用 LLM 提取角色 JSON，解析失败时自动触发一次结构修复重试，仍失败则回退文本启发式兜底。
- _parse_characters：按候选片段与规范化策略解析为角色字典列表。
