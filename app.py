import tempfile

import streamlit as st
import asyncio
import os
import json
import random
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.base.llms.types import ChatMessage

from character_card import CharacterCard
from character_extractor import CharacterExtractor
from knowledge_base import CharacterKnowledgeBase
from memory_manager import CharacterMemoryManager, EmotionStateManager
from agent import CharacterAgent
from multi_agent_group import MultiCharacterGroup
from config import Config


# 目录配置
CHARACTERS_DIR = Path("./data/characters")
DOCUMENTS_DIR = Path("./data/documents")
STORAGE_DIR = Path("./storage")
for d in [CHARACTERS_DIR, DOCUMENTS_DIR, STORAGE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ---------- 辅助函数 ----------
def load_character_cards():
    characters = {}
    for json_file in CHARACTERS_DIR.glob("*.json"):
        with open(json_file, 'r', encoding='utf-8') as f:
            card_data = json.load(f)
            characters[card_data["name"]] = CharacterCard(**card_data)
    return characters


def init_agent(character_name: str, card: CharacterCard):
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


# ---------- 页面配置 ----------
st.set_page_config(page_title="影视角色NPC - 完整版", page_icon="🎭", layout="wide")

# 侧边栏：角色管理
with st.sidebar:
    st.title("🎭 角色管理中心")
    characters = load_character_cards()
    if not characters:
        st.info("暂无角色，请先创建角色 JSON 文件放入 data/characters/")
        with st.expander("➕ 创建示例角色"):
            sample_luoji = {
                "name": "罗辑",
                "source": "《三体》",
                "role": "主角/面壁者",
                "personality": "理性、玩世不恭但内心执着",
                "speaking_style": "略带调侃但不失深度",
                "background": "社会学教授，后成为执剑人",
                "key_knowledge": ["宇宙社会学", "黑暗森林法则"],
                "relationships": {"庄颜": "妻儿", "史强": "挚友"},
                "catchphrases": ["主不在乎。"],
                "forbidden_topics": [],
                "talkativeness": 0.4,
                "emotional_stability": 0.7,
                "aggressiveness": 0.1,
                "listening_threshold": 2,
                "interests": ["宇宙社会学", "黑暗森林"]
            }
            sample_daqiang = {
                "name": "史强",
                "source": "《三体》",
                "role": "警察/好友",
                "personality": "直爽、勇敢、粗中有细",
                "speaking_style": "粗犷直接，带点幽默",
                "background": "资深刑警，罗辑的守护者",
                "key_knowledge": ["反恐", "街头智慧"],
                "relationships": {"罗辑": "挚友", "汪淼": "合作伙伴"},
                "catchphrases": ["我带你去吃卤煮。"],
                "forbidden_topics": [],
                "talkativeness": 0.8,
                "emotional_stability": 0.6,
                "aggressiveness": 0.6,
                "listening_threshold": 1,
                "interests": ["破案", "喝酒", "打架"]
            }
            if st.button("创建罗辑"):
                with open(CHARACTERS_DIR / "罗辑.json", 'w', encoding='utf-8') as f:
                    json.dump(sample_luoji, f, ensure_ascii=False, indent=2)
                st.success("罗辑创建成功，请刷新页面")
            if st.button("创建史强"):
                with open(CHARACTERS_DIR / "史强.json", 'w', encoding='utf-8') as f:
                    json.dump(sample_daqiang, f, ensure_ascii=False, indent=2)
                st.success("史强创建成功，请刷新页面")
    else:
        st.success(f"已加载 {len(characters)} 个角色")

# 主界面选项卡
# 在 st.set_page_config 之后，侧边栏之前，添加新选项卡
tab1, tab2, tab3 = st.tabs(["💬 单角色对话", "👥 群聊模式（自主发言）", "📄 上传剧本/小说"])

# ---------- 单角色对话 ----------
with tab1:
    if characters:
        selected = st.selectbox("选择角色", list(characters.keys()), key="single_char")
        if st.button("开始对话"):
            st.session_state['single_agent'] = init_agent(selected, characters[selected])
            st.session_state['single_history'] = []
        if 'single_agent' in st.session_state:
            for msg in st.session_state.get('single_history', []):
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
            if prompt := st.chat_input(f"对{selected}说"):
                st.session_state['single_history'].append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.write(prompt)
                with st.chat_message("assistant"):
                    resp = asyncio.run(st.session_state['single_agent'].chat(prompt))
                    st.write(resp)
                st.session_state['single_history'].append({"role": "assistant", "content": resp})
    else:
        st.warning("请先在侧边栏创建角色")

# ---------- 群聊模式 ----------
with tab2:
    st.subheader("👥 自主群聊模拟器")
    if characters:
        available_chars = list(characters.keys())
        selected_chars = st.multiselect("选择加入群聊的角色", available_chars, default=available_chars[:2])

        # 话题引导
        topic = st.text_input("🎯 设定当前话题（可选，角色将围绕此话题发言）", placeholder="例如：面壁计划、宇宙社会学")

        if st.button("初始化群聊") and len(selected_chars) >= 1:
            group = MultiCharacterGroup()
            for name in selected_chars:
                card = characters[name]
                agent = init_agent(name, card)
                emotion_mgr = EmotionStateManager(name)
                group.register_agent(name, agent, card, emotion_mgr)
            if topic:
                group.set_topic(topic)
            st.session_state['group'] = group
            st.session_state['group_history_display'] = []
            st.success(f"群聊已创建：{', '.join(selected_chars)}")

        if 'group' in st.session_state:
            group = st.session_state['group']

            # 显示聊天记录
            chat_container = st.container()
            with chat_container:
                for line in st.session_state.get('group_history_display', []):
                    if line.startswith("system:"):
                        st.info(line)
                    else:
                        st.markdown(line)

            # 用户输入区
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                user_msg = st.text_input("你的消息（可选）", key="group_user_msg")
            with col2:
                target = st.selectbox("发送给", ["所有人"] + list(group.agents.keys()), key="group_target")
            with col3:
                if st.button("发送") and user_msg:
                    if target == "所有人":
                        responses = asyncio.run(group.user_send_to_all(user_msg))
                        for name, resp in responses:
                            st.session_state['group_history_display'].append(f"**{name}**: {resp}")
                    else:
                        resp = asyncio.run(group.user_send_to_character(target, user_msg))
                        if resp:
                            st.session_state['group_history_display'].append(f"**{target}**: {resp}")
                    st.rerun()

            # 自主聊天控制
            st.markdown("---")
            st.subheader("🤖 角色自主聊天（每个角色根据性格决定是否发言）")
            auto_rounds = st.number_input("自动轮次", min_value=1, max_value=30, value=5)
            if st.button("▶️ 开始自主聊天"):
                async def callback(name, msg):
                    st.session_state['group_history_display'].append(f"**{name}**: {msg}")


                # 注意：Streamlit 中无法直接运行长时间异步循环，这里使用 asyncio.run 但会阻塞 UI
                # 改用同步方式：每次点击只运行一轮（单步），或者使用后台线程（复杂）。
                # 为简单起见，提供单步决策按钮如下：
                st.info("由于 Streamlit 限制，请使用下方的『单步决策』按钮手动推进。")
            if st.button("🎲 单步决策（所有角色自主决定是否发言一轮）"):
                async def step():
                    # 更新怒气
                    for name in group.agents:
                        await group._update_anger_from_history(name)
                    any_speech = False
                    for name in group.agents:
                        group.states[name].times_mentioned = group._count_mentions(name)
                        if group._should_speak(name):
                            speech = await group.generate_speech(name)
                            group.states[name].last_spoke_index = len(group.group_history)
                            group.group_history.append(ChatMessage(role="assistant", content=f"{name}: {speech}"))
                            st.session_state['group_history_display'].append(f"**{name}**: {speech}")
                            any_speech = True
                            # 冲突检测
                            for other in group.agents:
                                if other != name:
                                    narration = await group.process_conflict(name, other, speech)
                                    if narration:
                                        group.group_history.append(ChatMessage(role="system", content=narration))
                                        st.session_state['group_history_display'].append(f"system: {narration}")
                    if not any_speech:
                        st.info("本轮无人发言。")


                asyncio.run(step())
                st.rerun()

            if st.button("🛑 重置群聊历史"):
                group.group_history = []
                st.session_state['group_history_display'] = []
                st.rerun()
    else:
        st.warning("请先创建角色")

with tab3:
    st.subheader("📖 从剧本/小说自动提取角色")
    st.markdown("上传一个小说或剧本文件（TXT或PDF），系统将自动分析并生成角色卡片。")

    uploaded_file = st.file_uploader("选择文件", type=["txt", "pdf"])

    if uploaded_file is not None:
        # 保存临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        # 读取文本内容（PDF需解析）
        try:
            if uploaded_file.name.endswith('.pdf'):
                # 使用SimpleDirectoryReader读取PDF
                reader = SimpleDirectoryReader(input_files=[tmp_path])
                docs = reader.load_data()
                full_text = "\n".join([doc.text for doc in docs])
            else:
                with open(tmp_path, 'r', encoding='utf-8') as f:
                    full_text = f.read()
        except Exception as e:
            st.error(f"读取文件失败: {e}")
            full_text = ""
        finally:
            os.unlink(tmp_path)  # 删除临时文件

        if full_text:
            st.success(f"文件读取成功，共 {len(full_text)} 字符。正在分析角色...")
            extractor = CharacterExtractor()
            with st.spinner("LLM 正在分析角色，请稍候（可能需要10-30秒）..."):
                try:
                    characters_data = asyncio.run(extractor.extract_characters(full_text))
                except Exception as e:
                    st.error(f"提取失败: {e}")
                    characters_data = []

            if characters_data:
                st.session_state['extracted_characters'] = characters_data
                st.success(f"提取到 {len(characters_data)} 个角色")
            else:
                st.warning("未提取到角色，请检查文本内容或稍后重试。")

    # 显示提取结果
    if 'extracted_characters' in st.session_state:
        st.subheader("提取的角色列表（可编辑）")
        edited_characters = []
        for idx, char in enumerate(st.session_state['extracted_characters']):
            with st.expander(f"角色 {idx + 1}: {char.get('name', '未命名')}"):
                col1, col2 = st.columns(2)
                with col1:
                    name = st.text_input("姓名", char.get("name", ""), key=f"name_{idx}")
                    source = st.text_input("作品来源", char.get("source", "未知"), key=f"source_{idx}")
                    role = st.text_input("角色定位", char.get("role", ""), key=f"role_{idx}")
                    personality = st.text_area("性格特征", char.get("personality", ""), key=f"personality_{idx}")
                    speaking_style = st.text_input("说话风格", char.get("speaking_style", ""), key=f"style_{idx}")
                with col2:
                    background = st.text_area("背景故事", char.get("background", ""), key=f"bg_{idx}")
                    talk = st.slider("话痨程度", 0.0, 1.0, char.get("talkativeness", 0.5), key=f"talk_{idx}")
                    emotion = st.slider("情绪稳定性", 0.0, 1.0, char.get("emotional_stability", 0.5), key=f"emo_{idx}")
                    aggress = st.slider("攻击性", 0.0, 1.0, char.get("aggressiveness", 0.2), key=f"agg_{idx}")
                    threshold = st.number_input("监听阈值", 1, 5, char.get("listening_threshold", 1),
                                                key=f"thresh_{idx}")

                key_knowledge = st.text_input("核心知识（逗号分隔）", ",".join(char.get("key_knowledge", [])),
                                              key=f"know_{idx}")
                interests = st.text_input("感兴趣的话题（逗号分隔）", ",".join(char.get("interests", [])),
                                          key=f"int_{idx}")
                catchphrases = st.text_input("标志性台词（逗号分隔）", ",".join(char.get("catchphrases", [])),
                                             key=f"catch_{idx}")

                # 收集编辑后的数据
                edited = {
                    "name": name,
                    "source": source,
                    "role": role,
                    "personality": personality,
                    "speaking_style": speaking_style,
                    "background": background,
                    "key_knowledge": [k.strip() for k in key_knowledge.split(",") if k.strip()],
                    "relationships": char.get("relationships", {}),
                    "catchphrases": [c.strip() for c in catchphrases.split(",") if c.strip()],
                    "forbidden_topics": [],
                    "talkativeness": talk,
                    "emotional_stability": emotion,
                    "aggressiveness": aggress,
                    "listening_threshold": threshold,
                    "interests": [i.strip() for i in interests.split(",") if i.strip()]
                }
                edited_characters.append(edited)

        if st.button("✅ 保存选中的角色到系统"):
            saved_count = 0
            for char_data in edited_characters:
                if char_data["name"]:
                    # 保存角色JSON
                    file_path = CHARACTERS_DIR / f"{char_data['name']}.json"
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(char_data, f, ensure_ascii=False, indent=2)
                    # 可选：保存原文到角色文档目录，供知识库使用
                    doc_dir = DOCUMENTS_DIR / char_data["name"]
                    doc_dir.mkdir(parents=True, exist_ok=True)
                    # 将全文（或相关段落）保存为txt（仅当用户勾选）
                    # 这里简化：只保存一个简介文件
                    intro_path = doc_dir / "extracted_intro.txt"
                    with open(intro_path, 'w', encoding='utf-8') as f:
                        f.write(
                            f"从上传文件提取的角色信息：\n性格：{char_data['personality']}\n背景：{char_data['background']}")
                    saved_count += 1
            st.success(f"成功保存 {saved_count} 个角色，请刷新侧边栏角色列表。")
            # 清除缓存，强制重新加载角色
            st.session_state.pop('extracted_characters', None)
            st.rerun()
