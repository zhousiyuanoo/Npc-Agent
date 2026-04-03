import re
import json
import ast
from typing import List, Dict, Any

from llama_index.llms.dashscope import DashScope

from config import Config


class CharacterExtractor:
    """从小说/剧本文本中提取角色信息"""

    def __init__(self):
        self.llm = DashScope(api_key=Config.DASHSCOPE_API_KEY,model=Config.DEFAULT_MODEL, temperature=0.3)

    def _extract_json_candidates(self, raw_text: str) -> List[str]:
        candidates: List[str] = []
        text = raw_text.strip()
        if text:
            candidates.append(text)
        fenced_blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text, re.IGNORECASE)
        for block in fenced_blocks:
            block_text = block.strip()
            if block_text:
                candidates.append(block_text)
        start = raw_text.find("[")
        if start != -1:
            depth = 0
            end = -1
            for idx in range(start, len(raw_text)):
                char = raw_text[idx]
                if char == "[":
                    depth += 1
                elif char == "]":
                    depth -= 1
                    if depth == 0:
                        end = idx
                        break
            if end != -1:
                array_text = raw_text[start : end + 1].strip()
                if array_text:
                    candidates.append(array_text)
        unique_candidates = []
        seen = set()
        for item in candidates:
            if item not in seen:
                unique_candidates.append(item)
                seen.add(item)
        return unique_candidates

    def _normalize_candidate(self, text: str) -> List[str]:
        normalized = [text]
        compact = re.sub(r"^[^{\[]*", "", text)
        compact = re.sub(r"[^}\]]*$", "", compact)
        if compact:
            normalized.append(compact)
        without_trailing_comma = re.sub(r",(\s*[}\]])", r"\1", compact or text)
        if without_trailing_comma:
            normalized.append(without_trailing_comma)
        auto_comma = re.sub(r'([}\]"0-9])(\s*\n\s*")', r"\1,\2", without_trailing_comma)
        auto_comma = re.sub(r"(\})(\s*\n\s*\{)", r"\1,\2", auto_comma)
        if auto_comma:
            normalized.append(auto_comma)
        normalized_unique = []
        seen = set()
        for item in normalized:
            if item and item not in seen:
                normalized_unique.append(item)
                seen.add(item)
        return normalized_unique

    def _parse_characters(self, text_response: str) -> List[Dict[str, Any]]:
        errors = []
        for candidate in self._extract_json_candidates(text_response):
            for normalized in self._normalize_candidate(candidate):
                try:
                    data = json.loads(normalized)
                except Exception as json_error:
                    errors.append(str(json_error))
                    try:
                        data = ast.literal_eval(normalized)
                    except Exception as ast_error:
                        errors.append(str(ast_error))
                        continue
                if isinstance(data, dict):
                    data = [data]
                if isinstance(data, list):
                    result = [item for item in data if isinstance(item, dict)]
                    if result:
                        return result
        error_text = " | ".join(errors[-4:]) if errors else "未知格式"
        raise ValueError(f"角色提取结果无法解析为JSON数组: {error_text}")

    def _fallback_characters_from_text(self, text: str) -> List[Dict[str, Any]]:
        words = re.findall(r"[\u4e00-\u9fa5]{2,4}", text)
        stop_words = {
            "我们", "你们", "他们", "她们", "自己", "这个", "那个", "一种", "已经", "如果",
            "因为", "所以", "还有", "可以", "没有", "不是", "什么", "时候", "这里", "那里",
            "于是", "并且", "但是", "然后", "为了", "通过", "进行", "一个", "两个", "三个",
        }
        counts: Dict[str, int] = {}
        for word in words:
            if word in stop_words:
                continue
            if "和" in word and len(word) >= 4:
                parts = [part for part in word.split("和") if 2 <= len(part) <= 4]
                if parts:
                    for part in parts:
                        counts[part] = counts.get(part, 0) + 1
                    continue
            counts[word] = counts.get(word, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        selected = [name for name, _ in ranked[:10]]
        result = []
        for name in selected:
            result.append(
                {
                    "name": name,
                    "source": "未知",
                    "role": "角色",
                    "personality": "待补充",
                    "speaking_style": "待补充",
                    "background": "由文本自动兜底生成，建议人工编辑",
                    "key_knowledge": [],
                    "relationships": {},
                    "catchphrases": [],
                    "talkativeness": 0.5,
                    "emotional_stability": 0.5,
                    "aggressiveness": 0.2,
                    "listening_threshold": 1,
                    "interests": [],
                }
            )
        return result

    async def extract_characters(self, text: str, max_chars: int = 15000) -> List[Dict[str, Any]]:
        """提取文本中的主要角色，返回角色卡片数据列表"""
        # 限制文本长度（前15000字符通常包含主要角色介绍）
        sample = text[:max_chars]

        prompt = f"""你是一个专业的文学分析助手。请从以下小说/剧本片段中提取所有主要角色（至少2个，最多10个）。对于每个角色，请推断以下字段：

- name: 角色姓名（中文）
- source: 作品名称（如果未提及，填写“未知”）
- role: 角色定位（如“主角/配角/反派/导师”等）
- personality: 性格特征（一句话概括）
- speaking_style: 说话风格（如“幽默/严肃/暴躁/温柔”等）
- background: 背景故事（简要，一两句话）
- key_knowledge: 角色知道的核心知识或技能（数组，列出2-4项）
- relationships: 与其他角色的关系（字典，如{{"其他角色名": "关系描述"}}）
- catchphrases: 标志性台词（数组，从文本中提取或合理推断）
- talkativeness: 话痨程度（0-1之间的小数，默认0.5）
- emotional_stability: 情绪稳定性（0-1，默认0.5）
- aggressiveness: 攻击性（0-1，默认0.2）
- listening_threshold: 听到几条消息后才可能发言（默认1，高冷角色可为2或3）
- interests: 感兴趣的话题（数组，根据角色背景推断）

输出格式为严格的JSON数组，不要有任何额外解释。例如：
[
  {{
    "name": "张三",
    "source": "示例小说",
    "role": "主角",
    "personality": "勇敢正直",
    "speaking_style": "直率",
    "background": "出身贫寒，立志复仇",
    "key_knowledge": ["剑术", "机关术"],
    "relationships": {{"李四": "仇人"}},
    "catchphrases": ["我一定要打败你！"],
    "talkativeness": 0.6,
    "emotional_stability": 0.7,
    "aggressiveness": 0.5,
    "listening_threshold": 1,
    "interests": ["武学", "江湖"]
  }}
]

以下是文本内容：
---
{sample}
---
请仅输出JSON数组。"""

        response = await self.llm.acomplete(prompt)
        text_response = str(response)
        try:
            return self._parse_characters(text_response)
        except ValueError:
            repair_prompt = f"""请将下面内容修复为严格合法的JSON数组，仅输出JSON数组本体，不要解释，不要markdown代码块：
---
{text_response}
---"""
            repair_response = await self.llm.acomplete(repair_prompt)
            repaired_text = str(repair_response)
            try:
                return self._parse_characters(repaired_text)
            except ValueError:
                return self._fallback_characters_from_text(sample)
