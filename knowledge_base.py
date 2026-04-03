import os
from typing import Optional
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.tools import RetrieverTool
from llama_index.llms.dashscope import DashScope
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from config import Config


class CharacterKnowledgeBase:
    """角色知识库：管理角色的背景知识文档，支持向量检索"""
    
    def __init__(self, character_name: str, persist_dir: str):
        self.character_name = character_name
        self.persist_dir = os.path.join(persist_dir, character_name)
        self.index: Optional[VectorStoreIndex] = None  # 向量索引

        # 配置 Llama Index 的全局设置
        Settings.llm = DashScope(api_key=Config.DASHSCOPE_API_KEY, model_name=Config.DEFAULT_MODEL, temperature=Config.TEMPERATURE)
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=os.getenv("EMBEDDING_MODEL"),
            trust_remote_code=True
        )
        Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

    def build_index_from_documents(self, docs_path: str) -> VectorStoreIndex:
        """
        从文档目录构建向量索引
        
        Args:
            docs_path: 文档目录路径
            
        Returns:
            构建好的向量索引
        """
        if not os.path.exists(docs_path):
            raise FileNotFoundError(f"文档目录不存在：{docs_path}")
        
        # 读取文档
        reader = SimpleDirectoryReader(input_dir=docs_path, recursive=True)
        documents = reader.load_data()
        
        # 创建向量索引
        self.index = VectorStoreIndex.from_documents(documents, show_progress=True)
        
        # 持久化索引到磁盘
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index.storage_context.persist(persist_dir=self.persist_dir)
        return self.index

    def load_index(self) -> VectorStoreIndex:
        """从磁盘加载已持久化的向量索引"""
        if not os.path.exists(self.persist_dir):
            raise FileNotFoundError(f"索引不存在：{self.persist_dir}")
        
        storage_context = StorageContext.from_defaults(persist_dir=self.persist_dir)
        self.index = load_index_from_storage(storage_context)
        return self.index

    def get_retriever_tool(self, description: str = None) -> RetrieverTool:
        """
        获取知识检索工具，供智能体调用
        
        Args:
            description: 工具描述
            
        Returns:
            RetrieverTool 实例
        """
        if self.index is None:
            raise ValueError("索引未初始化")
        
        # 创建检索器，设置相似度最高的 top-k 结果数
        retriever = self.index.as_retriever(similarity_top_k=5)
        
        if description is None:
            description = f"从《{self.character_name}》的剧情背景中检索相关信息"
        
        return RetrieverTool.from_defaults(
            retriever=retriever,
            name=f"retrieve_{self.character_name}_knowledge",
            description=description
        )