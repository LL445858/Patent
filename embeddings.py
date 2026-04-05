from sentence_transformers import SentenceTransformer

_model_cache = {}

def get_model(model_name_or_path):
    if model_name_or_path not in _model_cache:
        _model_cache[model_name_or_path] = SentenceTransformer(
            model_name_or_path,
            tokenizer_kwargs={"padding_side": "left", "use_fast": True},
            trust_remote_code=True,
        )
    return _model_cache[model_name_or_path]


def embeddings_result(query, document, model_path):
    model = get_model(model_path + "qwen3_embedding")
    query_embeddings = model.encode(query, prompt_name='query', show_progress_bar=True)
    document_embeddings = model.encode(document, show_progress_bar=True)
    similar = model.similarity(query_embeddings, document_embeddings)
    return similar


if __name__ == '__main__':
    model_path = "C:\\Users\\lixiang\\HuggingFace\\"
    queries = [
        "星闪迁移到交通传感器领域"
    ]
    documents = [
        "一种基于星闪技术的交通测速传感器方案",
        "一种基于星闪的手机查找算法",
        "一种用于大规模无人机集群的路由算法"
    ]
    similarity = embeddings_result(queries, documents, model_path)
    print(similarity)
