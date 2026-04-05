import re
import os
import time
from jieba import add_word, lcut
import pandas as pd
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer


# 加载数据
def load_patent_titles(file_path="patents.xlsx"):
    require = []
    df = pd.read_excel(data_path + "excel\\" + file_path)

    titles = df["标题 (中文)"].tolist()
    titles = [str(titles[i]).strip().lower() for i in range(len(titles))]
    abstracts = df["摘要 (中文)"].tolist()
    abstracts = [str(abstracts[i]).strip().lower() if pd.notna(abstracts[i]) else titles[i] for i in range(len(abstracts))]

    # require_en = df["权利要求-英文"].tolist()
    # require_zn = df["权利要求-中文"].tolist()
    # require_ml = df["权利要求-原文"].tolist()
    # for i in range(len(titles)):
    #     zn = str(require_zn[i]) if pd.notna(require_zn[i]) else ""
    #     ml = str(require_ml[i]) if pd.notna(require_ml[i]) else ""
    #     en = str(require_en[i]) if pd.notna(require_en[i]) else ""
    #
    #     if zn.strip():
    #         require.append(zn.strip())
    #     elif ml.strip() and not ml.strip().startswith('【'):
    #         require.append(ml.strip())
    #     elif en.strip():
    #         require.append(en.strip())
    #     elif ml.strip():
    #         require.append(ml.strip())
    #     else:
    #         require.append(str(titles[i].strip()))

    print("*"*20, f"共从 {file_path} 中加载了 {len(titles)} 条数据", "*"*20, "\n")
    return titles, require, abstracts


# 中文分词
def chinese_tokenizer(text):
    patent_terms = ['星闪', '无线短距', '无线通信', '无线短程', '短距离无线', 'nearlink', 'sparklink', 'polar']
    stop_terms = ['一个', '一种', '基于', '本发明', '本申请', '发明', '申请', '公开', '提供', '涉及', '实现', '包括', '尤其', '用于', "实用新型"]

    for term in patent_terms:
        add_word(term)

    words = lcut(text)
    words = [w for w in words if len(w.strip()) > 1 and not re.match(r'^[0-9\s.]+$', w) and w not in stop_terms]
    return words


# 创建主题模型
def create_topic_model(n_components, min_cluster_size, cluster_selection_epsilon, top_n):
    
    # Step 1 - 本文向量化
    embedding_model = SentenceTransformer(
        model_path + model_list[model_choose],  # 预训练模型路径，用于将文本转换为向量嵌入
        tokenizer_kwargs={"use_fast": True},    # 使用快速tokenizer加速文本编码
        trust_remote_code=True                  # 允许加载包含自定义代码的远程模型
    )

    # Step 2 - 降维
    umap_model = UMAP(
        n_components=n_components,  # 降维后的维度数，即主题数量 [推荐: 5-15，文档数<1000用5，>5000用10-15]
        random_state=42,            # 随机种子，保证结果可复现 [推荐: 固定值如42]
        n_neighbors=15,             # 每个点的邻居数，控制局部结构与全局结构的平衡 [推荐: 10-30，小数据集用10-15，大数据集用20-30]
        min_dist=0.0,               # 嵌入点之间的最小距离，0表示允许点重叠 [推荐: 0.0-0.1，主题区分度要求高用0]
        metric="cosine",            # 距离度量方式，cosine适合文本相似度计算 [推荐: cosine]
        n_jobs=1                    # 并行线程数，1表示单线程
    )

    # Step 3 - 聚类
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,  # 最小聚类大小，低于此值的点被视为噪声 [推荐: 文档数/100，如1663条文档用15-20]
        # min_samples=3,                      # 核心点邻域内最小样本数，控制聚类严格程度 [推荐: min_cluster_size/2或默认None]
        metric='euclidean',                 # 聚类距离度量方式 [推荐: euclidean]
        cluster_selection_method='eom',     # 聚类选择方法，eom(Excess of Mass)提取最稳定的聚类 [推荐: eom]
        cluster_selection_epsilon=cluster_selection_epsilon,  # 聚类选择阈值，合并距离小于此值的聚类 [推荐: 0.0-0.3，想合并相似主题用0.2-0.3]
        allow_single_cluster=False,         # 是否允许只有一个聚类，False强制至少两个聚类 [推荐: False]
        prediction_data=True                # 启用预测功能，允许对新数据进行主题预测 [推荐: True]
    )

    # Step 4 - 分词
    vectorizer_model = CountVectorizer(
        tokenizer=chinese_tokenizer,  # 自定义中文分词函数
        token_pattern=None,           # 禁用默认正则模式，使用自定义tokenizer
        max_features=5000,            # 最大特征词数量，限制词汇表大小
        min_df=1,                     # 最小文档频率，词至少出现在1个文档中
        max_df=0.95                   # 最大文档频率，过滤出现在超过95%文档中的常见词
    )

    # Step 5 - 预处理主题词(c-TF-IDF)
    ctfidf_model = ClassTfidfTransformer()  # 类别TF-IDF转换器，计算主题内词的权重

    # Step 6 - 主题词优化(KeyBERT)
    representation_model = KeyBERTInspired(top_n_words=top_n)  # KeyBERT启发式模型，提取每个主题的前N个关键词 [推荐: 5-10]

    # Bertopic模型
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
        nr_topics="auto",
        verbose=True
    )

    return topic_model, embedding_model


# 主题统计
def statistics_topics(titles, topic_model, topics, top_n=5):

    topic_info = topic_model.get_topic_info()
    topic_keywords_map = {}
    print(f"\n模型 {model_list[model_choose]}抽取主题统计:")
    for _, row in topic_info.iterrows():
        topic_id = row['Topic']
        count = row['Count']
        if topic_id == -1:
            continue

        keywords_data = topic_model.get_topic(topic_id)
        if keywords_data:
            keywords = [kw[0] for kw in keywords_data[:top_n]]
            topic_keywords_map[topic_id] = keywords
            print(f"  主题 {topic_id}: {count} 篇文档")
            print(f"    关键词: {', '.join(keywords)}")

    results = []
    for doc, topic_id in zip(titles, topics):
        keywords = topic_keywords_map.get(topic_id, [])
        keywords_str = ', '.join(keywords) if keywords else ''
        
        results.append({
            '文档': doc,
            '主题ID': topic_id,
            '主题关键词': keywords_str
        })
    
    df = pd.DataFrame(results)
    df.to_excel(data_path + "excel\\" + f'topic_results({model_list[model_choose]}).xlsx', index=False)


def visualize_topics_comprehensive(model, docs):

    output_dir = data_path + f"figure\\{model_list[model_choose]}\\"
    os.makedirs(output_dir, exist_ok=True)
    topic_info = model.get_topic_info()
    valid_topics = [t for t in topic_info['Topic'] if t != -1]
    n_valid_topics = len(valid_topics)
    
    # 1. 主题分布地图 - 展示主题在二维语义空间中的聚类
    try:
        if n_valid_topics < 3:
            print(f"      ✗ 跳过: 有效主题数量不足 ({n_valid_topics} 个，至少需要 3 个)")
        else:
            fig = model.visualize_topics(top_n_topics=n_valid_topics)
            fig.write_html(f"{output_dir}主题分布地图.html")
            print(f"      ✓ 已保存: {output_dir}主题分布地图.html")
    except Exception as e:
        print(f"      ✗ 主题分布地图生成失败: {e}")
    
    # 2. 文档散点图 - 显示每篇文档的主题归属
    try:
        fig = model.visualize_documents(docs)
        fig.write_html(f"{output_dir}文档散点图.html")
        print(f"      ✓ 已保存: {output_dir}文档散点图.html")
    except Exception as e:
        print(f"      ✗ 文档散点图生成失败: {e}")
    
    # 3. 层次主题树 - 展示主题间的父子关系
    try:
        if n_valid_topics >= 3:
            hierarchical_topics = model.hierarchical_topics(docs)
            fig = model.visualize_hierarchy(hierarchical_topics=hierarchical_topics)
            fig.write_html(f"{output_dir}层次主题树.html")
            print(f"      ✓ 已保存: {output_dir}层次主题树.html")
        else:
            print(f"      ✗ 跳过: 有效主题数量不足 ({n_valid_topics} 个，至少需要 3 个)")
    except Exception as e:
        print(f"      ✗ 层次主题树生成失败: {e}")
    
    # 4. 相似度热力图 - 主题间的余弦相似度
    try:
        if n_valid_topics >= 3:
            fig = model.visualize_heatmap(n_clusters=min(8, n_valid_topics))
            fig.write_html(f"{output_dir}相似度热力图.html")
            print(f"      ✓ 已保存: {output_dir}相似度热力图.html")
        else:
            print(f"      ✗ 跳过: 有效主题数量不足 ({n_valid_topics} 个，至少需要 3 个)")
    except Exception as e:
        print(f"      ✗ 相似度热力图生成失败: {e}")
    
    # 5. 主题条形图 - Top-N关键词及c-TF-IDF权重
    try:
        if n_valid_topics >= 1:
            fig = model.visualize_barchart(top_n_topics=min(8, n_valid_topics), n_words=5)
            fig.write_html(f"{output_dir}主题条形图.html")
            print(f"      ✓ 已保存: {output_dir}主题条形图.html")
        else:
            print(f"      ✗ 跳过: 没有有效主题")
    except Exception as e:
        print(f"      ✗ 主题条形图生成失败: {e}")
    
    # 6. 术语排名图 - 关键词贡献度衰减曲线
    try:
        fig = model.visualize_term_rank(log_scale=True)
        fig.write_html(f"{output_dir}术语排名图.html")
        print(f"      ✓ 已保存: {output_dir}术语排名图.html")
    except Exception as e:
        print(f"      ✗ 术语排名图生成失败: {e}")



if __name__ == '__main__':

    model_path = "C:\\Users\\lixiang\\HuggingFace\\"
    data_path = "Y:\\Project\\Python\\Patent\\"
    
    title, requires, abstract = load_patent_titles()
    topic_object = title  # 选择需要进行主题分类的对象
    model_list = ["paraphrase-multilingual-MiniLM-L12-v2", "bge-m3", "bge-large-zh-v1.5", "bge-base-zh-v1.5"]
    model_choose = 3
    
    start = time.time()
    topic_model, embedding_model = create_topic_model(5, 5, 0.2, 5)

    topics, probs = topic_model.fit_transform(topic_object)
    statistics_topics(title, topic_model, topics, top_n=5)
    visualize_topics_comprehensive(topic_model, topic_object)
    
    end = time.time()
    print(f"模型 {model_list[model_choose]} 耗时: {end - start:.2f} 秒\n\n")
