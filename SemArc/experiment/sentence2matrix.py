from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import numpy as np
import json
import os


def get_sentence_vector(sentence, vector_size=100, window=5, min_count=1, workers=4):
    # 分词
    try:
        tokenized_sentence = word_tokenize(sentence.lower())
    except LookupError:
        nltk.download('punkt')
        tokenized_sentence = word_tokenize(sentence.lower())  # 使用小写字母，确保一致性

    # Word2Vec模型训练
    model = Word2Vec([tokenized_sentence], vector_size=vector_size, window=window, min_count=min_count, workers=workers)

    # 获取句子向量
    word_vectors = [model.wv[word] for word in tokenized_sentence if word in model.wv]

    if not word_vectors:
        # 如果句子中的所有词都没有对应的词向量，则返回全零向量
        sentence_vector = np.zeros(vector_size)
    else:
        # 取词向量的平均值（待优化）
        sentence_vector = np.mean(word_vectors, axis=0)

    return sentence_vector

def get_sentence_vector_bert(sentence):
    import torch
    from transformers import BertTokenizer, BertModel

    os.environ['HTTP_PROXY'] = 'http://127.0.0.1:10809'
    os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:10809'
    # 加载预训练的BERT模型和分词器
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased',force_download=True, resume_download=False)
    model = BertModel.from_pretrained('bert-base-uncased',force_download=True, resume_download=False)
    # 分词并添加特殊标记
    tokens = tokenizer(sentence, return_tensors='pt')
    # 获取BERT模型的输出
    outputs = model(**tokens)
    # 提取句子向量
    bert_embedding = torch.mean(outputs.last_hidden_state, dim=1).squeeze().detach().numpy()
    return bert_embedding

def get_sentence_vector_sentence_transformer(sentence):
    from sentence_transformers import SentenceTransformer

    # 加载预训练的SentenceTransformer模型
    model = SentenceTransformer('all-MiniLM-L6-v2')
    # 获取句子向量
    sentence_embedding = model.encode(sentence)
    return sentence_embedding

def generate_matrix_from_json(json_path, filenames):
    # 读取 JSON 文件
    with open(json_path, 'r', encoding='utf-8') as json_file:
        data = json.load(json_file)

    # 初始化空矩阵
    matrix = []
    file_to_vector = {}

    # 遍历每个条目
    for entry in data['summary']:
        # 获取文件名和功能描述
        print("\nentry:", entry)
        file_name = entry['file']
        functionality = entry['Functionality']

        # 向量化功能描述
        functionality_vector = get_sentence_vector(functionality)

        # 将文件名和向量存储在字典中
        file_to_vector[file_name] = functionality_vector

    # 根据 filenames 的顺序构建矩阵
    for file_name in filenames:
        if file_name in file_to_vector:
            matrix.append(file_to_vector[file_name])
        else:
            # 如果文件名在 JSON 数据中不存在，则向量化文件名
            file_vector = get_sentence_vector(file_name)
            matrix.append(file_vector)

    # 转换为 NumPy 数组
    matrix = np.array(matrix)

    # 返回最终矩阵
    return matrix

# json_path = 'E:\XJTU\架构逆向\lda_demoGPT\experiment\summary.json'
# result_matrix = generate_matrix_from_json(json_path)
# print("最终矩阵:")
# print(result_matrix)