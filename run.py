import os
import torch
from getpass import getpass
from camel.storages import Neo4jGraph
from camel.agents import KnowledgeGraphAgent
from camel.loaders import UnstructuredIO
from dataloader import load_high
import argparse
from data_chunk import run_chunk
from creat_graph import creat_metagraph
from summerize import process_chunks
from retrieve import seq_ret
from utils import *
from nano_graphrag import GraphRAG, QueryParam

# ================= 强制注入 DeepSeek 配置 =================
import os

os.environ["OPENAI_API_BASE_URL"] = "https://api.deepseek.com"
os.environ["OPENAI_API_KEY"] = "sk-eb7943508cd24383b3f22430012418d3"
os.environ["MODEL_NAME"] = "deepseek-chat"  # 强制指定模型名称
# ========================================================

# %% set up parser
parser = argparse.ArgumentParser()
parser.add_argument('-simple', action='store_true')
parser.add_argument('-construct_graph', action='store_true')
parser.add_argument('-inference', action='store_true')
parser.add_argument('-grained_chunk', action='store_true')
parser.add_argument('-trinity', action='store_true')
parser.add_argument('-trinity_gid1', type=str)
parser.add_argument('-trinity_gid2', type=str)
parser.add_argument('-ingraphmerge', action='store_true')
parser.add_argument('-crossgraphmerge', action='store_true')
parser.add_argument('-dataset_ex', type=str, default='mimic_ex')
parser.add_argument('-data_path', type=str, default='./dataset_test')
parser.add_argument('-test_data_path', type=str, default='./dataset_ex/report_0.txt')
args = parser.parse_args()

if args.simple:
    # 注意：nano-graphrag 内部可能也需要配置，若报错请联系
    graph_func = GraphRAG(working_dir="./nanotest")

    with open("./dataset_ex/report_0.txt") as f:
        graph_func.insert(f.read())

    print(graph_func.query("What is the main symptom of the patient?", param=QueryParam(mode="local")))

else:
    url = os.getenv("NEO4J_URL")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    n4j = Neo4jGraph(
        url=url,
        username=username,
        password=password
    )

    if args.construct_graph:
        if args.dataset_ex == 'mimic_ex':
            # 确保 data_path 下有文件
            files = [file for file in os.listdir(args.data_path) if os.path.isfile(os.path.join(args.data_path, file))]

            for file_name in files:
                file_path = os.path.join(args.data_path, file_name)
                content = load_high(file_path)
                gid = str_uuid()
                n4j = creat_metagraph(args, content, gid, n4j)

                if args.trinity:
                    link_context(n4j, args.trinity_gid1)
            if args.crossgraphmerge:
                merge_similar_nodes(n4j, None)

    if args.inference:
        question = load_high("./prompt.txt")
        summary = process_chunks(question)
        gid = seq_ret(n4j, summary)
        response = get_response(n4j, gid, question)
        print(response)