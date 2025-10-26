"""
GSM8K dataset module for loading and processing GSM8K math problem data.
(用于加载和处理 GSM8K 数学问题数据的模块。)
"""

import os
import re  # 导入正则表达式模块，用于 find_answer
from torch.utils.data import Dataset # 导入 PyTorch 的 Dataset 类
import logging
from utils import * # 从 utils 模块导入所有内容 (例如: create_gsm8k_prompt, gsm8k_prompts, read_jsonl, save_to_jsonl)

logger = logging.getLogger(__name__) # 获取当前模块的 logger 实例


class GSM8K(Dataset):
    """
    Dataset class for GSM8K math problems.
    (GSM8K 数学问题的 Dataset 类。)
    """
    
    def __init__(self, args, with_reasoning=True, cache=True, name=None, budget=None, split='train'):
        """
        Initialize the GSM8K dataset.
        (初始化 GSM8K 数据集。)
        
        Args:
            args: Command line arguments containing configuration (包含配置的命令行参数)
            with_reasoning (bool): Whether to include step-by-step reasoning (是否包含逐步推理)
            cache (bool): Whether to cache the processed data (是否缓存处理后的数据)
            name (str, optional): Name of the dataset variant (数据集变体的名称)
            budget (int, optional): Token budget for prompt generation (用于提示生成的令牌预算)
            split (str): Dataset split ('train' or 'test') (数据集划分，'train' 或 'test')
        """
        from utils import create_gsm8k_prompt # 局部导入
        self.args = args
        self.cache = cache
        self.split = split # 数据集划分 (train/test)
        self.with_reasoning = with_reasoning # 是否使用带推理的提示
        
        # 如果传入了 budget 参数，则动态创建或更新全局的 gsm8k_prompts
        if budget is not None:
            global gsm8k_prompts # 声明 gsm8k_prompts 为全局变量
            gsm8k_prompts = create_gsm8k_prompt(budget) # 根据 budget 创建提示
            
        # _load_data() 会加载、处理并缓存数据
        self.gsm8k_std_data_sets = self._load_data()
        logger.info(f"Loading dataset from the GSM8k-{split}!") # 日志：正在加载...
        
        # 将所有加载的数据集合并为一个列表
        # (self.gsm8k_std_data_sets 是一个字典, .values() 是所有子集的列表, sum(..., []) 将列表的列表合并)
        self.dataset = sum(self.gsm8k_std_data_sets.values(), [])

    def _generate_configs(self):
        """
        Generate configuration for dataset loading.
        (生成数据集加载的配置。)
        
        Returns:
            list: List of configuration dictionaries containing: (配置字典列表，包含:)
                  - abbr: Dataset abbreviation (数据集缩写)
                  - path: Path to dataset files (数据集文件路径)
                  - name: Dataset name (数据集名称)
                  - reader_cfg: Input/output column configuration (输入/输出列配置)
                  - meta_prompt: Prompt template configuration (元提示模板配置)
        """
        config = [{
            'abbr': 'GSM8K', # 缩写
            'path': './data/GSM8K', # 基础路径
            'name': f'GSM8K-{self.split}', # 名称 (例如 GSM8K-train)
            'reader_cfg': {
                'input_column': 'question', # 输入列名
                'output_column': 'answer' # 输出列名
            },
            'meta_prompt': {
                # 根据是否需要推理，选择不同的提示模板
                'round': gsm8k_prompts['reasoning'] if self.with_reasoning else gsm8k_prompts['no_reasoning']
            }
        }]
        return config

    @staticmethod
    def _generate_std_subset(raw_data, cfg):
        """
        Generate standardized subset of the dataset.
        (根据原始数据和配置，生成标准化的数据子集。)
        
        Args:
            raw_data: Raw data from the dataset (原始数据)
            cfg: Configuration dictionary (配置字典)
            
        Returns:
            list: List of processed examples, each containing: (处理后的样本列表，每个包含:)
                  - gold: Ground truth answer (真实答案)
                  - reasoning_process_main: Main reasoning process (主要推理过程)
                  - reasoning_process_socratic: Socratic reasoning process (苏格拉底式推理过程)
                  - round: List of conversation turns (对话轮次列表)
        """
        examples = []
        # 从配置中获取提示模板
        prompt_template = cfg["meta_prompt"]["round"][0]['prompt']
        
        for item in raw_data:
            # 将每个原始数据项转换为标准格式
            examples.append(dict(
                gold=item['answer'], # 真实答案 (只有数字)
                prediction=item['reasoning_process_main'], # <-- 添加这一行
                reasoning_process_main=item['reasoning_process_main'], # 完整的带 "####" 的解答
                reasoning_process_socratic=item['reasoning_process_socratic'], # 苏格拉底式解答
                round=[
                    {
                        "role": "HUMAN",
                        # 将问题填入提示模板
                        "prompt": prompt_template.replace("{question}", item['question'])
                    },
                    {
                        "role": "BOT",
                        "prompt": "{answer}" # 答案占位符 (在推理时会被替换)
                    },
                ]
            ))
        return examples

    def _generate_formal_info(self, cfg):
        """
        Generate formalized information from raw data files.
        (从原始数据文件生成格式化信息。)
        
        此函数读取两个 jsonl 文件 (main 和 socratic)，
        将它们配对，并从答案文本中提取最终的数值答案。
        
        Args:
            cfg: Configuration dictionary (配置字典)
            
        Returns:
            list: List of processed data items, each containing: (处理后的数据项列表，每个包含:)
                  - question: The math problem (数学问题)
                  - answer: Extracted numerical answer (提取的数值答案)
                  - reasoning_process_main: Main solution steps (主要解题步骤)
                  - reasoning_process_socratic: Socratic solution steps (苏格拉底式解题步骤)
        """
        from utils import read_jsonl # 局部导入
        
        def find_answer(text):
            """ 从答案文本中提取 "####" 标记后的最终数值 """
            # 模式匹配 "#### " 后跟一个数字 (可能带负号、小数或分数)
            pattern = r"#### (-?\d+(?:\.\d+)?|\d+/\d+)"
            matches = re.findall(pattern, text)
            if matches:
                return matches[-1] # 返回最后一个匹配项
            else:
                # 处理特殊情况或记录错误
                logger.warning(f"Could not find answer in text: {text}")
                return "" # 或者返回一个标记，如 None

        # 读取两个数据文件
        data_main = read_jsonl(f'data/GSM8K/gsm8k-main-{self.split}.jsonl')
        data_socratic = read_jsonl(f'data/GSM8K/gsm8k-socratic-{self.split}.jsonl')
        
        data = []
        for idx in range(len(data_main)):
            # 确保两个文件的问题是一致的
            assert data_main[idx]['question'] == data_socratic[idx]['question']
            
            # 提取 main 答案中的数值
            extracted_answer = find_answer(data_main[idx]['answer'])
            
            data.append({
                'question': data_main[idx]['question'].strip(), # 问题文本
                'answer': extracted_answer, # 提取的数值答案
                'reasoning_process_main': data_main[idx]['answer'], # 原始 main 解答
                'reasoning_process_socratic': data_socratic[idx]['answer'], # 原始 socratic 解答
            })
            
            # 断言：确保提取的答案确实存在于两个原始解答中
            assert extracted_answer in data_main[idx]['answer']
            assert extracted_answer in data_socratic[idx]['answer']
            
        return data

    def _load_data(self):
        """
        Load and process the dataset.
        (加载并处理数据集。)
        
        这是核心的数据加载流程：
        1. 生成配置
        2. 从原始文件加载数据 (_generate_formal_info)
        3. 将原始数据转换为标准格式 (_generate_std_subset)
        4. 保存到缓存文件
        
        Returns:
            dict: Dictionary mapping dataset abbreviations to processed subsets
                  (返回一个字典，键是数据集缩写，值是处理后的数据子集)
        """
        from utils import save_to_jsonl # 局部导入
        cfgs = self._generate_configs() # 1. 生成配置
        std_data_sets = {}
        
        for cfg in cfgs:
            # 2. 加载并格式化原始信息
            # info 是一个列表，包含 [ {question, answer, reasoning_process_main, ...}, ... ]
            info = self._generate_formal_info(cfg)
            
            # 3. 将格式化信息转换为标准子集 (带 prompt)
            # std_subset 是一个列表，包含 [ {gold, reasoning_process_main, round: [...]}, ... ]
            std_subset = self._generate_std_subset(info, cfg)
            
            # 4. 将处理好的数据保存到 .cache 目录中
            cache_path = os.path.join('./.cache', cfg["abbr"]) + f'-{self.split}.jsonl'
            save_to_jsonl(std_subset, cache_path)
            
            # 存储结果
            std_data_sets[cfg["abbr"]] = std_subset
            
        return std_data_sets

    def __len__(self):
        """
        Get the total number of examples in the dataset.
        (获取数据集中样本的总数。)
        
        Returns:
            int: Number of examples (样本数量)
        """
        return len(self.dataset)

    def __getitem__(self, i):
        """
        Get a specific example from the dataset.
        (根据索引获取数据集中的一个特定样本。)
        
        Args:
            i: Index of the example to retrieve (要检索的样本索引)
            
        Returns:
            dict: The example at index i (索引 i 对应的样本)
        """
        return self.dataset[i]