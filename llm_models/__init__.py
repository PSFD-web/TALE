from openai import OpenAI  # 导入OpenAI
from google.api_core import retry  # 导入Google API的重试工具
import time  # 导入时间模块
import torch  # 导入PyTorch
import requests  # 导入requests库，用于发送HTTP请求
import google.generativeai as palm  # 导入Google的Generative AI (Palm)
from tqdm import tqdm  # 导入tqdm，用于显示进度条
from utils import * # 从utils模块导入所有内容
import random  # 导入随机模块
from vllm import LLM, SamplingParams  # 从vllm导入LLM和SamplingParams，用于本地模型推理
import logging  # 导入日志模块
import os  # 导入操作系统模块

# 设置环境变量，可能是为了解决xformers的兼容性问题
os.environ["XFORMERS_FORCE_DISABLE_SDPA"] = "1"
# 获取一个logger实例
logger = logging.getLogger(__name__)

# 定义API的基础URL (这里是一个占位符)
API_BASE = "The API BASE"
# Palm API 密钥 (空)
palm_api_key = ''
# Claude API 密钥 (空)
claude_api_key = ""
# 设置模型生成的最大token数量
max_tokens = 1024


class HuggingFaceModel:
    """
    用于本地Hugging Face模型的封装类 (使用vLLM)。
    """
    def __init__(self, args):
        """
        初始化方法。
        Args:
            args: 包含参数的对象 (例如 args.model, args.batch_size)。
        """
        self.args = args
        # self.model_path = f'.cache/{self.args.model}' # 这是原始代码，假设模型在.cache目录
        self.model_path = args.model # 这是你修改后的代码，直接使用args.model作为路径
        # set inference params (设置推理参数)
        # 初始化 vLLM 引擎
        self.llm = LLM(
            model=self.model_path,  # 模型路径
            tokenizer=self.model_path,  # 分词器路径
            max_model_len=2048,  # 模型最大长度
            gpu_memory_utilization=0.5,  # GPU显存使用率
            trust_remote_code=True  # 信任远程代码 (新加的参数)
        )
        logger.info("Model loaded!") # 日志：模型已加载

    def inference(self, cur_sample, n_reasoning_paths):
        """
        对单个样本进行推理。
        Args:
            cur_sample: 当前的样本数据 (通常是一个列表，包含带'prompt'的字典)。
            n_reasoning_paths: 推理路径的数量 (在这个实现中似乎没有用到n，只返回1个结果)。
        Returns:
            一个包含单个结果文本的列表，以及空的n_input, n_output (API模式下才统计)。
        """
        # 定义采样参数
        sampling_params = SamplingParams(
            temperature=0.1,  # 温度
            top_p=0.9,  # Top-p 采样
            max_tokens=max_tokens,  # 最大生成token数
            repetition_penalty=1.2,  # 重复惩罚
        )
        logger.info("Inference processing...") # 日志：推理处理中...
        # 格式化输入提示
        formatted_messages = [
            f"You are a helpful assistant.\nUser: {cur_sample[0]['prompt']}\nAssistant:"
        ]
        # 使用vLLM生成
        outputs = self.llm.generate(formatted_messages, sampling_params)
        n_input, n_output = [], []  # 本地推理不计算token数
        # 返回结果列表
        return [outputs[0].outputs[0].text.strip()], n_input, n_output

    def inference_batch(self, sample_list, n_reasoning_paths):
        """
        对一批样本进行推理。
        Args:
            sample_list: 包含多个prompt字符串的列表。
            n_reasoning_paths: 推理路径的数量 (在这个实现中似乎没有用到n)。
        Returns:
            一个包含所有批量推理结果的列表。
        """
        # 定义采样参数
        sampling_params = SamplingParams(
            temperature=0.1,
            top_p=0.9,
            max_tokens=max_tokens,
            repetition_penalty=1.2,
        )
        logger.info("Inference processing...") # 日志：推理处理中...
        # 批量格式化输入提示
        formatted_messages = [
            f"You are a helpful assistant.\nUser: {sample}\nAssistant:" for sample in sample_list
        ]
        results = [] # 存储结果
        logger.info(f"batch size: {self.args.batch_size}") # 日志：批量大小
        
        # 使用tqdm显示进度条，按batch_size分批处理
        for i in tqdm(range(0, len(sample_list), self.args.batch_size), desc="Processing", unit="batch"):
            batch = formatted_messages[i:i + self.args.batch_size] # 获取当前批次
            outputs = self.llm.generate(batch, sampling_params) # vLLM批量生成
            # 提取每个输出的文本结果
            batch_results = [output.outputs[0].text.strip() for output in outputs]
            results.extend(batch_results) # 将批次结果添加到总结果中
            # logger.info(batch[-1])
            # logger.info(batch_results[-1])
            del outputs # 删除输出以释放显存
            torch.cuda.empty_cache() # 清空CUDA缓存
        
        # 断言：确保结果数量与输入样本数量一致
        assert len(results) == len(sample_list)
        # results = [output[i][0]['generated_text'][-1]['content'] for i in range(len(output))]
        return results

    @staticmethod
    def format_message(message):
        """
        一个静态辅助方法，用于格式化消息 (当前代码中未被使用)。
        """
        formatted_message = ""
        for msg in message:
            role = msg["role"]
            content = msg["content"]
            formatted_message += f"{role}: {content}\n"
        return formatted_message.strip()


def call_gpt(cur_sample, n_reasoning_paths,
             api_key="your_api_key",
             model='gpt-4o-mini'):
    """
    通过API调用类GPT模型 (例如 OpenAI, 或者兼容的第三方API)。
    Args:
        cur_sample: 当前样本。
        n_reasoning_paths: 需要模型生成的回复数量 (参数 'n')。
        api_key: API 密钥。
        model: 模型名称。
    Returns:
        (answers, n_input, n_output): 包含回复列表、输入token数、输出token数。
    """
    while True: # 无限循环，直到请求成功
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}" # 使用Bearer Token进行认证
        }

        # 构建请求体
        data = {
            "model": model,
            "messages": [
                {"role": "system",
                 "content": "You are a helpful assistant." # 系统提示
                 },
                {"role": "user",
                 "content": cur_sample[0]['prompt'] # 用户提示
                 }
            ],
            "max_tokens": max_tokens, # 最大token数
            "seed": 1024, # 随机种子
            "n": n_reasoning_paths # 请求n个回复
        }

        # 发送POST请求到一个自定义的API端点
        response = requests.post("https://aigptx.top/v1/chat/completions", headers=headers, json=data)
        
        if response.status_code == 200: # 如果请求成功
            responses = response.json() # 解析JSON响应
            answers = []
            for i in range(n_reasoning_paths):
                # 假设n>1时，choices[0]也会变化，或者这个API只支持n=1？
                # 注意：标准的OpenAI API会为n>1返回多个choices。这里只取了choices[0]。
                # 如果API确实只返回一个choice，那么n>1时这里会多次添加相同的结果。
                # 修正：标准的OpenAI API返回n个choices，应该遍历 `responses['choices']`
                # 但这里代码是 `responses['choices'][0]`... 
                # 也许这个特定API端点 `aigptx.top` 行为不同，或者这里n=1？
                # 按照代码原意，我们假设它总是取第一个choice
                answers.append(responses['choices'][0]['message']['content'])
            
            # 获取token使用情况
            n_input = responses['usage']['prompt_tokens']
            n_output = responses['usage']['completion_tokens']
            return answers, n_input, n_output
        else: # 如果请求失败
            logger.info(f"Error: {response.status_code} - {response.text}") # 打印错误
            time.sleep(random.uniform(1, 3)) # 随机等待1-3秒后重试


def call_Yi_Lightning(cur_sample, n_reasoning_paths,
                      api_key='your_api_key',
                      model='yi-lightning'):
    """
    通过OpenAI兼容的客户端调用 零一万物 (Yi) 的模型。
    Args:
        cur_sample: 当前样本。
        n_reasoning_paths: 需要模型生成的回复数量 (参数 'n')。
        api_key: API 密钥。
        model: 模型名称。
    Returns:
        (answers, n_input, n_output): 包含回复列表、输入token数、输出token数。
    """
    # 初始化OpenAI客户端，但指定了自定义的 base_url
    client = OpenAI(
        api_key=api_key,
        base_url=API_BASE # 使用全局定义的 API_BASE
    )
    while True: # 循环重试
        try:
            # 调用 chat.completions.create
            responses = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {'role': "system", "content": "You are a helpful assistant."},
                    {'role': "user", "content": cur_sample[0]['prompt']},
                ],
                # stop = stop,
                temperature=0, # 温度设为0，表示确定性输出
                n=n_reasoning_paths, # 请求n个回复
            )
            break # 成功则跳出循环
        except Exception as e: # 捕获异常
            logger.info('Error!', e) # 打印错误
            time.sleep(random.uniform(1, 3)) # 随机等待后重试
    
    answers = []
    # 遍历返回的所有choices (这才是处理n>1的正确方式)
    for i in range(n_reasoning_paths):
        answers.append(responses.choices[i].message.content)
    
    # 获取token使用情况
    n_input = responses.usage.prompt_tokens
    n_output = responses.usage.completion_tokens
    return answers, n_input, n_output


class LLMModel:
    """
    一个统一的模型封装类 (工厂模式)。
    它根据模型名称决定是实例化一个本地模型 (HuggingFaceModel) 还是指定一个 API 调用函数。
    """
    def __init__(self, args):
        self.local = False # 默认不是本地模型
        self.args = args
        
        # 根据模型名称分派
        if 'gpt' in args.model or 'o3' in args.model or 'o1' in args.model:  # OpenAI models
            self.model = call_gpt # 将 self.model 设置为 call_gpt 函数
        elif 'yi' in args.model:
            self.model = call_Yi_Lightning # 将 self.model 设置为 call_Yi_Lightning 函数
        elif 'Qwen' in args.model or 'DeepSeek' in args.model or 'Llama' in args.model or 'Hunyuan' in args.model or 'Baichuan' in args.model:
            # 如果是这些本地模型
            self.model = HuggingFaceModel(args=args) # 实例化 HuggingFaceModel
            self.local = True # 标记为本地模型
        else:
            # 不支持的模型
            raise NotImplementedError

    def query_batch(self, sample_list):
        """
        调用本地模型的批量推理方法 (仅本地模型支持)。
        """
        # return self.model.inference_batch_new(sample_list, self.args.n)
        return self.model.inference_batch(sample_list, self.args.n)

    def query(self, sample, key='your_api_key'):
        """
        统一的查询接口。
        它会检查模型是本地还是API，并调用相应的方法。
        """
        if self.local:
            # 如果是本地模型，调用 HuggingFaceModel 实例的 inference 方法
            return self.model.inference(sample, n_reasoning_paths=self.args.n)
        else:
            # 如果是API模型，直接调用 self.model (它是一个函数, 如 call_gpt)
            return self.model(sample, n_reasoning_paths=self.args.n,
                              api_key=key, model=self.args.model)