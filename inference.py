import os
import argparse
from utils import * # 导入自定义的工具函数
from llm_datasets import GSM8KZero, GSM8K, GPQA, MathBenchDataset  # 导入不同数据集的类
from llm_models import LLMModel  # 导入模型管理的类
import time
import logging
from evaluator import AccEvaluator  # 导入评估器，用于计算准确率

# 配置日志记录器，用于在控制台输出程序运行信息
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)




def prepare_data(args):
    """
    根据命令行参数准备和加载相应的数据集。
    
    Args:
        args: 命令行参数对象，包含:
            data_name: 要加载的数据集名称
            reasoning: 是否在提示中包含推理步骤
            budget: 用于响应的Token预算
            
    Returns:
        返回一个实例化的数据集对象，如果数据集名称不支持则返回None
    """
    # 根据 data_name 参数选择并初始化对应的数据集类
    if 'math' in args.data_name:
        if args.data_name == 'math':
            # 加载 MathBench 数据集（主版本）
            dataset = MathBenchDataset(args, with_reasoning=args.reasoning, budget=args.budget, cache=False)
        else:
            # 加载 MathBench 数据集（特定子集）
            dataset = MathBenchDataset(args, with_reasoning=args.reasoning, budget=args.budget,
                                       name=args.data_name, cache=False)

    elif args.data_name == 'GPQA':
        # 加载 GPQA 数据集
        dataset = GPQA(args, with_reasoning=args.reasoning, budget=args.budget,
                       name=args.data_name, cache=False)
    elif args.data_name == 'GSM8K-Zero':
        # 加载 GSM8K-Zero 数据集（零样本）
        dataset = GSM8KZero(args, with_reasoning=args.reasoning, budget=args.budget,
                            name=args.data_name, cache=False)
    elif args.data_name == 'GSM8K-Train':
        # 加载 GSM8K 训练集
        dataset = GSM8K(args, with_reasoning=args.reasoning, budget=args.budget,
                        name=args.data_name, cache=False, split='train')
    elif args.data_name == 'GSM8K-Test':
        # 加载 GSM8K 测试集
        dataset = GSM8K(args, with_reasoning=args.reasoning, budget=args.budget,
                        name=args.data_name, cache=False, split='test')
    else:
        # 如果数据集名称不支持，则报错
        dataset = None
        ValueError(f"不支持的数据集: {args.data_name}")
    return dataset


def data2list(dataset):
    """
    将数据集对象转换为两个列表：一个用于模型输入（样本），一个用于比对答案（真实标签）。
    
    Args:
        dataset: 要转换的数据集对象
        
    Returns:
        一个元组 (sample_list, gt_list)，其中:
            sample_list: 包含了所有提示（prompt）字符串的列表
            gt_list: 包含了所有真实答案（ground truth）的列表
    """
    sample_list = []
    gt_list = []
    # 遍历数据集中的每一个样本
    for idx, instance in enumerate(dataset):
        cur_sample = instance['round']  # 提取对话轮次信息
        ground_truth = instance['gold']  # 提取标准答案
        sample_list.append(cur_sample[0]['prompt'])  # 将第一个提示作为模型输入
        gt_list.append(ground_truth)  # 添加标准答案
    return sample_list, gt_list


def inference_local(args, dataset, model, evaluator):
    """
    使用本地模型（例如通过vLLM加载的Hugging Face模型）进行推理。
    
    Args:
        args: 命令行参数
        dataset: 用于推理的数据集
        model: 本地大语言模型实例
        evaluator: 用于计算准确率的评估器实例
        
    函数会计算并打印准确率、平均Token成本等指标。
    """
    acc_num = 0  # 答对的样本数量
    token_num = 0  # 总Token消耗
    results = []  # 存储所有结果
    start_time = time.time()  # 记录开始时间
    logger.info("=" * 30 + '开始请求本地模型' + "=" * 30 + '\n')
    
    # 将数据集对象转换为列表形式，方便进行批处理
    logger.info(f"数据集大小: {len(dataset)}")
    sample_list, gt_list = data2list(dataset)
    # 根据命令行参数指定的起始和结束索引，对数据进行切片，方便测试部分数据
    sample_list, gt_list = sample_list[args.start_index:args.end_index], gt_list[args.start_index:args.end_index]
    
    # 核心步骤：调用模型的批量查询方法，一次性处理所有样本
    pred_list = model.query_batch(sample_list)
    
    # 确保输入、输出和标准答案的数量一致
    assert len(sample_list) == len(gt_list) == len(pred_list)
    
    # 遍历所有预测结果，进行评估和保存
    for i in range(len(pred_list)):
        results.append({
            "ground truth": gt_list[i],
            "question": sample_list[i],
            "prediction": pred_list[i],
        })
        # 调用评估器判断当前样本是否回答正确
        acc_num += evaluator.evaluate_sample(results[-1],
                                              cloze=('cloze' in args.data_name) or (
                                                      args.data_name in ['GSM8K', 'GSM8K-Zero']))
        # 统计Token数量
        token_num += token_measure(pred_list[i])
    
    # 打印最终结果
    logger.info(f'准确率: {100 * acc_num / len(results):.2f}%')
    logger.info(f'平均Token成本: {token_num / len(results):.2f}')
    save_to_jsonl(results, args.output_path)  # 将详细结果保存到文件
    logger.info(f'总耗时: {time.time() - start_time}')


def inference_api(args, dataset, model, evaluator, key):
    """
    使用API模型（例如 GPT-4, Claude）进行推理。
    
    Args:
        args: 命令行参数
        dataset: 用于推理的数据集
        model: API大语言模型实例
        evaluator: 用于计算准确率的评估器实例
        key: 用于访问API的密钥
    """
    acc_num = 0
    results = []
    start_time = time.time()
    logger.info("=" * 30 + '开始请求API模型' + "=" * 30 + '\n')
    if args.end_index is None:
        args.end_index = len(dataset)
    
    # API模型通常不支持高效的批处理，所以逐个样本进行处理
    for idx, instance in enumerate(dataset):
        if args.start_index <= idx < args.end_index:
            cur_sample = instance['round']
            ground_truth = instance['gold']
            logger.info('=' * 30 + f"处理样本: {idx + 1} / {args.end_index}" + '=' * 30)
            logger.info(f"问题: {cur_sample[0]['prompt']}")
            
            # 核心步骤：调用模型的查询方法，处理单个样本
            pred = model.query(cur_sample, key=key)
            
            # 保存结果
            results.append({
                "ground truth": ground_truth,
                "question": cur_sample[0]['prompt'],
                "prediction": pred[0][0],
            })
            
            # 实时评估并打印当前准确率
            acc_num += evaluator.evaluate_sample(results[-1],
                                                  cloze=('cloze' in args.data_name) or (
                                                          args.data_name in ['GSM8K', 'GSM8K-Zero']))
            logger.info(f'当前准确率: {acc_num / len(results)}')
            
            # 每处理一个样本就保存一次，防止中途出错导致结果丢失
            save_to_jsonl(results, args.output_path)
            logger.info(f'已耗时: {time.time() - start_time}')


def parse_args():
    """
    解析从命令行传入的参数。
    """
    parser = argparse.ArgumentParser()
    # --- 模型与数据相关参数 ---
    parser.add_argument("--model", default='DeepSeek-R1-Distill-Qwen-1.5B', help="指定要使用的模型名称。")
    parser.add_argument("--data_name", default='GSM8K-Zero', type=str, help="指定要评测的数据集名称。")
    
    # --- 推理控制参数 ---
    parser.add_argument("--batch_size", default=64, type=int, help="本地模型进行批量推理时的批次大小。")
    parser.add_argument("--n", default=1, type=int, help="让LLM为每个问题生成n个答案。")
    parser.add_argument("--start_index", default=0, type=int, help="从数据集的哪个索引开始处理。")
    parser.add_argument("--end_index", default=None, type=int, help="处理到数据集的哪个索引结束。")
    
    # --- 功能开关与配置 ---
    parser.add_argument("--reasoning", action='store_true', help="是否在提示中加入“引导推理”的指令。")
    parser.add_argument("--budget", default=None, help="Token预算，用于控制生成长度或其它技术。")
    parser.add_argument("--key_index", default=1, type=int, help="使用哪个API密钥（如果提供了多个）。")
    
    # --- 文件路径 ---
    parser.add_argument("--output_path", default='./tmp', help="保存模型输出结果的路径。")
    
    return parser.parse_args()


def main():
    # 1. 解析命令行参数
    args = parse_args()
    
    # 2. 构造输出文件的完整路径，方便按模型和数据集进行归档
    args.output_path = os.path.join(args.output_path, args.model, args.data_name)
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    args.output_path = os.path.join(args.output_path,
                                    'output_with_reasoning.jsonl'
                                    if args.reasoning else 'output_without_reasoning_new_prompt.jsonl')
    logger.info(f'结果将保存至: {args.output_path}')
    
    # 3. 判断是使用本地模型还是API模型
    #    这里的逻辑是，如果模型名称包含特定关键词，则认为是本地模型
    args.local = (args.model in ['Llama-3.1-8B-Instruct']) or 'Qwen' in args.model or 'Baichuan' in args.model or 'Hunyuan' in args.model or 'DeepSeek' in args.model
    
    # 准备API密钥（仅在调用API模型时使用）
    keys = {
        'yi-lightning': ['your_api_key', 'your_api_key'],
        'gpt-4o-mini': ['your_api_key', 'your_api_key'],
        'gpt-4o-2024-05-13': ['your_api_key', 'your_api_key'],
    }
    key = keys.get(args.model, [None, None])[args.key_index] if not args.local else None

    # 4. 准备数据集、评估器和模型
    logger.info("准备数据集中...")
    dataset = prepare_data(args)
    logger.info("准备评估器中...")
    evaluator = AccEvaluator(dataset)
    logger.info("准备大语言模型中...")
    model = LLMModel(args)
    
    # 确保结束索引不超出数据集范围
    if args.end_index is None:
        args.end_index = len(dataset)
    args.end_index = min(args.end_index, len(dataset))

    # 5. 根据模型类型，选择不同的推理流程
    if args.local:
        # 如果是本地模型，调用批量推理函数
        inference_local(args, dataset, model, evaluator)
    else:
        # 如果是API模型，调用逐个推理函数
        inference_api(args, dataset, model, evaluator, key)


# 当该脚本被直接执行时，运行main函数
if __name__ == "__main__":
    main()