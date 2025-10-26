#!/usr/bin/env python3
# -*- coding: utf-8 -*- # 指定编码为 UTF-8，确保中文注释正确显示

import os
import random
import argparse
from utils import * # 从 utils 模块导入所有内容 (例如: add_budget, token_measure, save_to_jsonl)
from torch.utils.data import Subset
from llm_datasets import * # 从 llm_datasets 模块导入所有内容 (例如: MathBenchDataset, GSM8KZero, GSM8K)
from llm_models import LLMModel # 从 llm_models 模块导入 LLMModel 类
import time
import logging
from evaluator import AccEvaluator # 从 evaluator 模块导入 AccEvaluator 类

# 配置日志记录
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s', # 日志格式
                    datefmt='%m/%d/%Y %H:%M:%S', # 日期格式
                    level=logging.INFO) # 日志级别
logger = logging.getLogger(__name__) # 获取当前模块的 logger 实例


def parse_args():
    """
    解析命令行参数。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", default=None, help="=我们技术的预算令牌 (Token) 限制。")
    parser.add_argument("--do_search", action='store_true', help="是否搜索最佳预算。")
    parser.add_argument("--model", default='gpt-4o-mini', help="指定使用的大语言模型, 例如: yi-lightning, gpt-4o-mini")
    parser.add_argument("--output_path", default='tmp/search_budget/gpt-4o-mini',
                        help="用于保存模型输出的路径。")
    parser.add_argument("--n", default=1, type=int, help="从 LLM 生成的样本数量。")
    parser.add_argument("--start_index", default=0, type=int, help="数据集的起始索引。")
    parser.add_argument("--end_index", default=700, type=int, help="数据集的结束索引。")
    parser.add_argument("--key_index", default=0, type=int, help="API 密钥的索引。")
    parser.add_argument("--data_name", default=None,
                        type=str, help="评估使用的数据集名称。")
                        # --- 请添加下面这行 ---
    parser.add_argument("--reasoning", action='store_true', help="Whether to include reasoning.")
    # --- 添加结束 ---
    return parser.parse_args()


def search_budget(instance, budget, model, evaluator, key='your_api_key'):
    """
    搜索最优的令牌预算，旨在保持预测准确性的同时最小化令牌消耗。
    
    参数:
        instance: 包含 'question' 和 'ground truth' (真实答案) 的字典。
        budget: 初始的令牌预算 (上限)。
        model: LLMModel 类的实例。
        evaluator: AccEvaluator 类的实例，用于检查准确性。
        key: 用于模型访问的 API 密钥 (默认为 'your_api_key')。
        
    返回:
        tuple: (updated_instance, final_budget)
            updated_instance: 原始 instance 字典，增加了预算相关信息。
            final_budget: 搜索到的最优预算值。
    """
    # 评估初始预测是否正确
    # pred_flag = evaluator.evaluate_sample(instance)
    eval_sample = {
        'ground truth': instance['gold'],
        'prediction': instance['prediction']
    }
    pred_flag = evaluator.evaluate_sample(eval_sample)
    upper_bound = budget # 设置预算上限
    pre_token_cost = upper_bound # 记录上一次的令牌消耗，初始为预算上限
    
    # 初始化 instance 中的预算相关字段
    instance['question_budget'] = 'None' # 带有预算提示的问题
    instance['prediction_budget'] = 'None' # 带有预算提示的预测结果
    instance['budget'] = upper_bound # 当前预算
    
    res_budget_list = [upper_bound] # 记录搜索过程中的预算列表
    res_token_list = [] # 记录搜索过程中的令牌消耗列表
    
    # 当预测仍然正确时，继续尝试更低的预算
    while pred_flag:
        # 尝试将预算减半，并构建新的问题
        new_question = add_budget(instance['question'], budget // 2)
        cur_sample = [{'prompt': new_question}]
        
        # 使用新预算查询模型
        cur_answer = model.query(cur_sample, key=key)[0][0]
        cur_token_cost = token_measure(cur_answer) # 计算当前答案的令牌消耗
        res_token_list.append(cur_token_cost) # 记录当前令牌消耗
        
        # 评估新答案是否仍然正确
        pred_flag = evaluator.evaluate_sample({
            'ground truth': instance['ground truth'],
            'prediction': cur_answer
        })
        
        # 进入下一次迭代的条件判断
        # 如果预测仍然正确，并且当前令牌消耗低于上一次的消耗
        if pred_flag and cur_token_cost < pre_token_cost:
            # 更新当前最佳答案和预算
            logger.info(f'搜索预算从 {budget} 到 {budget // 2}。')
            logger.info(f'令牌消耗从 {pre_token_cost} 到 {cur_token_cost}')
            
            instance['question_budget'] = new_question
            instance['prediction_budget'] = cur_answer
            instance['budget'] = budget // 2 # 更新预算为当前值
            budget //= 2 # 预算减半，准备下一次循环
            pre_token_cost = cur_token_cost # 更新上一次的令牌消耗
            res_budget_list.append(budget) # 记录当前预算
        else:
            # 如果预测错误，或者令牌消耗没有减少，则停止搜索
            break
            
    # 记录搜索历史
    instance['budget_list'] = res_budget_list
    instance['token_list'] = res_token_list
    
    # 返回更新后的 instance 和最终找到的预算值
    # 注意：返回的 budget 是最后一次 *成功* 时的预算值 (循环内更新的 instance['budget'])
    # 而循环外的 budget 变量是最后一次 *尝试* 失败前的预算值
    # 此处返回的是循环外的 budget 变量，即最后一次 *成功* 时的预算值的上一级预算
    # (例如，如果 100 成功，50 成功，25 失败，则 instance['budget'] = 50, 此处返回的 budget = 50)
    # 修正：根据循环逻辑，如果 50 成功，则 instance['budget'] = 50, budget //= 2 变为 25
    # 下一轮循环 pred_flag 为 False 或 cur_token_cost >= pre_token_cost，break
    # 此时返回的 budget 是 25。而 instance['budget'] 中保存的是 50。
    # 最终返回的 budget 是导致搜索停止的预算值（或其减半值）
    # 实际返回的应该是最后一次成功的预算，即 instance['budget']。
    # *** 原始代码返回的是 budget，这似乎是最后一次尝试的预算值（或导致停止的值）。 ***
    # *** 为了忠实于原始代码，我们返回 budget。 ***
    # *** 重新审视逻辑：如果 50 成功，instance['budget']=50, budget=25, pre_token=cost(50)。
    #     下一轮尝试 budget=12, cur_answer=model(12), pred_flag=eval(12)。
    #     如果 pred_flag=False，break。返回 instance 和 budget=25。
    #     如果 pred_flag=True 且 cost(12) < cost(50)，
    #         logger(25 -> 12), logger(cost(50) -> cost(12))
    #         instance['budget']=12, budget=12, pre_token=cost(12)
    #     下一轮尝试 budget=6...
    #     所以，返回的 budget 是 *最后一次成功预算* 除以 2 之后的值。
    #     而 instance['budget'] 中保存的才是 *最后一次成功* 的预算值。
    #     调用者似乎更关心 instance['budget']。
    #     *** 根据函数调用处的日志，`logger.info("Updating Budget: {}/{}.".format(budget, budget_upper_bound))`
    #     *** 表明返回的 `budget` 确实是最终预算值。
    #     *** 再次审视：当 pred_flag=False 时 break，此时的 budget 是上一次成功预算 // 2。
    #     *** 例如 50 成功 -> instance['budget']=50, budget=25。
    #     *** 下一轮尝试 12 (budget // 2)。如果失败 (pred_flag=False)，break。
    #     *** 此时 budget = 25。所以返回的是上一次成功的预算值 50 对应的 budget 变量值 25。
    #     *** 不对，当 50 成功时，instance['budget'] = 50, budget //= 2 (变为 25), pre_token_cost 更新。
    #     *** 下一轮循环 while(True)，尝试 budget // 2 (即 12)。
    #     *** 评估 pred_flag(12)。
    #     *** 假设 pred_flag(12) = False。进入 else -> break。
    #     *** 此时 budget 仍然是 25。函数返回 (instance, 25)。
    #     *** 但 instance['budget'] 已经被更新为 50。
    #     *** 所以，返回的 budget 是 *导致* 失败的那个预算级别 (25)，而 instance['budget'] 是最后一个成功的预算 (50)。
    #     *** 让我们看 main 函数中的日志：
    #     *** `logger.info("Updating Budget: {}/{}.".format(budget, budget_upper_bound))`
    #     *** 这里的 budget 是 search_budget 返回的第二个值。
    #     *** `logger.info("Updating Token costs: {}/{}."
    #     *** .format(token_measure(new_instance['prediction_budget']), budget_upper_bound))`
    #     *** 这里的 new_instance['prediction_budget'] 是基于 new_instance['budget'] (即最后一个成功预算) 得到的。
    #     *** 这说明 `budget` (返回的) 和 `new_instance['budget']` (实例内的) 可能不同。
    #     *** 结论：函数返回的 `budget` 是最后一次成功预算减半后的值（即首次尝试失败的预算基准值）。
    #     *** 而 `instance['budget']` 保存的是最后一次成功的预算值。
    
    return instance, budget


def main():

    args = parse_args() # 解析命令行参数
    args.do_search = True # 强制设置为执行搜索
    args.output_path = os.path.join(args.output_path, 'searcged_budget.jsonl') # 修正：拼写错误 searcged -> searched
    logger.info(f'保存到 {args.output_path}')

    # --- 数据集加载 ---
    if 'math' in args.data_name:
        if args.data_name == 'math':
            dataset = MathBenchDataset(args, with_reasoning=args.reasoning, budget=args.budget, cache=False)
        else:
            dataset = MathBenchDataset(args, with_reasoning=args.reasoning, budget=args.budget,
                                       name=args.data_name, cache=False)
    elif args.data_name == 'GSM8K-Zero':
        dataset = GSM8KZero(args, with_reasoning=args.reasoning, budget=args.budget,
                            name=args.data_name, cache=False)
    elif args.data_name == 'GSM8K':
        dataset = GSM8K(args, with_reasoning=args.reasoning, budget=args.budget,
                        name=args.data_name, cache=False)
    elif args.data_name == 'GSM8K-Test':
        # 加载 GSM8K 测试集
        dataset = GSM8K(args, with_reasoning=args.reasoning, budget=args.budget,
                        name=args.data_name, cache=False, split='test')                    
    else:
        dataset = None
        ValueError(f"不支持的数据集: {args.data_name}")
    # ---------------------

    model = LLMModel(args) # 初始化 LLM 模型
    
    # API 密钥管理
    keys = {
        'yi-lightning': ['your_api_key', 'your_api_key'],
        'gpt-4o-mini': ['your_api_key', 'your_api_key'],
        'gpt-4o-2024-05-13': ['your_api_key', 'your_api_key'],
    }
    # key = keys[args.model][args.key_index] # 选择当前使用的 API 密钥
    key = None # 默认为 None
    if not model.local: # 检查模型是否为本地模型
        # 仅在模型不是本地模型时 (例如 gpt-4o-mini)，才获取 API 密钥
        if args.model not in keys:
             logger.error(f"未在 keys 字典中找到模型 '{args.model}' 的 API 密钥配置。")
             exit() # 如果是远程模型但没有 key，则退出
        key = keys[args.model][args.key_index]
    
    res_budget = [] # 用于存储所有样本的搜索结果
    logger.info("=" * 30 + 'Searching' + "=" * 30 + '\n') # 日志：开始搜索
    
    if args.end_index is None:
        args.end_index = len(dataset) # 如果未指定结束索引，则默认为数据集大小
        
    # --- 预算搜索 (do_search = True) ---
    if args.do_search:
        evaluator = AccEvaluator(dataset) # 初始化评估器
        for idx, instance in enumerate(dataset): # 遍历数据集
            if args.start_index <= idx < args.end_index: # 只处理指定索引范围内的数据
                logger.info('=' * 30 + f"Step: {idx + 1} / {len(dataset)}" + '=' * 30)
                
                # 评估原始预测（不带预算）是否正确
                # pred_flag = evaluator.evaluate_sample(instance)
                eval_sample={
                    'ground truth': instance['gold'],
                    'prediction': instance['prediction']
                }
                pred_flag = evaluator.evaluate_sample(eval_sample)
                if not pred_flag:
                    logger.info("原始预测错误，跳过此样本。")
                    continue # 如果原始预测不正确，则跳过预算搜索
                    
                target_pred = instance['prediction'] # 获取原始预测
                budget_upper_bound = token_measure(target_pred) # 使用原始预测的令牌数作为预算上限
                
                # 执行预算搜索
                new_instance, budget = search_budget(instance, budget_upper_bound,
                                                     model, evaluator, key=key)
                
                # 记录搜索结果
                # `budget` 是 search_budget 返回的最后一次尝试的预算值 (例如 25)
                # `new_instance['budget']` 是最后一次成功的预算值 (例如 50)
                # `new_instance['prediction_budget']` 是预算为 50 时的预测
                logger.info("更新的预算 (最后成功值): {} / (上限) {}."
                            .format(new_instance['budget'], budget_upper_bound))
                logger.info("更新的令牌消耗 (基于最后成功预算): {} / (上限) {}."
                            .format(token_measure(new_instance['prediction_budget']), budget_upper_bound))
                
                res_budget.append(new_instance) # 将更新后的 instance 添加到结果列表
                save_to_jsonl(res_budget, args.output_path) # 保存当前所有结果到 jsonl 文件
                
    # --- 备用逻辑 (如果 do_search = False) ---
    # 这部分逻辑似乎是用于测试预算减半一次的效果，而不是完整的二分搜索
    else:
        evaluator = AccEvaluator(dataset)
        for idx, instance in enumerate(dataset):
            if (idx + 1) >= 1: # (这个条件似乎总是满足，除非数据集为空)
                logger.info('=' * 30 + f"Step: {idx + 1} / {len(dataset)}" + '=' * 30)
                
                pred_flag = evaluator.evaluate_sample(instance) # 评估原始预测
                if not pred_flag:
                    logger.info("原始预测错误，跳过此样本。")
                    continue # 原始预测错误则跳过
                    
                target_pred = instance['prediction']
                budget_upper_bound = token_measure(target_pred) # 预算上限
                
                # 只尝试一次预算减半
                new_question = add_budget(instance['question'], budget_upper_bound // 2)
                cur_sample = [{'prompt': new_question}]
                cur_answer = model.query(cur_sample, key=key)[0][0]
                cur_token_cost = token_measure(cur_answer)
                
                # 评估减半后的预测
                pred_flag = evaluator.evaluate_sample({
                    'ground truth': instance['ground truth'],
                    'prediction': cur_answer
                })
                
                if pred_flag: # 如果减半后仍然正确
                    # 记录减半后的结果
                    instance['question_budget'] = new_question
                    instance['prediction_budget'] = cur_answer
                    instance['budget'] = budget_upper_bound // 2
                    logger.info("更新的令牌消耗 (减半后): {} / (上限) {}."
                                .format(cur_token_cost, budget_upper_bound))
                    res_budget.append(instance)
                    save_to_jsonl(res_budget, args.output_path) # 保存


if __name__ == "__main__":
    main() # 执行主函数