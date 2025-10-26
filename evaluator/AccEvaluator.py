import logging
import re
from math_verify import parse, verify # 导入一个专门用于验证数学表达式是否等价的库

logger = logging.getLogger(__name__)


class AccEvaluator:
    """
    一个用于评估预测答案与标准答案（ground truth）之间准确性的类。
    能够处理多种格式的答案。
    """

    def __init__(self, dataset=None):
        """
        初始化评估器。
        
        Args:
            dataset: (可选) 需要被评估的数据集。如果为None，之后需要手动设置。
        """
        self.dataset = dataset

    def accuracy(self):
        """
        计算整个数据集的总体准确率。
        
        Returns:
            float: 准确率得分（正确预测数 / 总样本数）
        """
        acc_num = 0
        # 遍历数据集中的每一个样本
        for sample in self.dataset:
            # 调用单个样本的评估函数，累加正确数量
            acc_num += self.evaluate_sample(sample)
        return acc_num / len(self.dataset)

    @staticmethod
    def find_answer(text):
        """
        从模型的文本回复中，提取出选择题的答案选项（A, B, C, 或 D）。
        这是一个静态方法，意味着它可以独立于类的实例被调用。
        
        Args:
            text: 模型的文本回复。
            
        Returns:
            str: 提取出的答案选项 (A, B, C, D)，如果没找到则返回 'None'。
        """
        text = text.strip()
        # --- 启发式规则 1: 优先查找最后一行 ---
        # 很多模型会把最终选项放在回答的最后一行，所以先尝试提取最后一行。
        last_newline_index = text.rfind('\n')
        prediction = text[last_newline_index + 1:]
        
        # --- 启发式规则 2: 如果最后一行太短，则搜索关键词 ---
        # 如果最后一行很短（可能只是一个词），它可能不是答案，所以我们搜索特定短语。
        if len(prediction) < 5:
            search_texts = [
                'the correct answer is',  # 英文关键词
                '答案为选项'                # 中文关键词
            ]
            for search_text in search_texts:
                index = text.find(search_text)
                if index != -1:
                    # 如果找到关键词，就从这个词开始截取后面的文本作为预测部分
                    prediction = text[index:]
                    break

        # --- 最终提取：使用正则表达式从预测部分找到最后一个字母选项 ---
        # 这个正则表达式会匹配所有大写字母 A, B, C, D
        pattern = re.compile(r'[ABCD]')
        matches = pattern.findall(prediction)
        
        if matches:
            # 如果找到一个或多个匹配项，选择最后一个作为最终答案
            # 这样做是为了处理像 "A is incorrect, B is also wrong, the answer is C" 这样的情况
            answer = ''.join(matches)[-1]
        else:
            answer = 'None'

        return answer

    @staticmethod
    def extract_predicted_answer(text):
        """
        从模型的回复中提取数值型或文本型的答案（主要用于填空题，如数学题）。
        
        Args:
            text: 模型的文本回复。
            
        Returns:
            str or None: 提取出的答案字符串，如果没找到则返回 None。
        """
        # --- 规则 1: 优先查找用双中括号括起来的答案，例如 [[16]] ---
        # 这是一种常见的、明确标记最终答案的格式。
        pattern = r"\[\[(.*?)\]\]"
        match = re.findall(pattern, text)
        if match:
            return match[-1] # 返回最后一个匹配项

        # --- 规则 2: 如果没有中括号格式，则使用更通用的正则表达式查找数字 ---
        # 这个正则表达式尝试匹配包含数字、逗号、美元符号等的数值，或者纯整数。
        regex_pattern = "(-?[$0-9.,]{2,})|(-?[0-9]+)"
        # 定义一些需要从提取结果中清除的常见干扰字符
        regexes_to_ignore = [
            ",",       # 移除千位分隔符
            "\\$",     # 移除美元符号
            "(?s).*#### ", # 移除 GSM8K 数据集答案前的 "#### " 标记
            "\\.$"     # 移除末尾的点
        ]
        match = re.findall(regex_pattern, text)
        if match:
            match = match[-1] # 只关心最后一个匹配到的数字
            # re.findall 带有多个捕获组时，结果是元组，需要提取出其中非空的部分
            if isinstance(match, tuple):
                match = [m for m in match if m][0]
            text = match.strip()
            # 循环清理掉所有干扰字符
            for regex in regexes_to_ignore:
                text = re.sub(regex, "", text)
            return text
        else:
            return None

    def evaluate_sample(self, sample, cloze=True):
        """
        评估单个样本的预测是否正确。
        
        Args:
            sample (dict): 一个字典，包含 'ground truth' 和 'prediction' 键。
            cloze (bool): 一个开关，指示这是填空题（True）还是选择题（False）。
            
        Returns:
            bool: 如果预测正确则返回 True，否则返回 False。
        """
        gt = sample['ground truth']   # 标准答案 (Ground Truth)
        pred = sample['prediction'] # 模型的预测输出

        # --- 填空题（如数学计算题）的评估逻辑 ---
        if cloze:
            # 满足以下任一条件即算正确：
            # 1. 精确匹配：提取出的答案字符串与标准答案完全相同。
            # 2. 格式匹配：预测文本中包含了用中括号括起来的标准答案，例如 "[[...]]"。
            # 3. 数学等价：调用外部库 math_verify，判断提取出的答案在数学上是否与标准答案等价（例如 "16" 和 "16.0"）。
            return (gt == self.extract_predicted_answer(pred)) or (f"[[{gt}]]" in pred) \
                   or verify(parse(gt), parse(self.extract_predicted_answer(pred)))
        # --- 选择题的评估逻辑 ---
        else:
            # 优先检查格式匹配，这比提取字母选项更可靠
            if f'[[{gt}]]' in pred:
                return True
            # 如果格式不匹配，则调用 find_answer 提取字母选项进行比较
            choice = self.find_answer(sample['prediction'])
            return choice == gt