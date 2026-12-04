# 一条请求怎么选下一个 token、什么时候停止生成
from dataclasses import dataclass

# dataclass见config中解释
@dataclass(slots=True)
class SamplingParams:
    # 控制采样时的随机程度 1表示保持原来的分布
    temperature: float = 1.0
    # 表示 默认 最多新生成64个token example里面设置256把这个覆盖了
    max_tokens: int = 64
    # 表示模型生成 EOS时，引擎就停止这条请求
    # 如果设置成True的话 引擎就会继续生成 直到到达max_tokens
    ignore_eos: bool = False

    def __post_init__(self):
        # 当tempature=0 的时候 相当于就是取max的贪心算法 这里是不允许用0作为温度的
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
