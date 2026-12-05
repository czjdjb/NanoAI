# 推理引擎的主循环
import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
# sequence记录一条请求的进展
from nanovllm.engine.sequence import Sequence
# scheduler决定处理哪些请求
from nanovllm.engine.scheduler import Scheduler
# runtime实际执行模型计算
from nanovllm.engine.model_runner import ModelRunner

# 是example的LLM类的父类
# 这里不用dataclass因为后面构建会比较复杂
# kwargs是关键字参数
class LLMEngine:
    # kwargs接收到关键字后转化成字典 比如enforce_eager=True会变成两个键值对
    def __init__(self, model, **kwargs):
        # 遍历Config所有字段 然后把每个字段的名字放入一个集合
        # config_fields是一个set 里面装的是各种config里面的参数名字
        # fileds是dataclasses的函数 用来查看dataclass产生的属性
        # class里面的方法（函数）不会被取出来 只会取出其中的属性
        # class里面的东西的名字{属性和字段是一体两面只是写法不一样 方法：函数 声明：默认值}
        # config_fileds是set的原因是因为采用了集合推导式 本身fileds返回的是元组
        # set的特性是里面的元素不会重复 tuple的特性是有顺序 创建后不能替换 添加或者删除元素
        # 列表生成器 [field.name for field in fields(Config)]
        # 集合推导式 {field.name for field in fields(Config)}
        # 字典推导式 {field.name:f.type for field in fields(Config)}
        # 生成器 (field.name for f in fields(Config))
        config_fields = {field.name for field in fields(Config)}
        # 按参数名筛选 只把 Config 声明过的字段传给 config_kwargs
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        # 把筛好的字典展开成关键字参数，创建配置对象
        # 便于统一管理模型的的参数 方便修改
        config = Config(model, **config_kwargs)
        # 对Sequence进行初始化 不是对实例的属性进行修改 此处还没有创建sequence的实例
        # 此处可以看作是对Sequence的实例进行默认值的修改
        Sequence.block_size = config.kvcache_block_size
        # 子进程列表 保存所有的新启动的子进程的对象
        self.ps = []
        # 子进程的唤醒信号
        self.events = []
        # 多进程的管理器
        # linux上启动进程的两种方式
        # fork（默认，直接克隆）
        # spawn（从零重开）
        ctx = mp.get_context("spawn")
        # 对所有的卡循环
        # 多卡的时候主进程再唤醒多个子进程
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        # 对模型进程初始化
        # 与GPU的SIMT不同 这里的所有子进程都需要在后面手动分配任务
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        # 调度器
        self.scheduler = Scheduler(config)
        # 退出的时候自动清理多卡进程和gpu资源（exit函数里面的）
        atexit.register(self.exit)
    # 退出时候的处理
    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()
    # 接收并注册函数
    # 将输入的字符串token化 然后变成seq 最后放入调度器
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
    # 单步推理循环
    # 先进行调度
    def step(self):
        # 选择这一轮要进行计算的名单
        seqs, is_prefill = self.scheduler.schedule()
        # 用来统计本轮用了多少token
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        # 把seq交给model计算一轮
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 对seq状态进行更新
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        # 把输出打包
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        # 返回本轮完成的结果以及 处理的token数
        return outputs, num_tokens
    
    # 判断所有已提交的请求是否全部生成完毕
    def is_finished(self):
        return self.scheduler.is_finished()
    
    # 产生token
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
