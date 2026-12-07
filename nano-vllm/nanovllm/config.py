# 此处config是为了映射模型文件夹中config文件
import os
# python的标准库
from dataclasses import dataclass
# 用的是transformer里面的
from transformers import AutoConfig

# python的class对应的实例可以随时添加新的属性
# config.b = value 是对类进行修改
# text=config text.b = value 是对实例进行修改
# 对于前者的修改 相当于是对默认值的修改 后者的修改是只对示例自己对应的属性的值的修改
# slots=True后 
# 在对实例进行修改的时候 只能是对class中本身有的属性的值进行修改
# 而不能对当前的实例的属性进行添加 比如可以读到max_num_seqs 但是不可能读到hello
# 总而言之 允许修改已有的实例字段，但不能临时给实例添加新属性
@dataclass(slots=True)
class Config:
    # str表示model这个变量期望收到的变量类型 不是默认值 必须要传进去一个参数
    # model: str 这种写法是字段声明 等价写法是self.model=Model
    model: str
    # 调度器(scheduler)单步可以安排处理的token总预算
    # generate一次可以提交多个请求 engine通过step() 让scheduler决定当前选哪些请求 各处理多少token 再交给ModelRunner执行
    # 所有并行seq加一块的prompt+generate的
    max_num_batched_tokens: int = 16384
    # 单步调度的并行序列数量上限
    max_num_seqs: int = 512
    # 引擎设置的单条序列总长度上限
    # prmopt+generate产生的总token的数量
    # 单步 引擎的一轮计算
    # 单条 一个请求
    max_model_len: int = 4096
    # 估算可分配多少 KV cache 时使用的显存预算比例
    gpu_memory_utilization: float = 0.9
    # 张量并行规模
    tensor_parallel_size: int = 1
    # 引擎使用 CUDA Graph 与否
    # false的时候是打开cuda graph
    enforce_eager: bool = False
    # 习惯性的对模型的路径进行初始化 后面也加载了 所以不重要
    hf_config: AutoConfig | None = None
    # 结束 token ID 的占位值 引擎加载 tokenizer 后 会用分词器的 eos_token_id 填上
    eos: int = -1
    # KV块是存储单位 其中的元素是token位置
    # 此处表示一个KVBlock有256个token位置 每个位置保存对应的KV数据
    kvcache_block_size: int = 256
    # model_runner里面会配置
    # KVBlock的数量
    num_kvcache_blocks: int = -1
    # 此处类的__init__ 由dataclass生成完了
    # 此处是dataclass手动init的部分 
    # 每次创建 Config 实例时执行的方法
    def __post_init__(self):
        # 检查传入路径是否是一个存在的目录
        assert os.path.isdir(self.model)
        # 检查块大小能否被 256 整除
        assert self.kvcache_block_size % 256 == 0
        # 检查张量并行规模的取值范围
        assert 1 <= self.tensor_parallel_size <= 8
        # 读取本地模型目录里的配置
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 取引擎设定值和模型位置上限中较小的那个
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
