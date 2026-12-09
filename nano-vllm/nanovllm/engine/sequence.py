# 复制函数
# 因为C++的赋值是会分配新的空间 而python是用指针指向一个地址块
# 所以如果希望能分配新的空间 可以直接用copy而不是等号
# copy相当于就是打包好了的分配空间和指针指向 用起来更方便
from copy import copy
# 枚举器
# auto用来给enum进行编号
from enum import Enum, auto
# count是无限增加计数器
from itertools import count

from nanovllm.sampling_params import SamplingParams

# 枚举状态
# Enum表示继承父类
class SequenceStatus(Enum):
    # 等待
    # 请求刚进来 还在排队 等待完整KV block
    WAITING = auto()
    # 生成 
    # 拿到了所需的 KV 块
    RUNNING = auto()
    # 释放
    # 请求生成结束 把占用的 KV Block还回去 把结果返回给用户
    FINISHED = auto()


class Sequence:
    # 定义一个KVBlock的Size
    # 命名的时候
    # 无下划线是公开属性
    # 单下划线是私有属性 但是可以强制更改
    # 双下划线是会自动在属性前面添加className
    # 防止继承时父类和子类用了同名内部属性而互相覆盖
    block_size = 256
    # 自动分发seq_id
    # 每次class分配一个seq 就会全局自动分发一个seq_id
    # 全局唯一且严格递增的整数ID
    counter = count()
    # 冒号用于表示期望接收的类型
    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # counter分配的id
        self.seq_id = next(Sequence.counter)
        # 初始seq状态是waitting
        self.status = SequenceStatus.WAITING
        # 保存整条序列的 token ID（输入 prompt + 后续生成的 token）
        # 用于 最终截取生成部分交给 tokenizer.decode 转回文字、前缀缓存按块算哈希、以及被抢占后重算
        # 这里输入输出直接放到一块的原因就是
        # 而是显存块不够触发抢占时，靠保存完整的“输入 + 已生成输出”
        # 能用一次低代价的并行 Prefill（甚至命中残留前缀缓存）无损续上
        # 不用丢掉已生成的内容重头再来
        self.token_ids = copy(token_ids)
        # 单独记一下当前最后一个 toke
        # 原因是 Decode 阶段每步只需要把“最新那1个token喂给模型 来计算新的Q
        # 方便model_runner进行prepare_decode->input_ids
        self.last_token = token_ids[-1]
        # 当前的总token数量 prompt+completion所有的token
        # 对maxtoken以及多卡反序列化的时候有用
        self.num_tokens = len(self.token_ids)
        # 原始prompt输入
        self.num_prompt_tokens = len(token_ids)
        # 已经有 KV Cache 计算好并存在显存里的 token 数 针对本seq
        # 因为本身模型是前向的 所以只要知道当前的位置
        # 模型会直接跳到 num_cached_tokens 这个下标开始继续 Prefill
        # 用于前缀缓存 以及命中
        # 一般用于两种情况
        # 1 多用户的时候的同一prompt 或者问答了相同的问题
        # 2 同一用户对同一问题的反复提问 已有的answer和prompt反复填入context
        # 对于大厂来说此处复用主要场景
        # 公共 System Prompt + 固定 Skill/工具定义 + 多轮对话历史
        self.num_cached_tokens = 0
        # 调度器实际安排本步要计算多少token  针对chunked prefill的情况
        # 当前这一步计划计算的token数量
        # prefill是变化的 decode是固定1
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        # KVcashe在KVblock的映射表 在model_runner的allocate_kv_cache中
        # 整体分配的时候是物理块进行分割 
        # 也就是说对于整个seqs是物理块 
        # 然后分割给各个seq 
        # 每个seq自己内部按顺序有自己的逻辑块 所以需要block_table进行逻辑和物理进行一一对应
        self.block_table = []
        # 针对采样部分的设置 详见sampling_params.py文件
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
    # 魔术方法
    # 当前序列长度
    def __len__(self):
        return self.num_tokens
    # 用于切片
    def __getitem__(self, key):
        return self.token_ids[key]
    # @property 把一个方法伪装成普通属性来读取 即访问时不用加小括号 ()
    # 外面不能直接赋值修改 永远不会过期/不同步
    @property
    # 判断是否结束 针对EOF和max_token的截止
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED
    
    @property
    # 新生成多少token 针对max_token的强制停止
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    # 切分生成的token 因为总token是prompt+answer
    # 用于显示prompt部分
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    # 用于显示answer部分
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]
    
    # KVBlock计算部分
    @property
    # 此处是pagedattention 不按照maxtoken直接分配所有的显存 
    # 而是随着token数量逐渐分配新的token块
    # 当遇到preempt的时候会采取下面四个步骤
    # 场景：总共 2 块，A 占 1 块、B 占 1 块，A 写满 256 后要第 2 块
    # 调度器在 Decode 阶段给 A 分配新块时，发现 can_append(A) 为 False（空闲块是 0）；
    # 调度器不会干等，而是直接把后来的 B 踢回 waiting 队列，并立刻收回 B 占着的那 1 块显存；
    # A 马上拿到这 1 块，用满 2 块顺利跑完并结束，把 2 块显存全部归还；
    # 随后 B 再从 waiting 队列回来，靠着之前保留的完整 token_ids 重新 Prefill 恢复进度，接着跑完。
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size
    
    @property
    # 查看最后一个block占用了多少的token位置 
    # 注意空block和满block求余都是0 所以下面有-1处理
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    # 按blockSize切块 然后返回对应块的tokenId的列表
    # 返回的是对应的逻辑块的所有token 方便后面计算hash值
    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    # 维护最新token的状态
    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
    
    # infra优化
    # 单卡的时候不用考虑 一般用于处理张量并行
    # 张量并行就是 把模型每一层里的权重矩阵切开分给多张显卡，让多张卡同时合力算同一层、处理同一条请求
    # 引擎、模型层、计算算子、通信算子 四层协作
    # 引擎层 拉进程、绑显卡、同步派活
    # 模型层 切权重、插通信点
    
    # python内置钩子方法 pickle协议
    # 需要序列化和反序列化的原因： python的对象是以地址的形式进行存储的 
    # 直接传输地址 通信负担过大 不能传“由内存地址组成的结构” 
    # 必须把指针背后真正的数值全部挖出来 组装成一整条连续 自包含的数据流再传
    
    # 全局解释器锁 同一个进程只能有一个线程真正执行python代码
    # 所以用多进程代替多线程
    
    # 序列化 把内存里的 Python 对象转换成一串字节流（bytes）以便写入文件 通过网络发送或放进进程间共享内存。
    # 决定“要把这个对象的哪些数据打包出去”
    def __getstate__(self):
        # 判断是prefill还是decode阶段
        last_state = self.last_token if not self.is_prefill else self.token_ids
        # 返回的是一个tuple
        return (self.num_tokens, 
                self.num_prompt_tokens, 
                self.num_cached_tokens, 
                self.num_scheduled_tokens, 
                self.block_table, last_state)
    # 反序列化 把字节流重新还原成内存里的 Python 对象
    # 拿到刚才打包的数据 state 后，怎样恢复成对象属性”
    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        # 利用接收的类型来判断是decode还是prefill
        # prefill阶段last_state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        # decode阶段 lasttoken
        else:
            self.token_ids = []
            self.last_token = last_state
