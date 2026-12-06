# scheduler的作用是 决定这轮算哪些 seq，以及在 BlockManager 的账本上给它们登记逻辑 KV 块号
# 具体职责： 
# 在每个 step() 开始前，在显存块上限、序列数上限和 token 预算三重约束下，
# 决定“本轮算哪些请求、每条算几个 token、属于 Prefill 还是 Decode
# deque是双端队列
from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        # 此处同步config的参数
        # 三个硬约束
        # max_num_seqs 单步并行提问的数量->chat
        # max_num_batched_tokens：单步的token上限->token
        # block_manager 空闲块数量->显存
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # 状态队列
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
    # 判断是否完成运行
    def is_finished(self):
        return not self.waiting and not self.running
    
    # 池子里面添加seq
    def add(self, seq: Sequence):
        self.waiting.append(seq)

    # 
    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        # waiting 空了，或者本轮已选中的请求数达到
        # 整个循环没看到就是把数据填入模型 感觉都是在进行分配内存之类的 哪里开始模型数据的导入呢
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            # 这里是在判断什么 是在判断是完整的kvblock还是什么
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 这里是在判断什么 判断剩余的token小于允许的每个batch允许的token数吗
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            # seq.table这个是在判断是否存在吗 但是本身seq不就是有table这个属性吗
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            # 为什么这里要有这样的比较
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            # 增加每批处理的token吗
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # 状态切换 针对枚举体
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            # 显存冲突的时候的处理
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    # 显存冲突的时候
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    # 不懂这个模块
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
