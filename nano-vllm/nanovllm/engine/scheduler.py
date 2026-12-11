# scheduler的作用是 决定这轮算哪些 seq，以及在 BlockManager 的账本上给它们登记逻辑 KV 块号
# 具体职责： 
# 在每个 step() 开始前，在显存块上限、序列数上限和 token 预算三重约束下，
# 决定“本轮算哪些请求、每条算几个 token、属于 Prefill 还是 Decode
# 因为整体工作就是记录几个计算池在不同阶段下的变化 所以计算量不大 用串行足够
# deque是双端队列
# 调度的时候以seq调度 分配的时候以block分配
# scheduler只负责管 Sequence 的状态和元数据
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
        # 状态队列 一般情况是右进左出
        # 常规情况的状态池是不会冲突的 池中的每个block分配给一个seq之后
        # 就不会分配给别的seq了 所以只需要查阅每个seq的block_table就可以知道自己的KV
        # 唯一特例就是缓存命中（Prefix Cache完全相同）才会共用
        
        # 缓存中的资源是以seq作为一个资源单元的
        # waitting里面的都是等待prefill的
        self.waiting: deque[Sequence] = deque()
        # running 队列 全是已经完成 Prefill 正在等下一步 Decode 逐字生成的请求
        self.running: deque[Sequence] = deque()
    # 判断是否完成运行
    def is_finished(self):
        return not self.waiting and not self.running
    
    # 池子里面添加seq
    def add(self, seq: Sequence):
        self.waiting.append(seq)

    # 优先prefill 假如当前被token预算卡住 无法一次prefill则跳过当前step
    # 等待下一step继续先填充 全部填充完后才从running中取数据来decode
    # 如果是显存不够用 则利用连续批处理 当前的其中一个块计算完则立刻给新的还没有prefill的块用
    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        # waiting 空了，或者本轮已选中的请求数达到
        # 整个循环没看到就是把数据填入模型 感觉都是在进行分配内存之类的 哪里开始模型数据的导入呢
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            # remaining相当于就是当前step的剩余可以用的token额度
            remaining = self.max_num_batched_tokens - num_batched_tokens
            # 用完额度就不需要继续填充了
            if remaining == 0:
                break
            # 初始的时候block_table是空的
            # 当刚开始或者重排的时候 block_table是空的 走if线
            # block_table是list index对应的是逻辑块号
            # 因为当对话多的时候 显存物理空间不够用 因此块会复用 逻辑块会对应到不连续/不同的物理块
            if not seq.block_table:
                # 注意：此处检查的是“当前空闲的 KV 块” 针对C区
                # 看够不够放下这条请求所需的全部 KV Cache
                # 即使 KV 块够放整条 prompt，前向计算时还会产生临时激活显存（如 MLP中间张量）
                # 受单步 token 预算（max_num_batched_tokens）限制
                # 超长 prompt 才需要分多个 step 陆续 Prefill
                # 主要处理的是B区不够的问题
                num_cached_blocks = self.block_manager.can_allocate(seq)
                # 显存不够分配了就退出了
                if num_cached_blocks == -1:
                    # 让还没有prefill的对话继续waitting
                    # 此次step只运行这些已经prefill的部分
                    # 利用waitting记录剩余的请求池
                    break
                # num_token是当前seq在当前step还需要多少额度
                # remaining是当前step总共还剩多少额度
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 此处是在判断当前剩余的允许prefill的空间是否允许一个对话的所有prompt
            # 并且不是当前step的首次回答（因为首次回答的时候 每次step的scheduled_seqs是空的）
            # 是否可以完全输入 如果不行的话 那么就不继续填充了 直接break
            if remaining < num_tokens and scheduled_seqs: 
                break
            # 前面只是检查看能否分配 此时才开始真正的开始分配
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            # 当只有首次回答就直接超出了maxtoken的话 就拆成两个step进行计算
            # 只针对首次回答的Chunked Prefill
            # 因为过大的话会直接前面所有检查都不通过 所以不用担心会重复运行下面的分配
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            # 收集单回答实际被prefill了多少token
            num_batched_tokens += seq.num_scheduled_tokens
            # 只有当前seq的所有的token全部prefill了才切换成running状态准备decode
            # 针对B区不足时候的准备
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # 状态切换 针对枚举体
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
        # 此处只要就是scheduled_seqs有一个seq 那么即使剩余全是空的 也进行prefill
        # 而不进行decode 所以可以尝试进行更改 比如加入decode和prefill混合
        # 引入混合批处理 Mixed Batching
        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        # 限制条件 1 在running pool里面
        # 2 并行条件小于设置的上限
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            # deque是右进左出
            seq = self.running.popleft()
            # 显存冲突的时候的处理
            while not self.block_manager.can_append(seq):
                if self.running:
                    # deque的所有操作不带left都是当右处理
                    # 因为nano-vllm设置的是右进左出
                    # 所以此处是把后进入running的踢出deque
                    self.preempt(self.running.pop())
                # 此处是因为C区爆了 单独一条都不够了 无解
                else:
                    self.preempt(seq)
                    break
            # python语法 while else语法 就是说while运行完之后
            # 如果没有被break打断就直接运行else
            # 意思就是踢出所有的不合规 直到scheduler数据符合要求
            # 可以返回到step进行runner的部分
            else:
                # 因为decode只对1token处理
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                # 因为decode每次step实际只占用一个KV位置
                # 一个KVBlock可以有很多位置 所以只需要针对最后一个超出的
                # 重新分配即可
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        # 一般情况不会触发这个assert 只有C区爆了 
        # scheduled_seqs不会随着step更新后再次写入时候触发
        assert scheduled_seqs
        # 此处弹出了 还需要返回
        # 因为计算的是token 而seq的finish状态是针对好几个block 
        # 而decode每个只有一个kv位置 无法确定是否结束
        # 只有确定eof或者maxtoken了才会finish
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    # 显存冲突的时候
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    # 结算段 step结束时对seq的初始化
    # 后处理 当前step结束后的操作 
    # 写完后立刻归还显存
    # 同时管理seq的释放 物理块的释放是在block_manager之中
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        # zip同llm_engine
        for seq, token_id in zip(seqs, token_ids):
            # hash_blocks为命中缓存的时候用的
            self.block_manager.hash_blocks(seq)
            # 统计本seq这次step完成的token并计入总的cashe_token
            # num_cached_token推进num_scheduled_tokens进度
            seq.num_cached_tokens += seq.num_scheduled_tokens
            # 把本次的token初始化
            seq.num_scheduled_tokens = 0
            # 针对chunk prefill
            # 如果prefill的时候 就跳过后面对seq的初始化
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            # 此处添加token到seq中
            seq.append_token(token_id)
            # 如果达到eof或者max_token 设置为finish状态
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
