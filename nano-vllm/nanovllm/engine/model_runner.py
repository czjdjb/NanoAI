# infra的主要工作在于如何处理上下文边界以及超额输入的问题

#model runner是管理执行层 负责分配GPU显存 管理pytorch模型 和CUDA Graph、NCCL 多卡通信

# 整个会话分成三个部分
# A 区：模型权重 Qwen3 参数
# B 区：临时激活区 单步算 QKV / MLP / Attention 时的临时中间张量
# C 区：KV Cache 池	 切好的固定物理 KV 块

# 当前nano-vllm的难点
# 关于超长对话 Chunked Prefill的问题
# 场景 1：C 区（KV Cache 池）不够用
# 1.多条对话并发把 C 区占满 新对话放不下->等正某条对话生成完毕 释放它占用的KV块后 下一step立刻补位
# 2.单条超长对话的 KV 总量 直接超过整张卡的 C 区总容量-> 单卡无解
# 场景 2：C 区够用，但 B 区（单步临时激活区）装不下
# 单条超长prompt的KV块C区完全放得下 但一次性送进GPU计算会让临时激活显存超出 B 区上限->chunk prefill

#modelRunner只负责拿着调度器给的名单 把里面的实际 token_ids 和下标打包搬进 GPU 显存，跑完模型前向和采样

# 序列化的库
import pickle
import torch
# dist是分布式
import torch.distributed as dist
# 多进程操作
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
# # modelrunner内部没有显示的传输context
# 此处直接相当于就是直接利用import传递context文件内部的_context实例
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    # 启动ABC三区 为显存划界
    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        # 自动读取模型的架构
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        # rank 就是当前进程在多卡并行里的编号
        self.rank = rank
        # event是多进程之间的唤醒信号灯 
        # 子进程休眠 self.event.wait()
        # 子进程唤醒 event.set()
        # 子进程重置 self.event.clear()
        self.event = event

        # NCCl语法
        # 此处是汇总数据用的地址
        dist.init_process_group("nccl", "tcp://localhost:2333", 
                                world_size=self.world_size, rank=rank)
        # 一个进程用一个卡
        torch.cuda.set_device(rank)
        # 设置默认精度
        default_dtype = torch.get_default_dtype()
        # 计算时用bf16
        torch.set_default_dtype(hf_config.dtype)
        # 初始化阶段先把模型权重等东西 先放到gpu里面
        torch.set_default_device("cuda")
        # 只能用qwen3
        self.model = Qwen3ForCausalLM(hf_config)
        # 固定好A区
        load_model(self.model, config.model)
        # 负责采样
        self.sampler = Sampler()
        # 测算B区 即统计模型前向计算时临时占用的“激活显存峰值区”
        # 每次进程启动都要warmup
        self.warmup_model()
        # 剩余内存全部分配给C区
        self.allocate_kv_cache()
        # enforce_eager关闭的时候打开cuda graph
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        # 此时是fp32 回调是避免引擎切换到导致外面数据的问题
        # 回复到全局默认原样
        torch.set_default_dtype(default_dtype)

        # 所有子进程等待rank0创建好sharememory 在barrier等待
        # 只有rank0使用scheduler shm用于发布scheduler的任务 其他子进程根据shm的要求 完成任务
        if self.world_size > 1:
            if rank == 0:
                # 只有rank0使用这块shm 拥有所有权 其他的进程只有read
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                # 多进程集合点
                # 只有所有进程都走到这一步才会开始下一步
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    # exit
    def exit(self):
        if self.world_size > 1:
            # close断开连接
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                # 彻底销毁此处shm
                self.shm.unlink()
        # 去掉cuda graph
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        # 用于cpu和gpu同步的
        torch.cuda.synchronize()
        # 销毁分布式通信组，释放 NCCL 通信连接与显存缓冲区
        dist.destroy_process_group()

    # 多卡张量并行通信大模块
    # IPC 进程间通信 多卡IPC 张量并行
    
    # 副进程干活的loop
    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    # 进程状态
    # False：红灯，无新任务
    # True：绿灯，主进程已写入新任务
    # 进程操作
    # set()：主进程用，红灯 → 绿灯（“写好了，快醒来读”）
    # wait()：副进程用，红灯就睡，绿灯就过
    # clear()：副进程用，绿灯 → 红灯（“读完了，准备等下一轮”）

    # 副进程read shareMemory
    # 看rank0分配的任务
    def read_shm(self):
        # 只有多卡的时候才进行该工作
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        # 读取前4字节 了解数据长度
        n = int.from_bytes(self.shm.buf[0:4], "little")
        # 反序列还原出内容
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        # 清除状态
        self.event.clear()
        return method_name, args

    # 主进程rank0 布置任务
    def write_shm(self, method_name, *args):
        # 只有多卡的时候才进行该工作
        assert self.world_size > 1 and self.rank == 0
        # 打包任务
        data = pickle.dumps([method_name, *args])
        # 记录长度
        n = len(data)
        # 发送数据流
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        # self.event存储的是所有副进程的状态
        # 唤醒所有副进程（红灯 -> 绿灯）
        for event in self.event:
            event.set()

    # 多卡统一调度入口
    # 此处rank0也会执行 getattr获得函数名 method(*args)执行
    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    # 为显存划界出ABC三区大模块
    
    # 测试B区的极限
    def warmup_model(self):
        # 初始化cache
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        # 单seq的prompt+generate的预算最大是多大
        seq_len = min(max_num_batched_tokens, max_model_len)
        # 考虑token预算的情况下 最多能有多少并行的seq
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        # 列表推导式 生成一批全0的假请求用于预热
        # [0] * seq_len：生成一个长度为 seq_len、里面全是 0 的列表
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            # 绕过 scheduler，手动指定每条假请求本步要计算的 token 数
            # 故意按这个“最坏极限情况”跑一次预热
            seq.num_scheduled_tokens = seq_len
        # 跑完的数据记录在torch.cuda.memory_stats() 自动记录
        # torch.cuda.memory_stats()只保存最大值
        self.run(seqs, True)
        torch.cuda.empty_cache()

    # 将剩余显存分配给C区
    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        # free：当前显卡还剩多少空闲显存
        # total：当前显卡总共有多少物理显存
        free, total = torch.cuda.mem_get_info()
        used = total - free
        # MHA是将多个注意力头合成一个大的矩阵 然后cpu进行kernel_launch然后发送给GPU 再进行计算
        # GQA是Q的多头不变 但是把Q分组 每k个Q分为一组 对应一个KV 这样KV规模变为原来的1/k
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # 此处计算H_kv/TP
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        # 安全取属性函数
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        # 此处是在计算每个KVBlock需要多大的内存
        # 单token位置的计算公式
        # 公式：
        # block_bytes=2×L×B×(H_kv/TP)​​×D_head​×s
        
        # 2 表示KV两份缓存
        # L 表示transformer的层数 num_hidden_layers
        # B 表示block_size block是KVblock的size大小
        # H_kv 每一层原本总共有多少个 KV 头
        # TP 张量并行的显卡数量 而是把“全部多个头”按整头均匀分给多张卡
        # 工业上会尽量让一个卡跑一个完整的头 这样方便计算和通信 比如
        # 卡 0 完整负责 0、1 号头 
        # 卡 1 完整负责 2、3 号头
        # D_head 每个头的向量维度
        # s 表示type-size 
        # 像qwen3模型的架构有28层transformer块 那么需要存储28个块的4个KV头的所有的KVcache
        block_bytes = 2 * self.block_size * hf_config.num_hidden_layers  * num_kv_heads * head_dim * hf_config.dtype.itemsize
        # C区大小配置
        # 公式：
        # C区预算==total×u−used−(peak−current)
        
        # total * u：允许本引擎使用的总显存天花板 u是config里面的选择的允许使用的显存的大小
        # used = total - free： 此时此刻显卡上已经占掉的物理总显存 A区占用部分
        # peak−current：因为peak是A+B的占用 减掉current之后剩余的就是B了
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        # assert必须是条件成立才行 不成立才会中断
        # 所以此处要求计算出来的必须是大于0的
        assert config.num_kvcache_blocks > 0
        # 申请一块6D大小的张量
        self.kv_cache = torch.empty(2, 
                                    hf_config.num_hidden_layers, 
                                    config.num_kvcache_blocks, 
                                    self.block_size, 
                                    num_kv_heads, head_dim)
        # 层号计数器
        layer_id = 0
        # module是pytorch的组件对象
        for module in self.model.modules():
            # hasattr 用来判断对象是否有这个属性
            # OOM的意思是内存溢出
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                # 对应位置计算的时候 直接写进对应的空间 此处相当于直接给分配位置了
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    # GPU张量翻译模块
    # 将分散的多个seq的请求 合并成一个大的请求
    # 将seq内部的各种逻辑块等翻译为GPU的cuda使用的地址
    # 将数据从CPU搬运到GPU
    
    # 把同batch的seq的block_tables末尾用-1补齐 比如
    # seqA.block_table = [5, 12, 3]
    # seqB.block_table = [8]
    # output = [[ 5, 12,  3],[ 8, -1, -1]]
    # 补齐的原因：GPU 的 Tensor 在显存里是拉平的一维连续内存，必须把每行补齐成相同长度，
    # PyTorch 才能建出张量，GPU 线程也才能用 起点 + 行号 × 固定行长 + 列号 一步直接算出地址。O(1)
    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        # 识别到缓存命中之后
        # 把这一批里每条 seq 已分配的所有物理块号（按逻辑块 0, 1, 2... 排好序）全都放进去 不到最长的用-1补齐
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # pin_memory是锁页内存 只有锁页内存才能走高速异步拷贝 速度更快
        # 普通的cpu内存的位置可能会被操作系统到处移到其他的物理位置 甚至有可能出现在硬盘上面 只能进行同步拷贝
        # 同步和异步的区别在于 异步的时候CPU不用等待GPU发回已接收的信号 再开始下一把传送
        # .cuda(non_blocking=True)
        # True的时候是异步拷贝 False的时候是同步拷贝
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    # 无 Padding 拼接 + 逐 token 槽位映射
    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            # 当前seq已cache的token数量
            # 同时也是下一个待计算token的起始index
            start = seq.num_cached_tokens
            # 准备要处理的token数量
            # q结尾是因为4个作为Q
            seqlen_q = seq.num_scheduled_tokens
            # 当前 seq 内部本次计算的结束位置
            end = start + seqlen_q
            # k结尾是因为 作为KV被查阅
            seqlen_k = end
            # extend表示把一个列表拆开 然后接到末尾
            # 把当前的要处理的token放到ids这个大的list里面
            input_ids.extend(seq[start:end])
            # 保存每个 token 在各自对话中的绝对位置编号
            # 给RoPE位置编码用
            positions.extend(range(start, end))
            # cu前缀的意思是累加的意思 两个cu值是处于gpu
            # 假如CPU需要一个值在GPU上面 那么CPU需要等待GPU的所有任务结束才能去获得这个值
            # 此时CPU被强锁
            # cuq的末尾拼接当前seq的start
            # 记录每条对话本次新算的 Q 在拼成一维后的起止边界
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            # cuk的末尾拼接当前seq的end
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            # 此处求max是为了给FlashAttention确定启动的CUDA Grid维度 Grid 必须规整 不允许锯齿形
            # 获得q的最大维度 另外一个维度是len(seqs)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            # 获得k的最大维度
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            # block_table空的时候说明是warm up阶段 所以后面分配内存的不用管了
            # 包含在run函数 run函数包含在warmup_model wamup_model包含在init 所以这个是可以走的
            if not seq.block_table:    
                continue
            # 判断当前的起始token是从在哪个逻辑块
            start_block = start // self.block_size
            # 判断结束的token在哪个逻辑块
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                # slot 中文 槽位
                # 当前物理块的起始槽位
                # 和cuq和cuk的作用的区别是 此处是管理具体的存储位置
                # cuq和cuk是针对input_ids
                slot_start = seq.block_table[i] * self.block_size
                # 首个逻辑块
                if i == start_block:
                    slot_start += start % self.block_size
                # 非尾部逻辑块
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                # 尾部逻辑块
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                # 把当前块里本次要写入的所有slot绝对编号依次追加进去
                slot_mapping.extend(range(slot_start, slot_end))
        # 判断是否缓存命中 prefill阶段的
        # 一般情况cuk都大于cuq 只有没有prefill的时候cuk=cuq 因此不会缓存命中
        # 同时cuq是seqq累加来的 cuk是seqk累加来的 所以此处实际检测的是整个seqs
        # 只要有seq是缓存命中的情况 哪怕整个seqs只有一个 也要让flashattention调用不同的算子
        # 也可以判断是否是当前seq的第一个token来判断 反正有很多方法
        # 具体处理缓存命中是在block_manager中
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            # block_tables是整合后的二位张量
            block_tables = self.prepare_block_tables(seqs)
        # 对张量进行打包转格式 + 异步搬上 GPU
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 针对input_ids设置的
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 针对物理块
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 打包上下文
        # 此处是执行上下文 平时的上下文是对话上下文
        # 执行上下文 Prefill 还是 Decode、每条对话的边界在哪、KV 写进哪个 slot 临时信息
        # 对话上下文 Prompt、历史消息 token，以及存下来的 KV Cache 长期留存
        # set_context是utils的函数 用于制作一个临时的存储空间 主要是方便qwen3模型接口
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    # decode的准备 每条固定一个token
    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            # 因为每次只使用一个token
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        # 数据处理同prefill
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    # 单步模型执行 大模块
    @torch.inference_mode()
    # 复放时原地拷贝 + 安全清空
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # 如果是prefill或则大于512或者禁用了cuda graph 就不进行cuda graph
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # model负责前28层transformer块
            # compute_logits对应最后一个线性投射层
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            # batch_size
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            # 填充数据
            graph_vars = self.graph_vars
            # Decode 阶段每条对话固定输入 1 个 token，每步只需将前 bs 个位置原地覆盖为新一轮数据；
            # 超出 bs 的凑档位空位由于 slot_mapping 已填 -1（禁止写 KV）、
            # context_lens 已清 0（跳过注意力读取），
            # 且最终输出只切片取 outputs[:bs]，
            # 因此空位上 input_ids / positions 等残留值不影响计算，无需额外清零或重新初始化。
            
            # 原地写入 因为cuda graph只支持这种
            # [:bs]表示前 bs 个位置
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            # 防止多出来的“凑档位空位”把别人的 KV Cache写坏
            # 因为对于slot 0是合法位置
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            # 补齐行清零 看到上下文长度为 0 就会跳过无效行的注意力计算。
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            # 将数据塞入计算图进行计算
            graph.replay()
            # 此处logits有汇总数据的功能
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    # ModelRunner 单步推理的总入口
    # 可以看到采样都是rank0的时候采样 
    # 所有数据都最后汇总到rank0
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    # CUDA Graph 加速模块（仅 Decode 阶段使用）
    # 1. Decode 阶段每条对话固定输入 1 个 token，总规模只取决于 batch_size，档位少、易覆盖，且能省掉大头 CPU 发射开销
    # 2. Prefill 阶段总长度（各条 prompt_len 之和）跨度极大，档位难以全覆盖；
    #    且若强行补零凑档位（如 513 凑 1024），浪费的 GPU 算力远大于省下的 CPU 发射开销，不如直接用 eager 模式
    # 不是技术不行
    
    # 这个函数里只做纯推理，彻底关闭 PyTorch 的自动求导（Autograd）
    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        # 最大batch_size
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        # 用全 0 张量开辟固定显存缓冲区 录图时用来占位录制CUDA算子launch 回放时往这里原地覆盖真实数据
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # 采取1 2 4 8 16 ... 512这些裆位录制
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        # 共享显存池类似 临时草稿纸
        self.graph_pool = None
        # 倒序录图（先大后小），让后面的小图直接复用大图开辟好的显存池（graph_pool）
        # 也可以先一次开辟好内存池 然后正向生成图 但是就是比较麻烦
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            # 对算子进行预热 先初始化 然后再录制算子传播 减少初始化杂音
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
