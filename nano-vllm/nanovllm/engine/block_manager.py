# BlockManager 是 C 区的“资源管理员
# 主要管理两个问题 
# 1 分页管理（PagedAttention） 
# 2 自动前缀缓存（Automatic Prefix Caching，简称 APC）
# 单seq缓存命中直接就是复用前面自己的逻辑块的kvcachae就可以
# seqs的缓存命中是APC 针对system prompt
# 本身qwen支持system prompt 可以在example中的messages的模版里面进行更改
from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence

# 单块设置
# 此处的设置是针对物理块的 针对第i个物理块的档案卡
class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        # 引用计数 Reference Count
        # 防止多条对话共享同一块显存时，某一条先结束就把这块显存误释放了
        self.ref_count = 0
        # hash编码 用于命中缓存 本block+前面的所有的block一块计算出hash
        # 算的时候是单条 seq 自己内部从第 0 块往后串
        # 如果就是出现相同的hash 直接复用了
        self.hash = -1
        # 存储256个token整数ID
        # 哈希碰撞的时候可以再直接对ids进行校验
        self.token_ids = []


    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    # 重置
    def reset(self):
        self.ref_count = 1
        # hash一定大于等于0 设置为-1相当于给初始化了
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        # 空闲块队列 右进左出 deque是为了按顺序存取
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # running块set 判断是否正在运行 set查的快 删的快
        self.used_block_ids: set[int] = set()

    # 和普通在class内部def方法的区别在于
    # 1 方法里面不用写self 同时也没法调用self里面的属性 比如self.a没法用
    # 2 在外面使用class的时候不用创造实例才能使用这个方法 可以直接就使用这个方法 比如
    # BlockManager.compute_hash([1, 2, 3])
    @classmethod
    # 此处采用 链式哈希 Chained Hashing
    # 因为因果自注意力第i块的KV矩阵不仅取决于第i块自己的token，还取决于前面第0到第i-1块的所有token
    # 此处用的xxhash极速非加密哈希 比sha256运算速度快 不像hash()之前加入随机数
    # 结果稳定，方便跨请求校验与复用
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        # prefix是链式哈希的前一块的哈希值
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()
    # 单块分块
    # 此处对最小块进行处理 model_runner中是对seq进行操作
    # 此处是对物理块进行操作的 而不是逻辑块
    def _allocate_block(self) -> int:
        # 分配的时候把空闲的block pop出去
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        # 不能正在被使用
        # 此处为安全检查
        assert block.ref_count == 0
        # 如果这个物理块曾经登记过缓存
        # 且字典里这条 hash 当前确实指向它自己，就删掉旧记录
        # and后面的是防止hash一样的情况 所以用block_id进行判断 
        # 看字典里面的value(block_id)和实际的block_id能否对上 防止删错了
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        # 刚启动的block是新的 但是经过几轮seq使用后本身会带着原先seq的kv信息
        # 所以分配给新的逻辑块的时候需要reset 清理之前的信息
        # 此处是惰性淘汰 方便命中缓存的时候复用 只有分给新的seq的时候才会进行初始化
        block.reset()
        # 给block标记
        self.used_block_ids.add(block_id)
        return block_id

    # 常规直觉设计：allocate 只管借出 block_id，deallocate 立刻清空缓存并重置物理块，
    # 若要复用 System Prompt 则单独开辟固定常驻空间。
    # 但此处采用惰性淘汰（Lazy Eviction）：
    # _deallocate_block 只把物理块从 used_block_ids 移回 free_block_ids 队尾，不删 hash 也不清空数据；
    # _allocate_block 在真正要覆写旧块时，才删除它在 hash_to_block_id 中的旧记录并 reset()；
    # 新算完的块由 hash_blocks() 登记进 hash_to_block_id。
    # 好处：seq1 跑完释放后留下的物理 KV 块仍留在空闲池里，后续 seq2 进来时不仅能通过 hash 复用相同的
    # System Prompt，如果是多轮对话（seq2 开头包含 seq1 的完整历史），还能把整段历史 KV 一起复用。
    # 一套统一机制自动覆盖所有相同前缀，省掉专门给 System Prompt 预留常驻空间和额外的特殊判断。
    # deallocate只负责报备
    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # 判断池子是否够用
    def can_allocate(self, seq: Sequence) -> int:
        # 链式哈希值
        h = -1
        # 已经进入缓存的block
        num_cached_blocks = 0
        # 要给seq分配的block的数量
        # 整体复用可以有两种 
        # 一种是从free池中获得已经被用完释放 但是没有reset的块
        # 一种是从used池中获得当前step已经被别的seq预定的block 用法就是block的ref_count += 1
        # 此处表示的是seq要从空闲池中要取得的block的数量
        # 此处还要分别是复用的 还是reset数据的block
        # 此处是free池中要用的总数：free命中+free_reset
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            # 第i个逻辑块对应的所有tokenids 方便计算hash
            token_ids = seq.block(i)
            # 计算链式hash
            h = self.compute_hash(token_ids, h)
            # 获取block id
            # 查询当前逻辑块是否有已经命中的物理块的ud
            block_id = self.hash_to_block_id.get(h, -1)
            # 返回-1表示字典里面没有查到 缓存未命中
            # 因为是链式的所以目前block没有命中 后面几乎都不会命中
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            # 否则就表示命中了 然后已经计算的cache+1
            # 此处的命中结果表示 单纯统计是否可以进行命中
            # 但是命中的位置在物理块的 used 池还是 free 池中是不确定的
            # 此处命中的数量是 used命中+free命中
            num_cached_blocks += 1
            # 如果缓存命中了说明需要额外再分配的物理块可以减少一个
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        # 如果需要分配的free池子不够需要的 就返回-1
        # 在scheduler中
        # prefill阶段是入场时调用 不够就先留在 waiting
        # decode阶段大部分都会命中 每次只新增1token 所以不需要此函数判断
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    # 对于hash命中的 直接把当前块放入seq.block_table
    # 对于未命中的采取_allocate_block 把清空的块放入对应的记录
    # 真实块分配的部分 写入seq.block_table
    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        # 链式哈希初始化
        h = -1
        # 由can_allocate决定num_cached_blocks
        # 这个循环针对命中的 内部if->used复用 else->free复用
        for i in range(num_cached_blocks):
            # 返回的是一个list
            token_ids = seq.block(i)
            # 计算链式哈希
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                # 如果是已经used就直接增加复用数量 
                # 防止被意外释放
                block.ref_count += 1
            else:
                # 命中了 free 池里的热空闲块（之前 deallocate 时 ref_count 已归 0）
                # 重置为0 此处给他加上1 表示被正在使用 从free中池 转到used池
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            # 给对应逻辑块对应上对应的物理块
            seq.block_table.append(block_id)
        # 此循环针对未命中的部分
        # 后面所有未命中缓存、需要新算 KV 的块：从 free 池队头借块（若借到旧块则顺便 reset 翻新）
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        # 计算已经被计算的token的数量
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    # deallocate（退房报备）：逻辑上清空 seq.block_table 
    # 并把物理块放回 free_block_ids 空闲队列（交还使用权），
    # 但物理上不清空显存 KV 和 hash 索引，
    # 原地保留等待后续相同前缀复用（或排到队头被新请求覆写）。
    # 只有deallocate的时候会有把used池踢回到free池中的操作
    def deallocate(self, seq: Sequence):
        # 倒着释放是因为下面这个问题
        # 痛点：free 池里有两个热块（block1, block2）
        # 第 2 步进来的 seq2 随机/按队头覆写了 block1
        # 结果第 3 步进来的 seq3 恰好能复用 block1，却因为刚被覆写而白白错失缓存命中。
        # 因为无法预知未来请求 所以就是用经验
        # 赌一个大概率规律：越靠前的块（System Prompt）、越最近刚被用过的块，
        # 下一秒被再次用到的概率越高，所以把它们排在 free_block_ids 队尾，
        # 尽量先淘汰“最久没用、且在对话末尾的块”。
        # 总的来说就是 
        # 同一seq中 永远淘汰“越晚入 prompt 的块”
        # 不同seq之间 越早跑完释放的 seq，它的块越先被淘汰；刚跑完的 seq 留得更久 由free_block_ids决定
        # 此处是针对同一seq的
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            # 如果ref_count==0 说明没人用这个block了
            # 只有当前没人用的时候才会deallocate 没有deallocate的时候
            # 始终是used复用 释放后比如下一步step紧跟着就复用了 这个时候就是free复用
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        # premmpt()与postprocess()时调用 此段主要针对premmpt() 
        # 解决显存抢占时候 原本的seq被从running踢回waiiting 所以此处状态需要全部重置
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    # Decode 阶段检查：空闲块是否够给本轮新 token 分配显存
    # 此处包括前面的检查和分开的原因是
    # 工程里很经典的原则：“只读检查”和“修改状态”分离
    def can_append(self, seq: Sequence) -> bool:
        # 上一轮 postprocess 已通过 seq.append_token(token_id) 将新 token 写入 token_ids
        # 所以此时 len(seq) 已经包含了本轮待算 KV 的这个新 token
        # 若 len(seq) % block_size == 1，说明旧块已满，新 token 落在新块第 1 格，必须新分配 1 块（True 当作 1）
        # 否则旧块还有空位，不需要新块（False 当作 0，恒返回 True）
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    # 与can_append 对应的实际分配的部分
    def may_append(self, seq: Sequence):
        # 只有真实需要增加新物理块的时候才会进入if
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())
    
    # 在 postprocess 中、GPU 算完本轮 KV 后调用
    # 把本轮刚刚“填满且算完 KV”的完整物理块登记进全局缓存字典，供后续 seq 复用（未填满的半截块不登记）
    # 作用：把“哈希 → 物理块号”登记进全局缓存目录 方便哈希值匹配 用来缓存命中
    def hash_blocks(self, seq: Sequence):
        # 本轮开始前已经算完的完整块数量（整除 // 自动舍去未满的尾巴）
        start = seq.num_cached_tokens // self.block_size
        # 本轮结束后一共算完的完整块数量
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        # 本轮没有新凑满任何完整块，直接返回
        if start == end: return
        # 接过前一个完整块的链式哈希作为起点；如果从第 0 块开始则初始化为 -1
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            # 计算链式哈希
            h = self.compute_hash(token_ids, h)
            # 将哈希值和 token_ids 写入物理块对象（供后续防哈希碰撞校验）
            block.update(h, token_ids)
            # 正式登记进全局缓存字典，从此可被其他 seq 命中复用
            self.hash_to_block_id[h] = block.block_id
