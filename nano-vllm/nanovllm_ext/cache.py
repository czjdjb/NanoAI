"""复用原 BlockManager 的引用计数与前缀缓存，补充保守显存预留。

入场时为 prompt + 最大输出预留 KV 容量，避免在途批次中途缺块。
投机写入只在确认后登记 hash；被拒绝位置通过有效长度回退，后续覆盖。
预留块在请求结束/取消且 GPU 完成后统一归还，不在拒绝时提前归还。
"""

from nanovllm.engine.block_manager import BlockManager


class ReservedBlockManager(BlockManager):
    def required_blocks(self, seq):
        # 最后一个输出 token 不需要再次前向，故只需要 total - 1 个 KV 位置。
        return (seq.num_prompt_tokens + seq.max_tokens - 2 + self.block_size) // self.block_size

    def admit(self, seq):
        cached = self.can_allocate(seq)
        if cached < 0:
            return False
        h = -1
        shared = 0
        for i in range(cached):
            h = self.compute_hash(seq.block(i), h)
            shared += self.hash_to_block_id[h] in self.used_block_ids
        required = max(seq.num_blocks, self.required_blocks(seq))
        if len(self.free_block_ids) < required - shared:
            return False
        self.allocate(seq, cached)
        while len(seq.block_table) < required:
            seq.block_table.append(self._allocate_block())
        return True

    def commit(self, seq, new_cached_tokens):
        old = seq.num_cached_tokens
        if not old <= new_cached_tokens <= seq.num_tokens:
            raise RuntimeError("invalid KV commit boundary")
        seq.num_scheduled_tokens = new_cached_tokens - old
        self.hash_blocks(seq)
        seq.num_cached_tokens = new_cached_tokens
        seq.num_scheduled_tokens = 0

