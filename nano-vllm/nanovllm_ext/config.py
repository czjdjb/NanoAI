from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PluginConfig:
    """扩展配置与原 Config 分开，原有 dataclass 字段无需变化。"""

    mixed_batching: bool = True
    async_scheduling: bool = True
    speculative_tokens: int = 3
    max_ngram: int = 8
    prefill_chunk_size: int = 128
    micro_batch_size: int = 4
    max_inflight_batches: int = 2

    def __post_init__(self):
        if self.speculative_tokens < 0:
            raise ValueError("speculative_tokens must be nonnegative")
        for name in ("max_ngram", "prefill_chunk_size", "micro_batch_size", "max_inflight_batches"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")

