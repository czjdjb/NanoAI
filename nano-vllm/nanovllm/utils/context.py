from dataclasses import dataclass
import torch

# slots不允许对实例增加没有声明过的属性
# 自动加载量 不用init
@dataclass(slots=True)
class Context:
    # prefill/decode
    is_prefill: bool = False
    # 边界设置
    # decode用不到下面四个值
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    # decode用不到下面这个值
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None

# 注意 此处已经不在class内部！
_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, 
                max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):  
    # 此处写法意思就是是对本py文件最外面的同名变量操作
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, 
                       max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    global _CONTEXT
    # 直接把原来的实例删除 创建一个全新的
    _CONTEXT = Context()
