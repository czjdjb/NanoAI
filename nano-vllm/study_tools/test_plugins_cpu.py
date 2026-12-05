"""不加载模型的实质性检查：预算、采样分布、KV 提交与在途取消。"""

import unittest
from types import SimpleNamespace

import torch
from nanovllm import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm_ext import PluginConfig
from nanovllm_ext.scheduler import Scheduler
from nanovllm_ext.speculative import categorical, prompt_lookup, sample_verified
from nanovllm_ext.state import RequestHandle, RequestState


def make_scheduler(**options):
    Sequence.block_size = 4
    config = SimpleNamespace(num_kvcache_blocks=24, kvcache_block_size=4,
                             max_num_seqs=8, max_num_batched_tokens=8,
                             eos=2, hf_config=SimpleNamespace(vocab_size=32))
    return Scheduler(config, PluginConfig(**options))


def add(scheduler, name, tokens, max_tokens=8, ignore_eos=True):
    state = RequestState(RequestHandle(name), Sequence(list(tokens), SamplingParams(
        max_tokens=max_tokens, ignore_eos=ignore_eos)))
    scheduler.add(state)
    return state


class PluginTests(unittest.TestCase):
    def tearDown(self):
        Sequence.block_size = 256

    def test_lookup_is_a_deterministic_known_continuation(self):
        self.assertEqual(prompt_lookup((1, 2, 3, 4, 1, 2), 2), (3, 4))
        self.assertEqual(prompt_lookup((1, 2, 3), 4), ())
        self.assertEqual(prompt_lookup((1, 1), 0), ())

    def test_accept_reject_and_bonus(self):
        logits = torch.tensor([[0., -1000.], [-1000., 0.], [0., -1000.]])
        tokens, count = sample_verified(logits, 1.0, (0, 1))
        self.assertEqual(count.item(), 3)
        self.assertEqual(tokens.tolist(), [0, 1, 0])
        tokens, count = sample_verified(logits, 1.0, (1, 0))
        self.assertEqual(count.item(), 1)
        self.assertEqual(tokens[0].item(), 0)

    def test_deterministic_draft_preserves_target_distribution(self):
        # 同一个 p、确定性候选 1；验证接受+拒绝混合分布仍等于 p。
        torch.manual_seed(7)
        n = 8000
        p = torch.tensor([0.2, 0.5, 0.3])
        logits = p.log().repeat(2, 1)
        draws = torch.tensor([sample_verified(logits, 1.0, (1,))[0][0].item() for _ in range(n)])
        observed = torch.bincount(draws, minlength=3) / n
        self.assertTrue(torch.allclose(observed, p, atol=0.025, rtol=0), observed)

    def test_real_mixed_plan_and_token_budget(self):
        scheduler = make_scheduler(prefill_chunk_size=3, speculative_tokens=0, micro_batch_size=2)
        a = add(scheduler, "a", [1, 3])
        first = scheduler.schedule()
        scheduler.complete(first.items[0], [5])
        add(scheduler, "b", [4] * 7)
        plan = scheduler.schedule()
        self.assertEqual({item.phase for item in plan.items}, {"prefill", "decode"})
        self.assertLessEqual(plan.num_tokens, scheduler.config.max_num_batched_tokens)
        self.assertTrue(a.inflight)
        self.assertIsNone(scheduler.schedule())

    def test_inflight_cancel_defers_kv_release(self):
        scheduler = make_scheduler()
        state = add(scheduler, "a", [1, 3, 4])
        plan = scheduler.schedule()
        blocks = list(state.seq.block_table)
        self.assertFalse(scheduler.cancel("a"))
        self.assertTrue(all(block in scheduler.cache.used_block_ids for block in blocks))
        emitted, reason = scheduler.complete(plan.items[0], [7])
        self.assertEqual((emitted, reason), ((), "cancelled"))
        self.assertFalse(scheduler.cache.used_block_ids)
        self.assertEqual(len(scheduler.cache.free_block_ids), len(scheduler.cache.blocks))

    def test_rejection_does_not_hash_unaccepted_cross_block_tail(self):
        scheduler = make_scheduler(speculative_tokens=3)
        scheduler.proposer = lambda history, limit: (9, 10, 11)[:limit]
        state = add(scheduler, "a", [1, 3, 4])
        prefill = scheduler.schedule()
        scheduler.complete(prefill.items[0], [5])  # cached=3，最后一个输出在位置 3
        verify = scheduler.schedule()
        self.assertEqual(verify.items[0].input_ids, (5, 9, 10, 11))
        scheduler.complete(verify.items[0], [6])  # 第一候选拒绝，只有位置 3 被确认
        self.assertEqual(state.seq.num_cached_tokens, 4)
        first, second = state.seq.block_table[:2]
        self.assertEqual(scheduler.cache.blocks[first].token_ids, [1, 3, 4, 5])
        self.assertEqual(scheduler.cache.blocks[second].hash, -1)
        self.assertEqual(state.seq.token_ids, [1, 3, 4, 5, 6])

    def test_eos_inside_accepted_candidates_stops_immediately(self):
        scheduler = make_scheduler(speculative_tokens=3)
        scheduler.proposer = lambda history, limit: (2, 7, 8)[:limit]
        state = add(scheduler, "a", [1, 3], ignore_eos=False)
        prefill = scheduler.schedule()
        scheduler.complete(prefill.items[0], [5])
        verify = scheduler.schedule()
        emitted, reason = scheduler.complete(verify.items[0], [2, 7, 8, 9])
        self.assertEqual((emitted, reason), ((2,), "eos"))
        self.assertEqual(state.seq.completion_token_ids, [5, 2])
        self.assertFalse(scheduler.cache.used_block_ids)

    def test_invalid_proposer_does_not_leave_a_half_submitted_batch(self):
        scheduler = make_scheduler(speculative_tokens=1)
        a = add(scheduler, "a", [1, 3])
        b = add(scheduler, "b", [4, 5])
        plan = scheduler.schedule()
        scheduler.complete(plan.items[0], [11])
        scheduler.complete(plan.items[1], [12])
        before = list(scheduler.ready)
        scheduler.proposer = lambda history, limit: (999,) if history[-1] == 12 else (3,)
        with self.assertRaises(ValueError):
            scheduler.schedule()
        self.assertEqual(list(scheduler.ready), before)
        self.assertFalse(a.inflight)
        self.assertFalse(b.inflight)

    def test_pressure_admission_progress_and_prefix_reuse(self):
        scheduler = make_scheduler(speculative_tokens=0)
        scheduler.cache = type(scheduler.cache)(3, 4)
        a = add(scheduler, "a", [1, 3, 4, 5, 6], max_tokens=4)
        add(scheduler, "b", [1, 3, 4, 5, 6], max_tokens=4)
        first = scheduler.schedule()
        self.assertEqual([item.request_id for item in first.items], ["a"])
        scheduler.complete(first.items[0], [7])
        second = scheduler.schedule()
        # b 可共享 a 的首个已提交完整块，尽管 a 仍然存活。
        self.assertTrue(any(item.request_id == "b" for item in second.items))
        b = scheduler.requests["b"]
        self.assertEqual(a.seq.block_table[0], b.seq.block_table[0])
        self.assertEqual(scheduler.cache.blocks[a.seq.block_table[0]].ref_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
