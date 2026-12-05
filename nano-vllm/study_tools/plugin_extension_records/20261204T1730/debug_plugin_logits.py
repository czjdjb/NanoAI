import json
import torch
from nanovllm import SamplingParams
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import reset_context
from nanovllm_ext import LLM, PluginConfig
from study_tools.validate_plugins import full_reference

torch.manual_seed(7)
rows = []
with LLM('/home/chn/huggingface/Qwen3-0.6B', plugins=PluginConfig(prefill_chunk_size=32, micro_batch_size=2),
         gpu_memory_utilization=.45, max_num_batched_tokens=64, max_model_len=1024, max_num_seqs=16) as e:
    e.scheduler.proposer=lambda history,limit:(1,2,3)[:limit]
    handles=[e.submit([42]*254,SamplingParams(max_tokens=7,ignore_eos=True)),
             e.submit([31,32,33]*12,SamplingParams(max_tokens=5,ignore_eos=True))]
    e._drain_commands()
    while e.scheduler.requests:
        plan=e.scheduler.schedule()
        prefixes={i.request_id:e.scheduler.requests[i.request_id].seq.token_ids[:i.start]+list(i.input_ids) for i in plan.items}
        host=e.runner.prepare(plan)
        p=e.runner.submit(host,capture_logits=True)
        p.event.synchronize()
        # 与原 ModelRunner 相同形状、同缓存的最后位置对照。
        clones=[]
        for item in plan.items:
            s=Sequence(prefixes[item.request_id],SamplingParams())
            s.num_cached_tokens=item.start
            s.num_scheduled_tokens=len(item.input_ids)
            s.block_table=list(item.block_table)
            clones.append(s)
        with torch.inference_mode(),torch.cuda.stream(e.runner.stream):
            ids,pos=ModelRunner.prepare_prefill(e.runner,clones)
            base=e.runner.run_model(ids,pos,True)
            reset_context()
        e.runner.stream.synchronize()
        for n,(item,(start,length)) in enumerate(zip(plan.items,host.rows)):
            if not length: continue
            indices=list(range(item.start,item.end)) if item.proposal else [item.end-1]
            ref=full_reference(e,prefixes[item.request_id],indices)
            actual=p.logits[start:start+length]
            diff=(actual.float()-ref.float()).abs()
            probs=actual.float().softmax(-1); refp=ref.float().softmax(-1)
            row={'batch':plan.batch_id,'id':item.request_id,'phase':item.phase,'start':item.start,'q':len(item.input_ids),
                 'max_abs':diff.max().item(),'mean_abs':diff.mean().item(),
                 'prob_l1':(probs-refp).abs().sum(-1).tolist(),
                 'argmax_equal':(actual.argmax(-1)==ref.argmax(-1)).tolist(),
                 'original_cached_last_max_abs':(actual[-1].float()-base[n].float()).abs().max().item()}
            rows.append(row); print(json.dumps(row),flush=True)
        e._retire(p)
print('DONE')
