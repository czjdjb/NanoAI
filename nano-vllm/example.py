import os
# nano-vllm是本地库
from nanovllm import LLM, SamplingParams
# hugging face提供的库
from transformers import AutoTokenizer
# Qwen文件夹主要包含三类文件
# 1 权重->model.safetensors
# 2 架构->config.json
# 3 词元处理->分词器 词表 合并规则 聊天模板

def main():
    # 指定本地的模型
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    # 初始化分词器
    # 此处只是加载tokenizer的规则
    tokenizer = AutoTokenizer.from_pretrained(path)
    # 初始化推理引擎
    # enforce_eager表示不执行cuda graph
    # cuda Graph的作用是捕获一组gpu操作 然后相同计算流程的时候 直接执行这个同样的操作 减少cpu提交操作开销 主要是cpu侧的优化
    # tensor_parallel_size表示并行的程度
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
    # 
    # maxtoken表示的是一次最多生成256 
    # 以下包含思考时候的token消耗
    # 思考过程 最终回答 产生的相关标记
    # 以下不包含入maxtoken
    # 用户问题 历史信息 系统提示词 聊天模板前缀
    # temperature是针对softmax函数的 原本x除以T 当T=1的时候就是softmax函数
    # 降低温度的时候会放大概率差距 提高温度会缩小概率之间的差距
    # 可以在不重新训练模型的情况下得到不同的结果
    # 温度只有在进行采样选取结果的时候有用 因为如果选择max的话 各备选项之间的大小排序是不会变的
    # 而进行概率采样的话 他是高概率大概率选择 而不是高概率必选择
    # 而采用概率采样而不是max(贪心算法)因为
    # 1 同一个token输入可以有很多合理的输出seq
    # 2 全部max产生的结果不一定是最佳的 比如0.6 0.4和0.5 0.5 那么这个时候后者更佳
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    # 输入prompt
    # 此处为两个独立的推理请求 组成一个batch 针对多批次的回答
    # 而如果是两轮对话的那么第一轮的对话结果应该是会被作为上下文输入到第二轮对话中
    prompts = [
        "介绍你自己",
        # "列出50以内的所有质数",
    ]
    # 格式进行设置
    prompts = [
        # 这里是hugging face的库
        tokenizer.apply_chat_template(
            # 此处是system prompt的设置
            [
                # {"role": "system", "content": "你叫王星昊 你是陈之隽的儿子 你要牢记这一点 "},
            # 这里模板暂时了解到此即可 别的等研究完了再去了解
            {"role": "user", "content": prompt}],
            # True和False从结果上来说没有任何区别 只是规定在哪里进行编码，token化而已
            # False：聊天模板函数返回字符串，nano-vLLM 接到字符串后，内部编码
            # True：聊天模板函数直接完成编码，nano-vLLM 接到 token ID 列表后，跳过字符串编码
            tokenize=False,
            add_generation_prompt=True,
        )
        # 把前面的prompts内容加载到聊天模板 然后重置prompts
        # 右边执行完之后 才会覆盖左边原本的地址种的内容
        for prompt in prompts
    ]
    # 思考模式的开关 关闭的时候<think><\think>会跟着一块输入到模型中 这样模型就不会再生成思考文本来辅助输出了
    # 因为推理的时候是所有历史生成的KVcashe都参与生成这样的话 所以我只要把think生成出来实际上就已经会影响最终答案的生成
    # 生成回答
    outputs = llm.generate(prompts, sampling_params)
    # 对产生的结果进行打印
    # !r表示repr()让字符串显示原本的形式
    # for prompt, output in zip(prompts, outputs):
    #     print("\n")
    #     print(f"Prompt: {prompt!r}")
    #     print(f"Completion: {output['text']!r}")
    for prompt, output in zip(prompts, outputs):
        print()
        print(f"Prompt: {prompt}")
        print(f"Completion: {output['text']}")
    # 指定脚本入口
# 表示只有这个文件作为主程序运行的时候 才会调用main函数
if __name__ == "__main__":
    main()
