# jan lili: Toki Pona language model experiments

小规模道本语模型研究。第一阶段先问一个可测的问题：前文改了人物和事物的关系，答案会不会随之改变？

当前没有发布自训练模型。已完成 Qwen3-0.6B Q8_0 的 CPU 推理对照：32 个道本语样本，有／无前文都答对 16 题。英文等义对照答对 25 题。抵消 A/B 选项顺序偏好后的探索性评分为 22/32，16 对中 7 对全对。这些数据只说明本测试设置的表现。

训练前优先保留未见句式、干扰句和不可判定场景用来复验。日常语言与诗歌采用提示式检查，不因不符合模板而自动丢弃。模型权重不随仓库分发。

## Reproduce the first experiment

See [`experiments/context-v0.1`](experiments/context-v0.1/README.md) for inputs, raw outputs, check scripts and CPU configuration. The benchmark is evaluation-only, not training data.
