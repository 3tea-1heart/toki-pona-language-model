# 0.3 第一次实验 · 能记住刚才谁想要什么吗？

2026-12-13。两档模型都从头训练 400 步，种子 41。相同的 3,200 条项目合成样本中有 1,289 条不同文本，组合与改写共享模板。两组各有 138,712 个有效预测位置，35,565 个回答词元参与训练。相同数据量下比较两种配置，单种子探索。用换行隔开双方，每行轮流说话。模型读完历史，只在最后一条回答和结束标记上计算误差。[训练前设计](../experiments/dialogue-v1/protocol.md)

| 检查项 | 3M | 10M |
|---|---:|---:|
| 固定首答为 pona. 后的逐字匹配 | 4/64 | 8/64 |
| 首答由模型生成，逐字匹配 | 4/64 | 8/64 |
| 同一段话分别问自己和朋友，两问全对 | 0/32 | 0/32 |
| 去掉前文，只给问题 | 0/64 | 0/64 |
| 之前想要甲，现在想要乙 | 1/16 | 2/16 |
| 24 句预留作者全文平均负对数似然，越低越好 | 6.74 | 5.75 |

16 个名词组成 8 种留出搭配，两个方向都从训练排除。每种搭配交换人物对应的物品和说话顺序，形成 32 段历史。两问独立从相同历史接续。短句完全匹配会漏掉合理改写。3M 的 64 条实际追问回复仅提到 nena，10M 只提到 nena 与 pan。均匀猜 16 个词，64 次平均能猜中 4 次。两组均未建立可靠的人物与物品对应。旧自然文本仍是公开诊断，当前成绩无法外推到自由聊天。

实际输入 `mi wile e kili. jan pona mi li wile e kala.`，两组均回 `pona.`。追问 `mi wile e seme?`，两组均回 `sina wile e nena.`，应为 `sina wile e kili.`。10M 对练过的 `mi pilin ike.` 回 `a. seme li lon?`，加一个 mute 就变成 `a. seme li seme li seme?`。这也是下一轮需保留改写检查的原因。[3M 全记录](../experiments/dialogue-v1/3M.json) · [10M 全记录](../experiments/dialogue-v1/10M.json)

## 复现

Windows、Python 3.9.13、PyTorch 2.0.0+cu118、RTX 3050 Laptop 4096 MiB、FP32、AdamW。3M 与 10M 训练循环各 15.16、18.28 秒。PyTorch 分配峰值分别为 109.61、246.48 MiB，保留峰值 126、298 MiB。Windows 每约 250 毫秒采样，进程专用显存最高采到 216.69、388.69 MiB，各有 59、69 次读数。采样间瞬时峰值未知。14 项测试通过，CPU 10M 从第 1 步续到第 2 步成功，独立生成样例为 12 个空格并触及长度上限。报告的 train_nll 只测前 64 条全文。旧版通用训练日志中的三个续写样例另保留，正式对话用 chat.py。

~~~powershell
foreach ($size in "3M","10M") {
    $dir = "runs/reproduce-dialogue/$size"
    .\run_local.ps1 train.py --mode dialogue --size $size --objective qa-answer --steps 400 --device cuda --out $dir
    .\run_local.ps1 chat.py "$dir/last.pt" --device cuda --eval-out "$dir/answers.json"
}
~~~

嵌入式 Python 先设置 JAN_LILI_PYTHON，或使用常规 Python 替换脚本入口。下一步是[单人复述与改写对照](project-plan.md)。
