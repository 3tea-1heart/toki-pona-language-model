# A4 · 看对了位置，为什么还会说错？

2026-12-14。用 [A3 的同一套教材](wording-v1.md)增加一项练习，让模型说到物品前，先用一个注意力头给原文中的对应位置打分。注意力头是模型里给前文不同位置分配权重的一个单元。我们指定第六层的第一个头。普通推理不提供位置，也不替模型填空。[训练前方案](../experiments/guided-v1/protocol.md)在提交 `9473c2c` 固定。

例如用户说 `mi wile e kili. jan pona mi li wile e kala.`，再问朋友想要什么。训练时在模型读完 `jan pona sina li wile e ` 后，要求它预测 `kala`，还让这个头指向原文的 `kala`。其他位置照常训练。只用本项目的合成教材，答案物品在陈述里唯一，遇到歧义直接报错。推理阶段不运行找训练标签的代码。

## 位置、词语和对话分开查

先把每个训练答案给到物品前一格，记录注意力最高的位置是否正确，以及词表上得分最高的词是否正确。两项的分母都是 5,376。指定头的命中数是训练后追加的诊断。未加位置标签时，模型完全可以用其他头传递信息。

| 种子 | A3 指对位置 | A4 指对位置 | A3 写对物品 | A4 写对物品 |
|---|---:|---:|---:|---:|
| 41 | 0 | 5,376 | 336 | 336 |
| 42 | 22 | 5,375 | 3,875 | 1,767 |
| 43 | 0 | 5,376 | 3,818 | 4,287 |

种子 41 的指定头每次都选对位置，输出层仍有 5,292 次猜 `supa`，另 84 次猜 `kasi`。一个头的位置信号还要经过其他层，最终词表由整套网络计算。此处能确认两个指标分离，无法仅凭注意力推断模型使用了哪条信息。[训练集完整计数](../experiments/guided-v1/fit.json)

接下来让模型自由回答。下表每格按种子 **41、42、43** 排列。两组所有首答均为 32/32，因此整段通过数与两问全对数相等。物品命中只看回复是否恰好提到一个物品且正确，单问要求完整句子与正常结束。

| 输入 | A3 整段 /32 | A4 整段 /32 | A4 物品 /64 | A4 单问 /64 |
|---|---|---|---|---|
| 原句 | 0、0、1 | 0、0、20 | 4、19、52 | 4、19、52 |
| 陈述加 o kute e ni: | 0、0、1 | 0、0、16 | 4、16、48 | 4、16、48 |
| 追问加 sina sona ala sona? | 0、5、17 | 0、0、0 | 4、22、25 | 4、22、0 |
| 两处一起改 | 0、7、17 | 0、0、0 | 4、21、23 | 4、21、0 |
| 新陈述 o kute e toki mi. | 0、0、1 | 0、0、17 | 4、18、49 | 4、18、49 |
| 新追问 sina ken ala ken pana e sona? | 0、3、13 | 0、0、0 | 4、21、21 | 4、21、0 |

旧问候和时间短语各 8 段，A4 两项都是 0、0、4 段通过。种子 43 原句进步明显，但新追问仍为 0。面对「你知道吗？我想要什么？」会答 `sina e soweli.`，既没给出应有的动作，也把水果说成了动物。[实际输出](../experiments/guided-v1/unseen/guided-43.json) · [全部条件与结束原因](../experiments/guided-v1/summary.csv)

没有达到各条件三种子分别 24/32 的要求。保留这一版普通生成，下一项在同样的权重上检查能否让注意力直接影响物品选词。[A5 方案](../experiments/pointer-v1/protocol.md)

## 复现

A4 与 A3 多措辞组的全部 7,168 行逐字、逐行相同。每批 78 个回答词元的损失加上 6 个位置的损失，一起除以 78。共 69,888 个回答词元和 5,376 个位置标签。增加了训练计算量。参考 [Garg 等人的词语对齐目标](https://aclanthology.org/D19-1453/)，这里把位置标签用于单向生成模型内部的一个头。

本机 Windows 11、Python 3.9.13、PyTorch 2.0.0+cu118、RTX 3050 Laptop 4096 MiB。仍为 2,982,720 参数、FP32、AdamW、128 个位置。GPU 训练循环分别用时 30.55、51.86、56.22 秒，期间 CPU 也在跑评测。PyTorch 最高分配 184.01 MiB、保留 232 MiB，Windows 约每 250 毫秒采样，取得 120、203、218 个样本，进程专用显存最高采到 324.69 MiB。采样间峰值未知。留出作者的全文平均负对数似然为 12.87、10.52、11.03。单独生成 `toki!` 后的文本，三个种子分别出现循环、连写和空回复。

在仓库根目录执行。对照组的 `varied` 权重可用 [A3 命令](wording-v1.md)复现，再对这三份权重补跑下方的 `--transfer` 和 `item_fit.py --alignment`。

~~~powershell
foreach ($seed in 41,42,43) {
    $dir = "runs/reproduce-a4/guided-$seed"
    .\run_local.ps1 train.py --mode guided --objective qa-answer --fixed-train-shape --seed $seed --steps 896 --device cuda --out $dir
    .\run_local.ps1 chat.py "$dir/last.pt" --eval-out "$dir/original.json"
    .\run_local.ps1 chat.py "$dir/last.pt" --unseen --eval-out "$dir/unseen.json"
    .\run_local.ps1 chat.py "$dir/last.pt" --paraphrase --eval-out "$dir/reword.json"
    .\run_local.ps1 chat.py "$dir/last.pt" --transfer --eval-out "$dir/transfer.json"
    .\run_local.ps1 item_fit.py "$dir/last.pt" --device cuda --alignment --out "$dir/fit.json"
}
.\run_local.ps1 wording_report.py --guided
~~~

最后一行读取仓库已发布的逐题回答，验证权重摘要字段一致并重算各项成绩。
