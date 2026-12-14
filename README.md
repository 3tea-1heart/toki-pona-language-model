# jan lili · 道本语小语言模型

jan lili 是从零训练的道本语小模型。当前实验让你告诉它自己和朋友想要什么，随后分别问两个人的需求。你可以让它直接回答，或让它先引用一句原话，再核对物品和人称。[项目计划](docs/project-plan.md) · [首次尝试](docs/dialogue-v1.md) · [单人复述与干扰句](docs/recall-v1.md)

## 运行 0.3 对话实验

**最新进展，2026-12-14。** 用一个注意力头找出物品，再让它影响下一词的选择。开启实验选项 `--pointer` 后，原句和两种新陈述开头在三次训练中都通过 32/32 段。追问前加「你知道吗」后，三个种子分别通过 32、29、0 段。它还不能稳定应对自由改写。这个开关只在 16 个物品之间分配概率，默认关闭。

[A2 双人问答](docs/roles-v1.md) · [A3 增加措辞](docs/wording-v1.md) · [A4 指出物品位置](docs/guided-v1.md) · [A5 复制、失败样例和本机速度](docs/pointer-v1.md)

在装有 PyTorch 的 Python 环境中从仓库根目录运行。下面的 3M 专项模型训练 896 步。已有权重可跳过训练，输入空行结束交谈。只用 CPU 时也能运行。

```sh
python train.py --mode guided --objective qa-answer --fixed-train-shape --seed 41 --steps 896 --out runs/guided-v1/guided-41
python chat.py runs/guided-v1/guided-41/last.pt --pointer
```

试着先说 `mi wile e kili. jan pona mi li wile e kala.`，再问 `mi wile e seme?`。重新开始一次对话，重复同一陈述，这次问 `sina sona ala sona? jan pona mi li wile e seme?`。两次应分别答水果和鱼。去掉 `--pointer` 可以比较同一份权重的原始回答。当前训练只覆盖这种两轮任务，窗口上限为 128 个词元。下方保留 0.2 的训练和对照。

只想核对成绩可以运行 `python wording_report.py --pointer`。它从仓库保存的回答重算分数，不需要模型权重。运行时省略 `--pointer` 核对 A3，改成 `--guided` 核对 A4。

## 现在能做什么

- 在普通 CPU 上用随仓库提供的数据训练一个 **298 万参数**的模型，保存进度、续跑并生成短文本。
- 用持有和转手题测试模型是否跟住前文。报告保留逐题输出、配对分数和简单策略的基线，不把背熟句子当成理解。
- 阅读独立的社区语料筛选、千问教师和证据核对对照。它们不是 jan lili 的训练成绩。

## 从一次小训练开始

**只想了解项目？** 先看[首轮实验和模型卡](docs/first-run.md)与[转手题的失败样例](docs/transfer-v2.md)，不需要下载权重或安装工具。

**想自己跑？** 在仓库根目录使用有 **PyTorch 2.0+** 的 Python 环境，CPU 即可。已记录的首轮环境是 Windows 11、Python 3.9.13、PyTorch 2.0.0+cu118 和 RTX 3050 Laptop。装好依赖后，下面的主实验使用随仓库提供的快照，可离线运行，不需要下载权重。

```sh
python test_basics.py
python model.py
python train.py --mode fit --device cpu --steps 75 --out runs/lesson
python train.py --mode fit --device cpu --steps 100 --resume --out runs/lesson
python generate.py runs/lesson/last.pt "akesi li"
```

第一条检查词元、语境与模型基础行为；第二条显示各配置的参数数目，并不等于训练了这些配置。第三条把小模型训到 75 步，第四条从原位置继续到**总共 100 步**；输出 `last.pt` 是检查点，`report-0-75.json` 和 `report-75-100.json` 保存各段的损失、训练量和生成样例。首轮参考输出曾把 `akesi li` 补成 `akesi li suwi tawa mi.`，不能用这个背过的句子衡量语境理解。[句例来源与作者](https://tatoeba.org/en/sentences/show/9146308)

复现首轮自由回答对照：

```sh
python train.py --mode mix --device cpu --steps 100 --out runs/mix
python benchmark.py runs/mix/last.pt --out runs/mix/benchmark.json
```

最后一个 JSON 保留原题、模型回答与结束原因；可对照[仓库中的首轮输出](experiments/mix-benchmark.json)。想复现较新的转手实验，按[转手对照的命令](docs/transfer-v2.md#如何复现)分别跑 `mix` 和 `transfer`，再用 [transfer_bench.py](transfer_bench.py) 评估。不要把公开开发题拿去做训练或提示词优化，再用同一题宣称泛化。

- **已有同名目录：**另开目录，或用相同的数据、配置和种子加 `--resume`；续跑步数必须大于保存的步数。
- **Windows 与显卡：**使用 CUDA 版 PyTorch 才能切到 `--device cuda`。嵌入式解释器可给 `JAN_LILI_PYTHON` 指定路径，再将命令的 `python` 换成 `.\run_local.ps1`，见[本地启动脚本](run_local.ps1)。公开显存是细分口径和短跑采样结果，不是所有设备的承诺。
- **可选本机双模型接话：**安装 NumPy 和 ONNX Runtime 后，运行 `python peer.py runs/lesson/last.pt`。首次会联网取固定版本的社区模型，之后只做一次往返；这不是多轮聊天。只加载自己信任的本地检查点。

## 项目架构

主流程是 **快照与程序教材 → 文本编码 → 小模型训练或生成 → 本地评测与报告**。模型权重放在本地运行目录，不随 Git 分发。

| 部分 | 入口 | 做什么 |
| --- | --- | --- |
| 数据 | [prepare.py](prepare.py)、[data/sources.json](data/sources.json)、[数据卡](DATA_LICENSES.md) | 记录 Linku 词表投影与 Tatoeba CC0 样本的来源、版本和指纹。只有重新抓取源快照才需要联网。 |
| 编码 | [tokenizer.py](tokenizer.py) | 词表中的词使用固定编号，其他字符可由 UTF-8 字节表示；可选把一段文本里显式介绍的人名绑到局部编号，再还原成原名。编号不跨故事共享。 |
| 模型 | [model.py](model.py)、[configs.json](configs.json) | 从左到右预测下一个词元的 Transformer，包含 RMSNorm、旋转位置编码、分组查询注意力与 SwiGLU，输入和输出共享词嵌入。实际训练过 2,982,720 与 9,508,160 参数，训练上下文 128。 |
| 对话 | [dialogue.py](dialogue.py)、[chat.py](chat.py) | 早期混合对话用 dialogue，单人复述用 recall，双人直接回答和先引用再回答分别用 direct、quote。chat.py 按检查点选择相应评测。 |
| 训练与生成 | [train.py](train.py)、[generate.py](generate.py) | 小样本拟合（`fit`）、混合数据（`mix`）或转手教材（`transfer`）；保存优化器、步数和训练身份信息。生成脚本从检查点续写提示词。 |
| 题目与评测 | [worlds.py](worlds.py)、[benchmark.py](benchmark.py)、[transfer_bench.py](transfer_bench.py) | 先在程序里计算谁最后拿到物品，再生成题目和答案；分开统计逐题正确率和交换交付方向后两题都对的比率，并保留失败输出。 |
| 外部对照 | [peer.py](peer.py)、[教师诊断](docs/teacher-diagnostic.md)、[Qwen3 证据对照](https://github.com/3tea-1heart/toki-pona-language-model/tree/research/qwen-context-holdout-v02/experiments/claim-check-v0.4) | 社区模型只做单轮接话；教师改写和证据核对各有独立协议，不把它们的输出当作原生小模型的成绩。 |

`prepare.py` 是重新抓取和核对公开数据的入口，不是日常启动步骤；上游导出可能更新，重建前先看[数据来源与许可](DATA_LICENSES.md)。

## 实验沿革

| 阶段 | 做到了什么 |
| --- | --- |
| [首轮训练](docs/first-run.md) | 在 RTX 3050 Laptop 上跑通训练、续跑和生成；混合语料模型在 16 道持有题上答对 0 道。 |
| [社区语料](docs/corpus-review-v1.md)与[教师测试](docs/teacher-diagnostic.md) | 整理了 100 份待审材料；一次带示例的教师对照中，32 个输出都符合格式，但只有 3 段完整保留了原事件。 |
| [名字绑定](docs/entity-experiment.md)与[转手对照](docs/transfer-v2.md) | 转手实验的三个种子在 64 道平衡题上都达到 32 道正确，但每个模型都只报一个名字，32 对题没有一对全答对。 |
| [第六轮训练与双问题诊断](docs/objective-v3.md) | 完成 15 次 3M 短训练。双问题教材组三次均答对 48/64 道开发题；固定故事、改问另一件物品时，物品归属不同的 16 段故事中，能两问都答对的均为 0 段。 |
| [第七轮物品搭配与续训](docs/items-v4.md) | 把一半教材中的工具换成石头，并将两组等量续到 800 步。新组有两个种子答对全部 72 条教材，三个种子在留出的衣物和容器组合上均为 0/16 个问题对。 |
| [第八轮训练策略](docs/graph-v5.md) | 改用同批对照问答，在词频相同的两种教材上训练。衣物和容器两问都对的成绩分别为 0、6、6 对和 8、6、0 对（各 16 对），教材搭配的优势随种子变化。 |
| [独立 Qwen3 对照](experiments/context-v0.1/README.md) | 用现成模型检查选项偏差；[研究分支](https://github.com/3tea-1heart/toki-pona-language-model/tree/research/qwen-context-holdout-v02/experiments/claim-check-v0.4)另有选句与证据核对实验。 |

为什么同时报告「逐题」和「成对」？例如问 `jan seme li jo e len?`（谁拿着衣物），把一句话从「Meli 把衣物交给 Telo」改成「Telo 把衣物交给 Meli」，答案也应该反过来。一个始终答 Telo 的模型也能在平衡题上拿一半，但同一对从不会全对。转手实验里，「只答最后一次交接的收件人」这一简单规则得到 48/64、16/32 对，超过第五轮的三个模型。第六轮的双问题教材组三次都追平了这条规则，详情见上表。

### 后续核查：原生模型与证据核对分开看

- [原生模型 · 说话者对照](https://github.com/3tea-1heart/toki-pona-language-model/blob/224fee0a012e1de2939a74d9f62b6a1ba22d0f13/experiments/native-speaker-audit/README.md)：重算六份既有输出。衣物与容器不换主人、只换最后开口的人时，一个种子的答案在 16 对上全部改变。两种物品组合均无任何八题组全对。这是同模板诊断，不是泛化成绩。
- [Qwen3 保存输出 · 整段证据核对](https://github.com/3tea-1heart/toki-pona-language-model/blob/323bf6a2f8f25c4c8d614deff5830a8cd8edb637/experiments/all-evidence-v0.5/README.md)：用同一个规则核对器读整段，旧开发集的道本语有据答案从 5/8 到 8/8，原来 8 道英／道本语应拒答题仍全部拒答。没有重新运行 Qwen3、训练原生模型或把核对器合并到主线。

先验证模型能否跟住一个从没见过的名字和一次物品转手，再考虑扩大模型。道本语聊天、象形文字（sitelen pona）、可选中日英翻译和 DeepSeek Harness 接入是[后续规划](docs/project-plan.md)，不是当前功能。

[评测协议](docs/benchmark.md) · [调研与第三方清单](docs/research.md) · [教学与教师提示词](docs/prompts.md) · [开发交接](AGENTS.md) · [数据来源与许可](DATA_LICENSES.md) · [代码 MIT 许可](LICENSE)
