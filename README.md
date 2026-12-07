# jan lili · 道本语小语言模型

如果把故事中两个人的名字互换，一个小模型还能答对谁拿着书吗？jan lili 从随机权重学习道本语（toki pona），用这种可以核对答案的小问题研究语境、组合和记忆。最终希望你能在 DeepSeek Harness（DSH）中与它对话，选择拉丁字、sitelen pona 和中日英译文。

**第一版已经在 RTX 3050 Laptop 上训练了 298 万参数。** 八个例子的小实验能背熟句子并恢复训练。混合语料实验对 16 个持有关系问题自由作答，准确数为 **0/16**。目前适合学习训练流程；日常聊天、诗歌、翻译显示和 DSH 是后续里程碑。原始分数、失败回答与参数配置都随仓库提供。

## 第一课，从一句话看懂训练

`akesi li suwi tawa mi.` 可以读作“我觉得这只爬行动物很可爱”。给模型看开头 `akesi li`，让它猜下一个词元。猜错一个位置，训练程序就微调一遍权重的方向；实际运行时，一批句子的许多位置一起计分。这里空格也占一个词元。模型在八例实验结束时接出了 ` suwi tawa mi.`，还学会了结束这一句。[原句及作者](https://tatoeba.org/en/sentences/show/9146308)

第二步，用它没见过的名字来提问。代码告诉它甲有书、乙有水果，再问书在谁手里。改动一个名字，正确答案也要跟着改。训练误差很低仍可能答错这一题。这是本项目值得继续做的地方。

## 自己跑一次

在仓库根目录用有 PyTorch 2.0 或以上、支持 SDPA 的 Python。已实测 Python 3.9.13、PyTorch 2.0.0+cu118；普通 CPU 也能运行。仓库自带固定的词表和 CC0 样本，以下主实验无需联网。Windows 嵌入式解释器可设置 `JAN_LILI_PYTHON` 为现有解释器路径，并把每条命令的 `python` 换为 `.\run_local.ps1`。

~~~shell
python test_basics.py
python model.py
python train.py --mode fit --device cpu --steps 75 --out runs/lesson
python train.py --mode fit --device cpu --steps 100 --resume --out runs/lesson
python generate.py runs/lesson/last.pt "akesi li"
python train.py --mode mix --device cpu --steps 100 --out runs/mix
python benchmark.py runs/mix/last.pt --out runs/mix/benchmark.json
~~~

有可用的 NVIDIA CUDA 版 PyTorch 时，可把训练和评测设备改为 `--device cuda`。输出目录已有权重时，续跑使用更大的总步数或另选目录。最后一个 JSON 保存每一道题的原文、答案、模型续写和结束原因。

想听两个模型接话，在同一 Python 中准备 NumPy 和 ONNX Runtime，再运行 `python peer.py runs/lesson/last.pt`。首次会拉取固定版本的社区权重到本机。一次往返就停止。已实测社区模型回了一句，jan lili 随即输出结束符。想复核原始数据时运行 `python prepare.py`；上游导出滚动更新，哈希变动会提醒建立新快照。

## 阅读顺序

第二轮已把 100 份真实社区材料整理成待审清单，其中 8 份按作者预留。正文与署名索引保存在本机，仓库提供筛选程序、统计和复核办法。[语料盲审与恢复说明](docs/corpus-review-v1.md)

第三轮在 CPU 上测了千问教师。给它一个道本语示例后，32 份输出全有指定格式，只有 3 段叙述完整保留原事件。逐题资料可用于学习如何核查教师改写。[教师诊断与复现命令](docs/teacher-diagnostic.md)

第四轮用同一 3M 模型比较字符名字与临时编号。三次绑定实验得分为 4/16、0/16、0/16；其中 4 分可由固定选一个编号解释。原题总答“第二个出场的人”可得 12/16。后续实验将平衡正确答案的位置。[名字绑定实验](docs/entity-experiment.md)

第五轮已在 32 对平衡题上测试转手教材。三个种子都从 0/64 提到 32/64，但每个模型全程只报一个名字，成对全对均为 0/32。报告附有只改一句话便能看见错误的例子。[转手方向对照与下一步计划](docs/transfer-v2.md)

第六轮做了 15 次 3M 短训练。同一故事分别问衣服和容器时，三个使用双问题教材的模型都能在开发题上答对 48/64 单题，但在物品归属不同的 16 段故事上，全都未能把两问同时答对。报告展示了如何用同一个故事分辨模型在读物品还是在选出场位置。[训练对照、真实错例和复现命令](docs/objective-v3.md)

仓库还保留了一组独立的 Qwen3-0.6B CPU 对照。道本语强制二选一时，它在有前文和去掉前文两种条件下都得 16/32；选项位置偏好掩盖了对上下文的反应。这个实验的题目只供评测。详见[原实验首页](README.context-v0.1.md)与[原始记录和复现步骤](experiments/context-v0.1/README.md)。本项目的 3M 结果使用另一套自由回答题。

| 想知道什么 | 打开 |
|---|---|
| 为什么选 3M、何时值得尝试 0.5B、怎样学到下一步 | [项目计划书](docs/project-plan.md) |
| 哪些社区文本能用、现成模型各有什么用途 | [调研与第三方清单](docs/research.md) · [数据卡与许可](DATA_LICENSES.md) |
| 让程序、千问和人类分别出什么题 | [教学与教师提示词](docs/prompts.md) |
| 怎样公平比较、冻结什么、分数如何解释 | [toki sona 评测协议](docs/benchmark.md) |
| 本机的实测结果与恢复点 | [实验记录与模型卡](docs/first-run.md) · [逐题记录](experiments/mix-benchmark.json) |
| 让下一个开发者或 AI 接手 | [AGENTS.md](AGENTS.md) |

模型代码采用 MIT。词表、句例、社区模型分别沿用自己的许可。
