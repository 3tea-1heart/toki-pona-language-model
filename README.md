# jan lili · 道本语小语言模型

把故事里两个人的名字互换，小模型还知道书在谁手里吗？jan lili 是一个从零训练的道本语（toki pona）模型实验。它把日常语境里的小问题做成可复现的测试：谁拿着什么、东西交给了谁、换个名字后答案该不该变。它适合想亲手训练小模型，或想研究模型如何跟踪指代的读者，**目前不是可用的聊天机器人**。

## 现在能做什么

- 在普通 CPU 上用随仓库提供的数据训练一个 **298 万参数**的模型，保存进度、续跑并生成短文本。
- 用持有和转手题测试模型是否跟住前文。报告保留逐题输出、配对分数和简单策略的基线，不把背熟句子当成理解。
- 阅读独立的社区语料筛选、千问教师和证据核对对照。它们不是 jan lili 的训练成绩。

## 从一次小训练开始

在仓库根目录使用已安装 **PyTorch 2.0+** 的 Python 环境。安装好依赖后，主实验可离线运行，不需要下载模型权重。

```sh
python test_basics.py
python model.py
python train.py --mode fit --device cpu --steps 75 --out runs/lesson
python train.py --mode fit --device cpu --steps 100 --resume --out runs/lesson
python generate.py runs/lesson/last.pt "akesi li"
```

想复现第一轮自由回答测试，再运行：

```sh
python train.py --mode mix --device cpu --steps 100 --out runs/mix
python benchmark.py runs/mix/last.pt --out runs/mix/benchmark.json
```

训练过同名目录时可另选输出目录。CUDA 配置、Windows 入口和可选的社区模型交流见[首轮实验记录](docs/first-run.md)。

## 实验沿革

| 阶段 | 做到了什么 |
| --- | --- |
| [首轮训练](docs/first-run.md) | 在 RTX 3050 Laptop 上跑通训练、续跑和生成；混合语料模型在 16 道持有题上答对 0 道。 |
| [社区语料](docs/corpus-review-v1.md)与[教师测试](docs/teacher-diagnostic.md) | 整理了 100 份待审材料；一次带示例的教师对照中，32 个输出都符合格式，但只有 3 段完整保留了原事件。 |
| [名字绑定](docs/entity-experiment.md)与[转手对照](docs/transfer-v2.md) | 转手实验的三个种子在 64 道平衡题上都达到 32 道正确，但每个模型都只报一个名字，32 对题没有一对全答对。 |
| [独立 Qwen3 对照](experiments/context-v0.1/README.md) | 用现成模型检查选项偏差；[研究分支](https://github.com/3tea-1heart/toki-pona-language-model/tree/research/qwen-context-holdout-v02/experiments/claim-check-v0.4)另有选句与证据核对实验。 |

先验证模型能否跟住一个从没见过的名字和一次物品转手，再考虑扩大模型。道本语聊天、象形文字（sitelen pona）、可选中日英翻译和 DeepSeek Harness 接入是[后续规划](docs/project-plan.md)，不是当前功能。

[评测协议](docs/benchmark.md) · [调研与第三方清单](docs/research.md) · [教学与教师提示词](docs/prompts.md) · [开发交接](AGENTS.md) · [数据来源与许可](DATA_LICENSES.md) · [代码 MIT 许可](LICENSE)
