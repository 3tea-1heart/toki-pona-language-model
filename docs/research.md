# 社区与开源模型调研

核验于 2026-12-06。短 SHA 是此次读取的 Git/Hugging Face 修订。下列“模型卡报告”表示作者陈述。只有 pona-nanogpt-1 在本机实际加载并完成生成。

## 现有道本语模型

| 项目与修订 | 材料、来源与许可 | 给 jan lili 的启发 |
|---|---|---|
| [pona-nanogpt-1](https://huggingface.co/sup-computer/pona-nanogpt-1/tree/2062be628c40c353e0ab951d6aeef49e65a19a74)，2062be62 | 词级 nanoGPT，模型卡说明散文和固定的 122 段对话；ONNX、词表、源码 tag，MIT | 在 CPU 复现一次生成。作者记录 mi/sina 错换；需分开测语法、事实和指代。 |
| [Climb-1-Toki](https://huggingface.co/Climb-Ai/Climb-1-Toki)，a7e0c245 | 模型卡列 2.85M tied 参数、Micro-LLaMA、tiny-dialogues、Wikipesija 和句子集，有 PyTorch/GGUF，权重 Apache-2.0 | 与 3M 接近，可做统一题目的候选；其合成教材与权重分开查授权。 |
| [TokiLM](https://github.com/skorotkiewicz/tokilm/tree/e69a970b6a1680a5d3351bcb71c64ec2ff3337e7) | MIT，作者列 8.7M、4096 BPE、128 上下文，使用公开句集，有 CPU/CUDA prepare/train/chat | 很适合做子词基线。把单句包成 assistant 消息不会自动产生多轮能力。 |
| [adam-mcdaniel/toki-pona-language-model](https://github.com/adam-mcdaniel/toki-pona-language-model/tree/fe7d5df912fffc3419bb37d3c3094f4a7a785134) | README 说明是微调和多个网络语料；本次 GitHub API 没返回 SPDX 许可 | 作为已有微调路线的背景。尚未验证训练复现条件，无代码或语料被复制。 |

## 词、文章、翻译和检索

- **Linku**。固定 v2 主表，v1 已停止更新。项目可以从书籍归属和社区用量选择教学层级。词条数据 CC BY-SA 4.0，字体仍按各自许可处理。[源码和许可证](https://github.com/lipu-linku/sona/tree/b1c75625c086757e79445c6b8d050eca05edd90b)
- **Tatoeba**。官方一般文本导出标 CC BY 2.0 FR，存在逐句 CC0 子集。已下载两份 tok 导出并保留各自哈希。NetherQuartz 整理的平行库带源/目标 ID，可用来筛选翻译方向和种子句；不同语言的同一原句必须分在同一组。[官方导出](https://tatoeba.org/en/downloads) · [平行库](https://huggingface.co/datasets/NetherQuartz/tatoeba-tokipona)
- **poki Lapo**。适合作品级抽样，有作者、体裁、原作和逐篇 license 字段；镜像中实际可见 CC BY-SA、CC BY-NC 等不同条目。区分作品许可、原作许可与网站代码许可，许可不清的行先挂起。优先抽取有原始作者和可追踪修订的对话、叙事、文学，避免整库导入。[上游 066bff0e](https://github.com/kulupu-lapo/poki/tree/066bff0ecc5906485046fa98d0ed86f651f160d2) · [镜像数据卡](https://huggingface.co/datasets/NetherQuartz/poki-lapo)
- **Wikipesija 与 ilo Muni**。道本语维基已能从 tok.wikipedia.org 阅读。后续按版本、署名、站点许可和引文边界采集。ilo Muni 是词频及跨时期用法工具，适合校正教材覆盖度；社交语料来源需要另查同意和授权。一个二手语料索引页未成功读取，本表采用原始项目来源。[Wikipesija](https://tok.wikipedia.org/wiki/lipu_open) · [ilo Muni 的作者说明](https://ilo.muni.la/blog/about/)
- **语法**。telo misikeke 提供错误/风格提示，nasin.nimi.li 展示句法分析。先以其例句核验规则误报，未来采用固定修订。nasin.nimi.li 的 GitHub 元数据没有返回 SPDX 许可，当前代码独立实现两个小提示。[telo misikeke](https://telo-misikeke.gitlab.io/about.html) · [nasin.nimi.li bacef524](https://github.com/cubedhuang/nasin.nimi.li/tree/bacef5245ba65bf0ed619d8241a50260343686c1)
- **翻译**。ilo toki 1.4 模型卡明确列道本语与英语、俄语、越南语，给出了固定提示格式与 0.81 GB Q4_K_M 权重。模型元数据标 gemma。手机应用仓库 API 没返回 SPDX 许可。优先评英语直译，中日采用经验证的现成英中/英日模型作中转候选，逐方向盲测后再启用。首轮未运行翻译。[模型 f0249f88](https://huggingface.co/NetherQuartz/ilo-toki-1.4-MiLMMT-46-1b-merged) · [应用 5a6bbc43](https://github.com/NetherQuartz/ilo-toki-app/tree/5a6bbc4379c16d84bd96b7c7575de01bcf600adc)
- **检索**。NetherQuartz 的道本语 MiniLM 用 384 维表示，模型卡列最大长度 128；长文需按段和句子建索引。卡片元数据无 license 字段，公开再分发前核实。待以相同证据库对照 CPU BM25 和向量重排的 Recall@5。[模型 fc2b1d94](https://huggingface.co/NetherQuartz/paraphrase-MiniLM-tokipona)

## 神经网络、教师和近期研究

- Qwen2.5-0.5B Base（060db649）约 0.49B 总参数、0.36B 非嵌入参数、24 层、14/2 个查询/KV 头。Base 做补全参照，Instruct（7ae55760）做助教候选，两者元数据为 Apache-2.0。借用稠密架构、GQA 和分阶段数据工作流；本地只有约 3 GB 专用显存预算。[模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B) · [Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [技术报告](https://arxiv.org/abs/2412.15115)
- DeepSeek-R1 的开放项目列出冷启动、推理及强化学习路线。适合借用“能由程序验证的答案”和困难样本回收。基座、衍生模型和云 API 条款逐一登记，第一阶段采用监督学习。[仓库 0cf78561](https://github.com/deepseek-ai/DeepSeek-R1/tree/0cf78561f1d51c84a21b2190626b21116d5c68bb)
- TinyStories 展示小模型能在受限英语故事分布学到流畅性。移到道本语要保留独立的人类文学和多义表达，分别检查故事连贯与背诵。nanochat 的数据→训练→评测→推理入口可作工程参考；其成本和吞吐不套用到本机。[TinyStories](https://arxiv.org/abs/2305.07759) · [nanochat 92d63d4e，MIT](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd)
- SmolLM3 的公开配方解释了不同阶段的数据混合与文档边界；近期的 Olmicro 从 275M 起，提供多档同配方训练、中间检查点、训练日志和长上下文评测。我们优先采纳记录独立样本、逐档检验与保留检查点的做法。混合注意力只列远期消融，先让简单架构成为可靠对照。[SmolLM3](https://huggingface.co/blog/smollm3) · [Olmicro 原始报告](https://allenai.org/papers/olmicro)
- ChatGPT、DeepSeek 在线服务与自托管开放权重具有不同使用条件。按产品、账号适用条款、模型版本、输入权利、生成用途和再分发方式逐批记录。首轮云调用与付费均为零，教师生成与程序模板分栏。可先把商业教师用于出题思路，许可明确后再放行训练数据。[OpenAI 使用条款](https://openai.com/policies/terms-of-use/) · [服务协议](https://openai.com/policies/services-agreement/)
