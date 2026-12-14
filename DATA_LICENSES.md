# 数据卡与第三方许可

0.3 首试的 dialogue.py 为本项目新编的程序合成教材，固定词项与措辞，未获熟练使用者审订。experiments/dialogue-v1 保存本机两档模型输出及日志。训练仅从教材生成，24 句旧作者文本仅作诊断。外部模型卡和论文用于设计参考。[新计划及出处](docs/project-plan.md)

后续 experiments/recall-v1、experiments/roles-v1 同样使用项目程序产生的对话。引用模式的原句来自该题自己的合成陈述。留出物品对、改写和生成记录仅供评测。无用户私聊、盲审原文或外部教师回复参与本轮训练。

experiments/wording-v1、experiments/guided-v1、experiments/pointer-v1 沿用上述合成来源。措辞扩展由程序添加，位置标签只从训练对话内部得出。复制开关仅改变推理。相关论文作为方法参考，没有引入论文数据、代码或权重。问候、时间短语、新前缀和句内变化评测继续隔离。

采集日 2026-12-06（上海）。原件压缩文件的 URL、字节数和 SHA-256 在 [数据清单](data/sources.json)。可直接使用仓库快照重现实验；重新下载的日期可能影响 Tatoeba 文件的哈希。

| 资产 | 作者、来源与许可 | 本项目的处理 |
|---|---|---|
| data/words.json、linku-index.json | lipu Linku 社区，sona 仓库 b1c75625；[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 从 v2 词条抽取拼写、出处分类和历年用量，排序生成索引，派生文件同许可。字形、字体和释义单独核验。 |
| data/cc0.json | [Tatoeba 官方导出](https://tatoeba.org/en/downloads)，CC0 1.0 子集。每条记录含句子 ID、作者和链接 | 提取道本语、保留原文并按规范化文本精确去重。82 条来自 4 位贡献者。原生/翻译及人工质量未经逐句核验。许可证说明见 [CC0](https://creativecommons.org/publicdomain/zero/1.0/)。 |
| .local 中的 Tatoeba detailed | Tatoeba 社区，一般文本 CC BY 2.0 FR，部分另有 CC0 | 本次用 80,566 行查询作者，只分发上述 CC0 子集。以后用一般文本需保留署名、版本和链接。 |
| worlds.py 的运行产物 | 项目程序根据持有关系生成的人工模板和答案 | 单独标注 procedural，变体共享结构；数量不能当作独立人类经验数。 |
| .local/peer.onnx 与对应词表 | [sup-computer/pona-nanogpt-1](https://huggingface.co/sup-computer/pona-nanogpt-1)，MIT | 按固定 revision 下载，由 CPU 推理；此次仅记录一次交流。 |
| 其他教师输出、Wiki 与私聊 | 按服务、上游权重或文本逐项登记 | 公开仓库没有纳入这些训练文本。项目 MIT 许可覆盖原创代码。 |

固定 178 种拼写涵盖这版 Linku 主表。使用层级为 core 119、common 10、uncommon 12、obscure 37。书籍分类与使用度互为独立字段。社区新造词、sandbox 词和专名可以通过 UTF-8 表示。核心教学从高频词开始，文学保留罕见用法。空格、制表符、字母数字、标点、换行和 Markdown 都可通过字节通道表达；输入接口接收合法 Unicode 文本。训练语料仅使用拉丁书写，其他文字的字节往返只用于保真。

当前验证集封存作者 hecko 的 24 条，另外 58 条用于混合开发实验。四个作者的分布极偏；这批公开样本只能当开发验证。正式语料按作品、译本家族与作者分组，先精确去重，再对词 5-gram MinHash 候选复核相邻段落；短句人工判重，合法问候不按机械相似度删除。分组完成后再分训练、验证、封存测试。抽检要同时覆盖对话、百科、诗和零碎短语。

第二轮的 100 份候选与审核状态见[盲审说明](docs/corpus-review-v1.md)。这批材料未进入训练；逐篇著作权、撤回状态、原作／译作身份及再分发条件仍待对照原站核验。

experiments/teacher-v1 和 experiments/teacher-v1-one-example 为官方 Qwen2.5-0.5B-Instruct-GGUF 生成的开发诊断记录。上游权重卡标注 Apache-2.0，权重单独下载；本文本标记为教师合成、未获准进入训练。对应事实为程序生成，示例为项目编写，原始回复、初审和将来的人工改稿需分别保存。[模型与实验出处](docs/teacher-diagnostic.md)
