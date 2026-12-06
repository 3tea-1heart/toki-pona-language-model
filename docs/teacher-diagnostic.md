# 第三课 · 一个示例教会了什么？

2026-12-07，我们在本机用 Qwen2.5-0.5B-Instruct 改写了 32 个程序生成的世界。程序把正确持有人直接给老师，任务是写出忠于事实的道本语教材。第二遍仅在提示中加入一个独立示例：Pisu 把水果给了 Neli。模型权重、题目顺序、解码参数保持一致。这个干预是在看过第一轮输出后决定的，因此是开发诊断。

| 同一批 32 题 | 无示例 | 加一个示例 |
|---|---:|---:|
| JSON 可解析且四个教学字段各有正文 | 22 | 32 |
| 叙述出现 `li jo e` 或 `pana e` | 0 | 32 |
| 叙述保留具体物品、双方、方向、否定、不确定性与完整事件顺序 | 11 | 3 |
| 道本语教材的正文、所有者问题、答案及依据共同通过初审 | 0 | 2 |
| 正常结束 / 请求累计耗时 | 32 / 28.40 秒 | 32 / 37.90 秒 |

前两行由程序计数。第三行由 Codex 对 64 个原始输出逐题对照事实标注，忽略输出语言，可按可读正文评语义，即使外围 JSON 损坏；泛称“东西”不能替代指定物品。第四行要求使用道本语并正确完成全套任务。省略专名前通名等自然度问题单独留给熟练者。两条通过初审的是 give-02 和 give-06，二者都是简单转手。熟练者自然度评分及正式获准训练条数目前分别为未评、零。[逐题标注](../experiments/teacher-v1/paired-review.tsv)

最容易漏掉的错误出现在 relay-01。原世界是 Saku → Ema → Walo；加示例后的正文改成 Saku → Walo。模型随后正确写出 Walo 持有书。只核对最后一个名字，就会把这份教错经过的教材收下。keep-02 把“没有给”写成“给了”；unclear-03 把两个可能的收件人都写成已收到，随后选择其中一个。加例组在否定、连续转手、收件人不明三类上各 0/8 份叙述完整保真。

这次对比表明**模仿句式和保留事件可以朝不同方向变化**。数据只覆盖四种结构，每类八个变体。Q8 量化、英文系统提示和给定金答案都是本次条件，不能据此概括更大千问、未量化版本或所有提示词。当前不放行该教师批量生产教材，也不启动 QLoRA。先用程序事实和人工审过的自然表达扩充独立开发材料。读者可以亲自看 relay-01：如果 Walo 确实拿到了书，故事里还少了谁？

## 复现与审稿

Windows x64，i7-12700H，Python 3.13.16，llama.cpp b13032（845648f8a），纯 CPU、6 线程、单并发、上下文 2048。两组均使用贪心解码、seed 4107、每次最多 224 个输出词元。实际分别输出 1540、2133 个词元。运行中只连接本机回环地址，服务随程序退出。冷启动、模型下载和哈希检查未计入上述请求耗时。此次未采集 GPU 显存，也未调用云教师。

下载 [官方 Q8_0 权重](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) 与 [llama.cpp Windows CPU x64 b13032](https://github.com/ggml-org/llama.cpp/releases/tag/b13032)，权重放在 `.local/teacher-q8.gguf`，运行时解压到 `.local/llama-b13032`。运行器强制核验权重 SHA-256；此次下载的 CPU ZIP SHA-256 为 `04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68`。在仓库根目录执行：

~~~powershell
python teacher_probe.py --server .local/llama-b13032/llama-server.exe --model .local/teacher-q8.gguf --out runs/teacher-zero
python teacher_probe.py --server .local/llama-b13032/llama-server.exe --model .local/teacher-q8.gguf --one-example --out runs/teacher-one
python score_teacher.py
~~~

两份公开记录保存完整提示词、权重修订、解码配置、逐题源事实、原始输出、停止原因和词元数。两遍复用同样 32 个世界，共 64 个输出。新运行请指定新目录。评分脚本重算已发表数据，校验正文指纹，变化的输出需要重审。[无示例记录](../experiments/teacher-v1/run.json) · [加示例记录](../experiments/teacher-v1-one-example/run.json)

本机 `.local/teacher-blind-v1/reader.csv` 已将两组原始回答混排，`key.json` 独立保存对应关系。审稿者只看 reader 表，填写自然度 1–5、从文字读出的事件和问题；管理员再核对世界。可用 `python score_teacher.py --blind-dir .local/teacher-blind-copy` 生成新副本。盲表不揭示组别，但语言差异可能让读者猜到实验条件。此次实验不读取社区预留文本或 Qwen3 评测目录。
