# 第六课 · 模型根据哪一次交接回答？

把一件衣服从甲交给乙，再把一个容器从乙交给甲。只问「最后谁拿着容器？」，背下最后出现的收件人就能答对。改问「谁拿着衣服？」，才能看出模型有没有把物品和收件人对应起来。这一轮继续在本机训练 2,982,720 参数的 jan lili，保留第五轮的 64 道公开开发题和全部失败回答。[实验设计](../experiments/objective-v3/protocol.md) · [题目与事实](../experiments/transfer-v2/cases.json)

## 第 100 步的模型看到了交接方向吗？

先分别给模型看正确答案和另一个名字组成的答案。程序把模型分给每个答案词元的对数概率相加，包括句号和结束标记 EOS。两个总分相减得到偏好差。交换交付方向后，若模型能跟着改选正确的人，同一对题的分差应当反号，而且两题都要选对。

第五轮三个转手模型在 32 对开发题上都没有反号。在种子 41 上，32 对分差都向正确方向移动，但原偏好绝对值的中位数为 0.224，交换方向引起的变化绝对值中位数仅 0.00139。另两个种子分别为 0.412 对 0.00066、0.127 对 0.00080。三个静态对照也都未答对一整对。把文档内人物对应的两个编号互换后，六个模型的成对正确数仍为零。[逐题分数](../experiments/objective-v3/margins.csv)

## 同一份权重，再学 200 步

每个种子从原第 100 步检查点分两路，沿用相同的教材、抽样顺序、学习率和优化器历史。一组预测整篇；另一组在问答样本中只预测答案及 EOS，并继续全文预测 58 条社区句子。训练按有效词元加权，因此后者也改变了社区句子和问答的相对贡献。两组每一步计算的输入位置数相同。

| 种子 | 全文组答对题数 / 64 | 答案组答对题数 / 64 | 全文组与答案组成对正确 / 32 | 旧 16 题，全文组 / 答案组 |
|---|---:|---:|---:|---:|
| 41 | 32 | 32 | 0 / 0 | 0 / 4 |
| 42 | 30 | 32 | 0 / 0 | 4 / 8 |
| 43 | 31 | 32 | 0 / 0 | 0 / 0 |

两组在 18 对已见转手教材上，按候选分数也都没有完整答对一对。旧题上的最高分 8/16 对应的模型，在八对改名题上完整答对 0 对。保留作者的 24 条社区句子上，全文负对数似然（模型预测原句的平均误差，越低越好）从约 2.59–2.61 升到全文组 3.02–3.05、答案组 2.85–3.01。当前混合配方继续训练到 300 步，已有两类指标同时停滞或变差。[训练曲线与检查点指纹](../experiments/objective-v3/summary.json) · [自由回答与结束原因](../experiments/objective-v3/generations.json)

## 只教转手时，模型学会了哪一部分？

为排查模型能否学会两条相反的回答，另外做了九次短训练。每次从随机权重出发训练 400 步，同一种子使用相同初始权重。第一组只看一对教材。第二组看全部 36 条原转手教材。第三组给每段原故事配上两个问题，一次问第一件物品，一次问第二件，共 72 条（68 条不同的完整文本）。第二、三组每步抽到的是相同故事，训练误差都只计入答案和 EOS。九次各监督 16,000 个答案词元。与前面的混合续训相比，这里同时改变了初始权重、教材配比与步数，不能据此把差异归因于单一因素。

每格按种子 41、42、43 排列。**换方向**保持问题不变，交换被问物品的赠与方向。**换问题**保持整段故事不变，依次问两个物品，只统计收件人不同的 16 段故事。两项都要求两问全部答对。

| 教材 | 自由回答训练题 | 开发题 / 64 | 换方向 / 32 对 | 换问题 / 16 对 |
|---|---|---|---|---|
| 2 条 | 2、2、2 / 2 | 48、40、32 | 16、8、8 | 0、0、0 |
| 36 条 | 34、34、34 / 36 | 48、46、48 | 16、14、16 | 0、2、2 |
| 72 条，同一故事问两样东西 | 62、70、70 / 72 | 48、48、48 | 16、16、16 | 0、0、0 |
| 总答第一次交接的收件人 | — | 48 | 16 | 0 |
| 总答最后一次交接的收件人 | — | 48 | 16 | 0 |

72 条组的教材中，去重后有 18 段故事的两件物品属于不同的人，三次训练分别能把其中 8、16、16 段的两问都答对。到了开发题，种子 41 的 64 个回答全等于第一次交接的收件人，种子 43 的 64 个回答全等于最后一次交接的收件人。种子 42 的输出各有 48 个与这两条规则一致。三次逐题正确率都是 75%，但在开发集那 16 段物品属于不同人的故事里，没有一次能把两种物品都答对。这里的规则描述只针对这 64 个回答。[逐题输出、两条规则的一致数和三组训练曲线](../experiments/objective-v3/fit.json)

例如 `jan Meli li pana e len tawa jan Telo.` 是 Meli 将衣服交给 Telo；接着 `jan Telo li pana e poki tawa jan Meli.` 是 Telo 将容器交给 Meli。种子 41 在问衣服时答 `jan Telo.`，问容器仍答 `jan Telo.`，第二次正确答案是 `jan Meli.`。两次故事、说话者和人物顺序完全相同。

只学模板的九次运行，保留作者全文误差达到 10.06–15.73。三个种子均未超过换方向的简单规则，本轮保留这些权重作诊断。下一项用同一批世界骨架和同样预算，测试训练物品的覆盖面：原教材每篇都含有 `ilo`，下一组将一半故事中的 `ilo` 平衡地换为 `kiwen`，继续为每个故事问两种物品，仍整组留出 `len + poki`。先验证模型在训练组合中是否会随问题改答，再记录对真正未见组合的迁移。独立句式与自然对话仍待验证。

## 复现入口

Windows 11、Python 3.9.13、PyTorch 2.0.0+cu118、RTX 3050 Laptop 4096 MiB。使用 FP32、AdamW、每批 8 条、每条补齐至 128 个预测位置。下列 PowerShell 从仓库根目录运行。使用嵌入式 Python 时，先让 JAN_LILI_PYTHON 指向已装 PyTorch 的解释器；常规 Python 可用 `python` 替换 `.\run_local.ps1`。原权重留在本机；新检出仓库从[第五课](transfer-v2.md)复现父检查点，然后将 `$parent` 改为相应路径。

~~~powershell
.\run_local.ps1 test_basics.py
foreach ($seed in 41,42,43) {
    $parent = "runs/transfer-v2/lesson-$seed/last.pt"
    foreach ($arm in "full","qa-answer") {
        $dir = "runs/reproduce-v3/$arm-$seed"
        .\run_local.ps1 train.py --mode transfer --names bound --fixed-train-shape --seed $seed --objective $arm --branch-from $parent --steps 300 --device cuda --out $dir
        .\run_local.ps1 answer_margins.py "$dir/last.pt" --device cuda --out "$dir/margins.json"
        .\run_local.ps1 transfer_bench.py "$dir/last.pt" --device cuda --out "$dir/dev64.json"
        .\run_local.ps1 benchmark.py "$dir/last.pt" --device cuda --out "$dir/old16.json"
    }
    foreach ($mode in "pair-fit","transfer-only","both-questions") {
        $dir = "runs/reproduce-v3/$mode-$seed"
        .\run_local.ps1 train.py --mode $mode --names bound --fixed-train-shape --seed $seed --objective qa-answer --steps 400 --device cuda --out $dir
        .\run_local.ps1 transfer_bench.py "$dir/last.pt" --device cuda --out "$dir/dev64.json"
    }
}
.\run_local.ps1 collect_transfer_fit.py --root runs/reproduce-v3 --device cuda --out runs/reproduce-v3/fit.json
~~~

六次配对续训每次 7.51–8.14 秒，九次转手专项训练每次 10.29–13.14 秒，含训练循环内的验证与保存。PyTorch 峰值分配最高约 218.1 MiB，保留最高 260 MiB；Windows 对本训练进程约每 250 毫秒采样一次，最高 352.69 MiB，采样间的瞬时占用未测得。云端调用为零。11 项测试通过。另在 CPU 上验证新教材从第 1 步恢复到第 2 步和自由生成，三个提示均在输出 18 个词元后触发重复停止，其中 `toki!` 的实际输出为连续 18 个 `jan`。
