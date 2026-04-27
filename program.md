# autoresearch

这是一个让 LLM 自主开展研究的实验。

## 设置

要设置一个新的实验，请与用户一起完成以下步骤：

1. **确定运行标签**：根据今天的日期提出一个标签，例如 `mar5`。分支 `autoresearch/<tag>` 必须尚不存在——这是一次全新的运行。
2. **创建分支**：从当前的 `master` 创建分支：`git checkout -b autoresearch/<tag>`。
3. **阅读范围内文件**：这个仓库很小。请阅读以下文件以获得完整上下文：
   - `hw2.py` —— 你需要修改的文件。包含模型架构、优化器、训练循环。
4. **初始化 results.tsv**：创建 `results.tsv`，只写入表头行。基线结果会在第一次运行之后记录。
5. **确认并开始**：确认设置看起来没问题。

获得确认后，开始进行实验。

## 实验

每个实验在单张 GPU 上运行。应当在arith这个conda环境下运行，启动训练很简单，仅需`python hw2.py`

**你可以做的事情：**
- 修改 `hw2.py` —— 这是你唯一可以编辑的文件。主要对下列三个事项进行修改
1. 你可以自由修改数据载入函数`get_dataloaders`，例如使用额外的数据增强方法
2. 你可以自由修改`超参数搜索`和`使用最佳参数进行训练`两部分的代码，例如使用不同的优化器(AdamW\Muon)、学习率调度器等，可以搜索不同种类的超参数，不必局限于已有的设定
3. 你可以自由修改模型类`CNN`，例如你可以参考一些经典的网络结构，比如 VGG、ResNet、DenseNet 等，也可以参考一些最近的论文，比如 MobileNet、RegNet 等

**你不能做的事情：**
- 一般来说，你不需要修改`train_epoch`和`eval_model`函数
- 安装新包或添加依赖。
- 修改评估框架。

**目标很简单：获得最高的test accuracy。** 由于时间预算是固定的，你不需要担心训练时间——它始终是 5 分钟。所有操作都可以尝试：改变架构、优化器、超参数、batch size、模型大小。唯一约束是代码不能崩溃，并且能在时间预算内完成。

**硬性约束** 
1. 为防止模型过大导致过分复杂，因此我们限制模型的参数数量不超过 5M
2. 为了节约时间，我们限制训练的 epoch 数不超过 20

**简洁性准则**：在其他条件相同的情况下，越简单越好。一个带来很小提升但增加丑陋复杂性的改动并不值得。反过来，如果删除某些东西后结果相同或更好，那就是很好的简化收益。在评估是否保留某个改动时，要权衡复杂性成本和改进幅度。为了 0.001 的 `test accuracy` 提升增加 20 行很 hacky 的代码？可能不值得。删除代码带来 0.001 的 `test accuracy` 提升？绝对保留。几乎没有改进但代码简单很多？保留。

**第一次运行**：你的第一次运行应始终用于建立基线，因此直接按原样运行训练脚本。

## 输出格式

脚本完成后会打印类似如下的摘要：

```text
Best test accuaracy: 0.8888675477802204
```

你可以从日志文件中提取关键指标：

```bash
grep "Best test_accuaracy" run.log
```

## 记录结果

实验完成后，将结果记录到 `results.tsv` 中，使用制表符分隔，而不是逗号分隔——逗号会破坏描述字段。

TSV 有一行表头和 5 列：

```text
commit	test_acc	params_M	status	description
```

1. `commit`：git commit 哈希，短格式，7 个字符。
2. `test_acc`：本次实验达到的最高测试准确率，例如 `0.888868`；如果崩溃则使用 `0.000000`。
3. `params_M`：模型参数量，单位为百万，保留 2 位小数，例如 `3.42`；如果崩溃或无法读取则使用 `0.00`。
4. `status`：`keep`、`discard` 或 `crash`。
5. `description`：简短文字描述本次实验尝试了什么。

示例：

```text
commit	test_acc	params_M	status	description
a1b2c3d	0.888868	1.25	keep	baseline
b2c3d4e	0.901235	1.32	keep	add RandomCrop and ColorJitter augmentation
c3d4e5f	0.884000	1.32	discard	switch from SGD to AdamW
d4e5f6g	0.000000	0.00	crash	increase channels too much
```

注意：

- 如果 `test_acc` 高于当前最好结果，并且 `params_M < 5.00`，则状态记为 `keep`。
- 如果 `test_acc` 没有提升，或者模型参数量达到/超过 `5M`，则状态记为 `discard`。
- 如果代码崩溃、OOM、运行超时，或者没有产生有效结果，则状态记为 `crash`。
- 不要 commit `results.tsv` 文件，让它保持未跟踪状态。

## 实验循环

实验运行在一个专用分支上，例如：

```text
autoresearch/apr28
```

无限循环：

1. 查看 git 状态，确认当前所在分支和 commit：

   ```bash
   git status
   git branch --show-current
   git rev-parse --short HEAD
   ```

2. 查看当前最好结果。读取 `results.tsv` 中最近一次 `keep` 的结果，作为当前 baseline。

3. 带着一个明确的实验想法修改 `hw2.py`。每一轮实验尽量只改变一个主要因素，例如：

   ```text
   add RandomCrop augmentation
   add BatchNorm to CNN
   try AdamW optimizer
   add weight_decay search
   widen learning rate range
   ```

4. 检查本次修改内容：

   ```bash
   git diff
   ```

5. 提交本次实验改动：

   ```bash
   git add hw2.py
   git commit -m "brief experiment description"
   ```

6. 在 `arith` conda 环境下运行实验，并将所有输出重定向到日志文件：

   ```bash
   conda activate arith
   python hw2.py > run.log 2>&1
   ```

   不要使用 `tee`，不要让训练输出淹没上下文。

7. 从日志中读取关键指标：

   ```bash
   grep "Best test_accuaracy" run.log
   ```

   如果代码会打印模型参数量，也读取参数量：

   ```bash
   grep "params" run.log
   ```

8. 如果 grep 输出为空，说明运行可能崩溃了。读取最后的错误信息：

   ```bash
   tail -n 50 run.log
   ```

   如果只是很容易修复的小问题，例如变量名拼错、shape 写错、缺少 import，可以修复后重新运行同一个实验。

   如果这个想法本身不可行，例如模型过大、OOM、结构不兼容、训练极不稳定，则将本次实验记录为 `crash`。

9. 将结果记录到 `results.tsv` 中。注意：不要 commit `results.tsv` 文件，让它保持未跟踪状态。

10. 判断是否保留本次实验。

    如果同时满足：

    ```text
    new_test_acc > best_test_acc
    params_M < 5.00
    epochs <= 20
    ```

    则本次实验状态为：

    ```text
    keep
    ```

    保留当前 commit，并把它作为新的最好版本。

11. 如果出现以下任一情况：

    ```text
    new_test_acc <= best_test_acc
    params_M >= 5.00
    epochs > 20
    运行崩溃
    运行超时
    没有产生有效结果
    ```

    则本次实验状态为：

    ```text
    discard 或 crash
    ```

    然后回退到上一个最好版本：

    ```bash
    git reset --hard HEAD~1
    ```

12. 继续下一轮实验。

核心思想是：你是一个完全自主的研究者，在不断尝试各种方法。如果有效，就保留；如果无效，就丢弃。你通过推进分支来持续迭代。

不要为了单次实验结果修改评估逻辑。不要修改测试集标签。不要通过超过 `5M` 参数或超过 `20` 个 epoch 来换取准确率。

如果你觉得自己陷入某种困境，可以重新阅读 `hw2.py` 和 `results.tsv`，从已有结果中寻找下一步方向，例如：

```text
组合之前有效的简单改动
收窄有效的超参数范围
降低过强的数据增强
简化复杂但无收益的模型结构
在参数量限制内调整通道数和深度
比较 SGD、AdamW、Muon 的稳定性
```

一旦实验循环已经开始，不要暂停去问用户是否应该继续。不要问“要不要继续？”或“这里是不是一个好的停止点？”。循环会一直运行，直到用户手动停止。
