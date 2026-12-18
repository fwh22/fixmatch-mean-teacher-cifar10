# FixMatch 与 Mean Teacher 的 CIFAR-10 对照实验

A compact PyTorch implementation of FixMatch, Mean Teacher and a supervised baseline, with a shared data split, checkpoint selection and an offline smoke test.

少量图片有标签时，模型怎样利用其余图片？本项目把两种半监督方法和一个监督基线放进同一套训练与评估流程。可以先用合成数据检查环境，再下载 CIFAR-10 做实验。

| 方法 | 未标注图片如何参与训练 | 代码 |
| --- | --- | --- |
| Supervised | 只对有标签的图片计算交叉熵 | [训练步骤](ssl_cifar/engine.py) |
| FixMatch | 当前模型在弱增强图上给出高置信度伪标签，用它监督强增强图 | [伪标签与掩码](ssl_cifar/methods.py) |
| Mean Teacher | 教师参数跟踪学生参数的指数移动平均。学生学习匹配教师对另一个扰动视图给出的概率分布 | [一致性损失与参数更新](ssl_cifar/methods.py) |

## 快速运行

建议用 Python 3.12 并创建独立虚拟环境。以下命令假设已激活该环境。使用 CUDA 时，可先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配的 torch 和 torchvision。

~~~bash
git clone https://github.com/fwh22/fixmatch-mean-teacher-cifar10.git
cd fixmatch-mean-teacher-cifar10
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --smoke
~~~

离线模式使用程序生成的 32 × 32 图片和小型卷积网络。三种方法各训练两轮，每轮更新三步，在 CPU 上验证数据加载、反向传播、权重保存和重载。运行结束后查看 [训练脚本](train.py) 生成的 `runs/smoke/summary.json`。合成数据的分数没有科学比较意义。

所有运行都要求输出目录此前不存在，以免覆盖实验记录。再次运行时可以加 `--out runs/smoke-2`。

## 在 CIFAR-10 上训练

先用较小的网络检查真实数据流程。首次下载需要联网。如果本地已有 torchvision 格式的数据集，可以省略 `--download`，并用 `--data` 指定包含 `cifar-10-batches-py` 的目录。

~~~bash
python train.py --download --model tiny --epochs 2 --steps 3 --batch-size 8 --val-size 100 --out runs/check
~~~

使用 Wide ResNet、三组训练种子和同一份标签划分，分别运行三种方法。此命令会训练九个模型，建议在 GPU 上执行。

~~~bash
python train.py --download --method all --model wrn28-2 --seeds 0 1 2 --split-seed 42 --labels 250 --val-size 5000 --out runs/compare
~~~

只跑一种方法时，将 `--method all` 改成 `--method supervised`、`--method fixmatch` 或 `--method mean-teacher`。可用 `python train.py --help` 查看其他参数。

## 如何比较结果

1. **固定划分。** 对训练集按类别分层采样，先留出验证集，再选取标注集，剩余图片作为未标注集。三个集合互斥。`--labels` 和 `--val-size` 都是全类别合计数，需要是 10 的正整数倍。未标注加载器只向训练代码传递两张增强图。
2. **控制训练条件。** 各方法共享骨干网络、标注样本的抽取顺序和更新步数。默认每轮 256 步，共 50 轮。每步使用 32 个标注样本，半监督方法额外使用 64 个未标注样本。相同更新次数下，三种方法的计算量不同。
3. **统一选模。** 使用 EMA 模型的验证准确率选取最佳权重。并列时取最早的一轮。训练结束后重新实例化模型，从磁盘加载权重核对验证准确率。默认不读测试集。
4. **报告波动。** `summary.json` 记录每组种子的结果及其均值、样本标准差。单个种子的样本标准差记为 `null`。同一划分下的种子变化只反映训练随机性。

在选定训练方案后，可按需重新评估某次运行。第一个命令使用验证集，第二个命令读取官方测试集。训练时指定过 `--data` 的话，评估时也要传入同一路径。

~~~bash
python evaluate.py runs/compare/fixmatch/seed-0
python evaluate.py runs/compare/fixmatch/seed-0 --test
~~~

如果方案已事先确定，也可以在训练命令中加入 `--test`，对各次运行的最佳权重各做一次测试。不要按测试分数挑选轮次或参数。

## 实现细节与复现范围

- **FixMatch** 使用随机水平翻转、反射填充裁剪和 RandAugment。伪标签分支停止梯度，默认阈值为 0.95。被过滤样本的损失置零，分母保留整个未标注批次的大小。日志里的 `accepted_fraction` 能显示多少样本进入了损失计算。
- **Mean Teacher** 在未标注样本的两次独立弱增强之间计算概率均方误差。教师不参与反向传播，优化器更新学生后再更新教师。默认一致性权重为 30，前 5 轮逐步提升。EMA 前期限制衰减率并直接复制 BatchNorm 缓冲区。
- **实验边界** 覆盖论文核心机制。数据划分、训练长度、增强方案和损失权重由本项目选定，使用 Codex 辅助实现和测试。此仓库不提供论文原始权重，也没有声称达到原论文精度。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [data.py](ssl_cifar/data.py) | 分层划分、两种增强、离线样本 |
| [models.py](ssl_cifar/models.py) | WRN-28-2 及小型卷积网络 |
| [methods.py](ssl_cifar/methods.py) | 置信度掩码、概率一致性和 EMA |
| [engine.py](ssl_cifar/engine.py) | 三种训练目标和统一评估 |
| [train.py](train.py) / [evaluate.py](evaluate.py) | 训练、配对比较、权重重载 |
| [tests](tests/test_methods.py) | 划分互斥、标签隔离、梯度、掩码分母及模型形状测试 |

根输出目录保存 `split.json` 与 `summary.json`。每个方法和种子子目录保存 `config.json`、`metrics.jsonl`、`best.pt` 和 `result.json`。权重仅供推理与评估，未保存优化器状态。数据、日志和权重默认由 Git 忽略。

## 参考资料

- Sohn et al. [FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html), NeurIPS 2020. [作者实现](https://github.com/google-research/fixmatch)
- Tarvainen & Valpola. [Mean teachers are better role models](https://proceedings.neurips.cc/paper_files/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html), NIPS 2017. [作者实现](https://github.com/CuriousAI/mean-teacher)
- Krizhevsky, Nair & Hinton. [CIFAR-10 数据集](https://www.cs.toronto.edu/~kriz/cifar.html)
