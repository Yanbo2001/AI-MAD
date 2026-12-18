# AI-MAD

**Microstructure-agnostic artificial intelligence discovers strong and ductile steels**

[交互式导读](notebooks/01_AI_MAD_walkthrough.ipynb) · [快速开始](#快速开始) · [合金设计流程](#合金设计流程) · [模型表现与迭代过程](#模型表现与迭代过程) · [数据集](#数据集) · [English](README.md)

## 仅凭化学成分，能否筛选出兼具高强度和高塑性的钢？

同一种钢经过不同的热处理，拉伸性能可能相差很大。文献往往没有完整记录加工工艺。为了在确定工艺前筛选合金成分，AI-MAD 先根据每次拉伸试验的结果计算**强塑性指数（SDI）**，再用化学成分预测同一成分在不同工艺条件下的平均 SDI。研究还设置了两组单项性能对照（共 4 个集成模型），分别在高强钢体系和不含高强钢的九元体系中预测单次试验的抗拉强度（UTS）和均匀延伸率（UE）。

经过三轮优化设计，研究团队筛选出 Fe–1.2C–23Mn 钢。经过热机械处理，试样的**抗拉强度达到 1.24 GPa，均匀延伸率达到 74.4%**。

### 从化学成分到强塑性综合潜力

[![从不同加工条件下的拉伸记录计算强塑性指数，再通过预测、搜索和实验筛选新成分。](docs/figures/fig2-preview.jpg)](docs/figures/fig2.png)

上排 **a–c** 展示抗拉强度与均匀延伸率的关系。根据每次拉伸试验的结果计算 SDI，再对同一成分的 SDI 取平均，作为模型的预测目标。下排 **d–h** 展示如何利用数据库训练模型、搜索候选成分、制备合金并进行拉伸试验。每轮实验结果都会加入数据库，用于下一轮模型训练。

## 快速开始

在新的 **Python 3.11** 环境中，进入克隆后的仓库根目录安装项目。

```bash
python -m pip install -e ".[notebook]"
```

运行 `python -m ai_mad demo` 体验命令行演示，或运行 `python -m jupyter lab` 打开以下任一本 Notebook。

- [论文导读](notebooks/01_AI_MAD_walkthrough.ipynb)将 8 个模型的预测误差与论文报告值进行比较，展示三轮合金筛选和对 264,191 个网格点的搜索，并用补表 4–8 中 [88 组工艺条件](results/reference/processing_conditions.csv)下的平均抗拉强度和均匀延伸率重新计算 SDI 与强塑积。
- [钢合金设计示例](notebooks/02_quick_example.ipynb)用测试集中的 67 种钢成分评估 SDI 的预测准确性，并展示如何从首轮模拟退火搜索提出的 1,000 个成分中选出两种候选合金。

两本 Notebook 都用 100 个神经网络的预测均值作为模型的预测结果。训练数据和设置一致时，两本 Notebook 可以共用 `results/runs/notebooks/walkthrough/` 下已保存的模型。详见[复现指南](docs/reproducibility.md#running-the-notebooks)。

## 合金设计流程

| 阶段 | 方法与产出 | 代码 |
| --- | --- | --- |
| 模型评估 | 同一成分的所有试验记录都归入训练集或都归入测试集。用训练集计算 UTS 和 UE 的标准差，用各参考组的全部记录估计椭圆长轴的共同方向。 | [数据](src/ai_mad/data.py) · [SDI](src/ai_mad/sdi.py) · [评估](src/ai_mad/evaluation.py) |
| 单项性能对照 | 按 SDI 模型的方式划分训练集和测试集，采用相同的卷积神经网络（CNN）结构，分别训练预测 UTS 和 UE 的模型。每次拉伸试验保留为一条记录。 | [网络结构](src/ai_mad/models.py) · [交叉验证](src/ai_mad/training.py) |
| 钢的成分设计 | 用全部 1,373 条钢材记录重新计算 SDI 参数，以 333 种成分的平均 SDI 训练模型，每轮搜索 1,000 次。 | [模拟退火](src/ai_mad/optimization.py) |
| 实验反馈 | 每轮结束后，将实验合金的化学成分和实验平均 SDI 加入训练集。训练集从 333 种成分增加到 335 种、336 种，第三轮结束后达到 338 种。 | [实验反馈](src/ai_mad/feedback.py) |
| 定制化设计 | 分别搜索三类钢的成分范围。对每类钢，先筛出预测 SDI 与目标值相差不超过 0.03 的成分，再按 100 个网络预测值的标准差从小到大排序，最多保留 30 种。 | [网格穷举](src/ai_mad/targeted_design.py) |

以下命令分别用于评估 SDI 预测、运行第一轮钢合金设计，以及按目标 SDI 筛选钢的成分。完整命令及输出文件见[复现指南](docs/reproducibility.md)。

```bash
python -m ai_mad evaluate --system all --target SDI
python -m ai_mad design --round 1
python -m ai_mad customize --system steel
```

## 模型表现与迭代过程

**论文报告的测试误差**。下表列出扩展数据图 3a、b 的 SDI 预测误差。五元钢体系的测试集包含 67 种成分，不含高强钢的九元体系包含 80 种。

| 合金体系 | MAE | MAPE | MSE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Fe–C–Mn–Al–Si 钢 | 0.7445 | 11.23% | 0.8235 | 0.9075 |
| 九元体系（不含高强钢） | 0.7048 | 10.38% | 0.8951 | 0.9461 |

[![训练集与测试集的 SDI 预测表现、成分搜索区域变化及三轮实验结果。](docs/figures/fig3-preview.jpg)](docs/figures/fig3.png)

- **a–b 展示预测精度**，蓝点代表训练集，红点代表测试集。点越靠近对角线，预测值与参考 SDI 越接近。
- **c–d 展示实验反馈的影响**。图 c 对比第一轮和第三轮的 SDI 等值线。图 d 比较两轮的预测准确性，其中的插图专门比较高 SDI 区域的预测误差。
- **e–f 展示候选合金的实验表现和成分分布**。在预测 SDI 最高的 10 种成分中，先选出平均预测 SDI 最高的一种（利用），再从其余 9 种中选出预测标准差最大的一种（探索）。图 e 将 5 种实验合金各自的最高 SDI 与文献最高值进行比较。图 f 展示这 5 种合金在文献合金成分分布中的位置。

运行[模型评估命令](docs/reproducibility.md#model-evaluation)后，可在本地查看逐条预测与误差指标，并按体系、预测目标和数据划分对照[论文报告值](results/reference/reported_metrics.csv)。[SDI 计算方法](docs/methodology.md#sdi-calculation)

## 实验验证

### 超高碳奥氏体钢的发现

论文中，第三轮模型对 4 号合金的 SDI 预测为 **10.3926 ± 0.4215**（100 个网络预测值的均值 ± 标准差）。该合金在 12 种工艺条件下的实验平均 SDI 为 **11.8366**。下表列出其中一种工艺条件下的拉伸性能。

| 名义成分（wt.%） | 抗拉强度 | 均匀延伸率 | 强塑积 |
| --- | ---: | ---: | ---: |
| Fe–1.2C–23Mn | **1.24 GPa** | **74.4%** | **92 GPa·%** |

[![各轮实验中的强塑性表现及不同加工条件下 4 号合金与文献钢材的对比。](docs/figures/fig4-preview.jpg)](docs/figures/fig4.png)

图 **a** 展示文献报道的钢材 SDI 随时间的变化，图 **b** 展示各轮设计的 SDI 分布。图 **c** 中，圆点代表文献记录，星形标记代表 4 号合金在不同工艺条件下的拉伸结果。图 **d** 比较数据库中的钢与 5 种实验合金的化学成分分布。

4 号合金经 50% 冷轧、950 °C 退火 5 分钟后，SDI 达到峰值 **12.58**。该条件下的抗拉强度（GPa）和均匀延伸率（%）相乘，得到约 **92 GPa·%** 的强塑积。[五种合金的预测与实测值](results/reference/experimental_alloys.csv) · [88 组加工条件](results/reference/processing_conditions.csv)

### 按目标 SDI 定制合金

中锰钢和高锰轻质钢的目标 SDI 均为 8，Fe–C–Mn 三元钢的目标为 10。原研究从每类钢的候选名单中选出一种合金进行实验。Notebook 共评估 264,191 个网格点，重新训练模型后得到的候选名单可能与原研究不同。[成分范围与筛选规则](docs/methodology.md#customized-design) · [定制钢实验数据](data/experimental/)

## 数据集

下表按**模型评估阶段**的独立成分数统计。配置文件给出元素顺序、含量单位、CNN 结构与训练参数。

| 合金体系 | 训练集 | 测试集 | 配置 |
| --- | ---: | ---: | --- |
| [Fe–C–Mn–Al–Si 钢](data/processed/steel/) | 266 | 67 | [五元](configs/steel.yaml) |
| [不含高强钢](data/processed/nine_elements_without_steel/) | 320 | 80 | [九元](configs/nine_elements_without_steel.yaml) |
| [含高强钢](data/processed/nine_elements/) | 586 | 147 | [九元](configs/nine_elements.yaml) |
| [扩展合金数据库](data/processed/sixteen_elements/) | 669 | 168 | [十六元](configs/sixteen_elements.yaml) |

[原始工作簿](data/raw/) · [拉伸记录划分](data/splits/) · [数据字典](docs/data_dictionary.md) · [复现指南](docs/reproducibility.md)

**关联论文** · Yanbo Wang et al., *Microstructure-agnostic artificial intelligence discovers strong and ductile steels*（尚未发表）。
