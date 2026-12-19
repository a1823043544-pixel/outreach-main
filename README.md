# Outreach · 银行电话营销中的定期存款认购预测

在拨打电话之前，能否从历史记录中识别更可能认购定期存款的客户？Outreach 用同一组测试数据比较六种分类模型。你可以在本地调整筛选阈值，观察联系名单会扩大多少、能多识别多少名实际认购者。

[下载完整项目 ZIP](https://github.com/a1823043544-pixel/outreach-main/archive/refs/heads/main.zip) · [查看模型评分](project/outputs/evaluation/model_summary.csv) · [查看原项目](https://github.com/Guangchen-Wen/outreach)

## 快速开始

先解压整个 ZIP，保留 `project/` 目录和启动文件的相对位置。仓库已包含训练好的模型，无需重新训练。

| 想做什么 | 打开哪个文件 |
| --- | --- |
| 离线查看实验结果，无需安装依赖 | 用浏览器打开 `Results.html` |
| 在 64 位 Windows 上运行交互演示 | 双击 `Start Windows.bat` |
| 在 macOS 上运行交互演示 | 双击 `Start Mac.command` |

首次启动交互演示需要联网，准备 Python 3.10 环境和依赖可能需要几分钟，无需卸载已有的 Python。若自动下载失败，可先安装 [uv](https://docs.astral.sh/uv/) 再重新启动。若 macOS 提示缺少执行权限，请在解压目录打开终端，运行 `sh "Start Mac.command"`。

演示期间请保持终端开启。若浏览器没有自动打开，请访问终端中 `Dashboard ready at` 后的本地地址。按 `Ctrl+C` 可停止服务。

## 调整阈值会怎样改变联系名单？

1. 保留默认的 **Random Forest** 和客户资料，将阈值从 **50%** 调至 **40%**。该客户的模型分数仍为 **44.5%**，但已进入优先联系名单。
2. 打开 **Campaign results**。在历史测试集中，名单增加了 1,298 人，其中有 147 人实际认购了定期存款。拖动滑块不会改写已保存的评估文件。
3. 点击 **Pin prediction** 固定当前预测，用铅笔按钮修改一项客户资料，再打开 **Why this score?** 查看哪些特征影响了新分数。

![Outreach 交互界面中的客户资料、模型分数和筛选阈值](project/docs/prediction.png)

## 如何读懂结果

实验将 45,211 条记录按认购标签分层随机划分为 36,168 条训练记录和 9,043 条测试记录，随机种子为 42。模型排除了拨号前无法知道的本次通话时长，预处理参数只用训练集拟合。

测试集中有 1,058 名认购者。按保存的分类结果，**随机森林筛出 1,630 人，其中 623 人实际认购**。如果把所有人都预测为未认购，准确率也能达到 88.3%，但会漏掉全部认购者。因此还需要看精确率和召回率。

| 模型 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: |
| 随机森林 | 38.2% | 58.9% | 0.4635 |
| 支持向量机 | 37.6% | 60.3% | 0.4633 |
| 梯度提升 | 33.5% | 65.1% | 0.4427 |
| 决策树 | 35.7% | 57.9% | 0.4416 |
| 朴素贝叶斯 | 35.3% | 47.1% | 0.4034 |
| K 近邻 | 57.5% | 22.4% | 0.3224 |

精确率表示名单中实际认购者的比例，召回率表示全部认购者中有多少被列入名单。与随机森林相比，梯度提升能多识别 66 名认购者，名单也会增加 425 人。

这些结果来自历史数据的随机划分，无法证明拨打电话会促成认购，也不能保证未来表现。模型分数适合用来排序，不宜直接当作已校准的认购概率。SHAP 展示各项特征对模型输出的贡献，无法据此推断因果关系。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [project/data/](project/data/) | 原始数据、预处理数据和[划分记录](project/data/processed/metadata.json) |
| [project/src/](project/src/) | 数据处理、探索分析、模型训练、预测与解释 |
| [project/models/](project/models/) | 已训练的模型与预处理器 |
| [project/outputs/](project/outputs/) | 探索分析、调参记录、[逐条预测](project/outputs/evaluation/holdout_predictions.csv)和 SHAP 图表 |
| [project/dashboard.py](project/dashboard.py) 和 [project/studio/](project/studio/) | Streamlit 入口与交互界面 |
| [project/tests/](project/tests/) | 数据、模型和界面测试 |

## 运行测试与复现实验

安装 uv 后，在解压目录打开终端，运行以下命令。

```sh
cd project
uv run --python 3.10 --with-requirements requirements.txt python -m unittest discover -s tests
```

**重新训练会覆盖预处理数据、模型和评估结果。** 请先复制项目，再在副本的 `project/` 目录中运行以下命令。`Results.html` 保留原实验快照，不会自动更新。

```sh
uv run --python 3.10 --with-requirements requirements.txt python run_pipeline.py
```

## 项目与数据来源

本仓库收录了 [Guangchen-Wen/outreach](https://github.com/Guangchen-Wen/outreach) 的 AIT201 Group E 项目，并提供中文使用说明。[原版 README](https://github.com/Guangchen-Wen/outreach/blob/fd3d71dd2fe903989b8c1ba1d96448ca425714fa/README.md) 提供了项目背景，英文使用说明见 [README.txt](README.txt)。

数据来自 Moro, S., Rita, P., & Cortez, P. (2014). [Bank Marketing](https://doi.org/10.24432/C5K306). UCI Machine Learning Repository。原项目对 `bank-full.csv` 进行了划分和特征转换。数据集采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。
