# 电商用户流失预测与分层干预策略研究

> 电商用户流失预测与分层干预策略研究 · 2026-09
> Python / Pandas / NumPy / scikit-learn / LightGBM / XGBoost / Matplotlib / Seaborn

## 📊 在线看板（点开交互）

**[交互式数据看板](index.html)** — KPI 卡片、可切换的模型对比图（AUC/F1）、可点击的风险分层环形图，零外部依赖，点开即用。

**在线分析报告**：[report/analysis_report.html](report/analysis_report.html)　|　**完整运行结果**：[report/notebook完整输出.pdf](report/notebook完整输出.pdf)

| 独立用户 | 真实流失率 | 最优 AUC | 高风险用户 |
|:---:|:---:|:---:|:---:|
| **10,202** | **2.85%** | **0.7418** | **247 人** |
| 104 万条行为记录 | 正负样本 233:7927 | XGBoost，F1 0.1585 | 占比 2.42%，优先干预 |

---

## 一、项目背景

非契约型电商场景下，用户流失隐蔽、缺乏显性信号。本项目基于淘宝 `UserBehavior` 用户行为日志，在用户流失发生前识别高风险群体，并将预测概率转化为可执行的运营分层策略，实现从"建模预测"到"业务干预"的闭环。

## 二、数据来源与处理

| 项目 | 说明 |
|---|---|
| 原始数据 | `UserBehavior.csv`（淘宝用户行为日志，约 104 万条记录） |
| 字段 | `userId, itemId, categoryId, type, timestamp` |
| 行为类型 | `pv`（浏览）、`fav`（收藏）、`cart`（加购）、`buy`（购买） |
| 独立用户 | 10,202 人 |
| 抽样方式 | 按购买次数分高/中/低活跃层，按 1:2:1 比例分层随机抽样（随机种子 2026） |
| 抽样结果 | 高活跃 230 人、中活跃 2,763 人、低活跃 7,209 人 |
| 时间处理 | Unix 时间戳转北京时间，保留 2017-11-25 至 2017-12-03 共 9 天 |

![分层抽样结果](figures/fig6_sampling_distribution.png)

**说明**：原始数据集体积较大且含用户标识，出于体积与隐私考虑未随仓库提供。代码中的 `file_path` 需指向本地数据文件；运行逻辑与完整输出见 `report/notebook完整输出.pdf`。

## 三、方法流程

### 1. 时间窗口切分（防数据泄漏）
- 特征期：2017-11-25 ~ 2017-12-01（前 7 天）
- 判断期：2017-12-02 ~ 2017-12-03（后 2 天）
- 仅使用特征期信息构造特征，判断期仅用于生成标签

### 2. 流失标签构造
同时满足以下三条标记为流失（`churn_label=1`）：
- 判断期购买次数 = 0
- 判断期加购次数 = 0
- 活跃衰减率 ≥ 0.8（前期日均活跃 vs 后期日均活跃）

实际流失占比 **2.85%**（正负样本约 233 : 7927），类别高度不平衡。

![流失标签分布](figures/fig5_churn_distribution.png)

### 3. 特征工程（9 维）
购买次数、浏览次数、加购次数、收藏次数、活跃天数、行为总次数、浏览转加购率、加购转购买率、收藏转购买率、连续无消费天数。
- 转化率计算分母 +1 防止除零
- 从未购买用户的连续无消费天数填充为 7
- 检查缺失值、极端值与相关性

### 4. 模型训练与评估
- 训练集 80% / 测试集 20%，`random_state=42`，分层抽样
- 训练集内 1:1 下采样平衡正负样本
- 对 LR、RF、XGBoost、LightGBM 做 5 折网格搜索，以 `roc_auc` 为评分指标
- 类别不平衡校正：`class_weight='balanced'` / `scale_pos_weight`
- 在 0.50~0.95 区间以 0.02 步长搜索 F1 最优分类阈值

> 注：Notebook 保留了探索过程的多个 cell（含不同版本的特征列表与阈值设定）。最终指标以本 README 与 `report/notebook完整输出.pdf` 为准。

## 四、建模结果

### 四模型性能对比（测试集）

| 模型 | AUC | F1 | 最佳阈值 |
|---|---|---|---|
| Logistic Regression | 0.7061 | 0.1213 | 0.52 |
| Random Forest | 0.7397 | 0.1488 | 0.66 |
| **XGBoost** | **0.7418** | **0.1585** | 0.64 |
| LightGBM | 0.6977 | 0.1270 | 0.60 |

![四模型 AUC 对比](figures/fig2_model_auc_compare.png)

![四模型 F1 对比](figures/fig3_model_f1_compare.png)

LightGBM 单模型测试集表现：Accuracy 0.8653 / Precision 0.0778 / Recall 0.3448 / F1 0.1270 / AUC 0.6977，最优参数 `{'learning_rate': 0.01, 'max_depth': 5, 'num_leaves': 31}`。

**评估说明**：流失率仅 2.85%，若全部预测为"不流失"即可获得约 97% 准确率，因此 Accuracy 在此场景下具有误导性，项目统一采用 AUC 与 F1 作为主要评价指标，并结合 Precision、Recall 综合判断。

### 特征重要性 Top 5
`行为总次数(1428)` > `浏览量(1244)` > `浏览转加购率(1106)` > `加购转购买率(815)` > `活跃天数(652)`
—— 高频浏览却未转化，是用户流失的重要征兆。

![特征重要性](figures/fig1_feature_importance.png)

### 用户风险分层与干预策略

| 风险等级 | 概率区间 | 人数 | 占比 | 干预策略 |
|---|---|---|---|---|
| 高风险流失 | P ≥ 0.7 | 247 | 2.42% | 站外唤醒、专属召回优惠券 |
| 中风险摇摆 | 0.4 ≤ P < 0.7 | 3,654 | 35.82% | 场景刺激、个性化推荐、内容触达 |
| 低风险留存 | P < 0.4 | 6,300 | 61.76% | 服务升级、会员权益维护 |

![风险分层占比](figures/fig4_risk_segmentation.png)

方案评估指标：留存率、复购率、增量 GMV、ROI。

## 五、可视化图表

全部 6 张图已导出为独立 PNG，存放在 `figures/`：

| 图 | 内容 | 文件 |
|---|---|---|
| 图 1 | LightGBM 核心特征重要性 Top 5 | `figures/fig1_feature_importance.png` |
| 图 2 | 四模型 AUC 对比 | `figures/fig2_model_auc_compare.png` |
| 图 3 | 四模型 F1 对比 | `figures/fig3_model_f1_compare.png` |
| 图 4 | 全量用户流失风险分层占比 | `figures/fig4_risk_segmentation.png` |
| 图 5 | 流失标签分布（类别不平衡） | `figures/fig5_churn_distribution.png` |
| 图 6 | 分层抽样结果 | `figures/fig6_sampling_distribution.png` |

> 图表由 `figures/redraw_charts.py` 基于本 README 中已验证的建模结果生成；Notebook 运行过程的完整输出（含 ROC 曲线、混淆矩阵、相关性热力图）见 `report/notebook完整输出.pdf`。

## 六、项目结构

```
churn-prediction/
├── index.html                      # 交互式数据看板（项目门户）
├── README.md                       # 项目说明（本文件，含内嵌图表）
├── requirements.txt                # 依赖清单
├── notebooks/
│   └── churn_analysis.ipynb        # 完整分析代码
├── figures/
│   ├── redraw_charts.py            # 图表生成脚本
│   └── fig1~fig6_*.png             # 6 张可视化图
└── report/
    ├── analysis_report.html        # 在线分析报告（点开即看）
    ├── 项目分析报告.docx           # 企业级商业分析报告（执行摘要 / 口径治理 / 选型结论 / 落地建议 / 局限性）
    └── notebook完整输出.pdf        # 完整代码与运行结果导出
```

## 七、运行方式

1. 安装依赖：`pip install -r requirements.txt`
2. 将 `UserBehavior.csv` 放置于工作目录（或代码内 `file_path` 指定路径）
3. 依次运行 `notebooks/churn_analysis.ipynb` 中的 cell
4. 第一阶段全量扫描约需 1-3 分钟，网格搜索约需 1-3 分钟
5. 重绘图表：`python figures/redraw_charts.py`

> 固定随机种子（抽样 2026、建模 42），保证结果可复现。

**环境说明**：实测环境为 Python 3 + `lightgbm 4.6` + `xgboost 2.1`（版本见 `requirements.txt`）。

> LightGBM 的网格搜索请保持 `n_jobs=1`。LightGBM 的兼容层会在导入时连带导入 dask，在 joblib 子进程（loky）中重新 import 时会因 dask/pandas 版本不兼容而抛 `BrokenProcessPool`；串行拟合的模型结果与并行一致，仅耗时略增。
