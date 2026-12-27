# 📊 股票分析与选股系统

A股智能分析工具，提供技术指标计算、阶段判定、背离检测、筹码分析和多策略选股功能。

## ✨ 功能特性

### 核心技术指标
- **均线系统**: MA5/10/20/60/120/250，多头/空头排列自动判定
- **MACD**: DIF/DEA/MACD柱（12,26,9），金叉/死叉检测
- **KDJ**: K/D/J 值计算
- **布林带**: 上/中/下轨，带宽分析
- **OBV**: 能量潮累计指标
- **成交量**: 均量线、量比计算
- **换手率**: 趋势分析

### 智能分析
- **阶段判定引擎**: 多因子综合评分，识别吸筹/拉升/洗盘/出货四大阶段
- **背离检测**: MACD 顶背离/底背离自动检测
- **筹码分析**: 获利盘/套牢盘比例、筹码集中度估算
- **资金流向**: 大单/中单/小单拆分，主力方向判断

### 选股策略
| 策略 | 说明 |
|------|------|
| 涨停回调整理 | 筛选涨停后缩量回调的股票，捕捉主升浪前的洗盘机会 |
| 底部放量突破 | 筛选低位放量突破均线的股票，捕捉底部反转机会 |
| 连续缩量回调 | 筛选大涨后缩量回调的股票，捕捉回调到位的买入机会 |

### 多种交互方式
- **CLI 命令行**: 快速诊断和选股
- **Streamlit Web**: 交互式图表分析界面

---

## 🚀 快速开始

### 环境要求
- Python 3.10+
- 网络连接（获取行情数据）

### 安装

```bash
# 克隆或进入项目目录
cd stock-analyzer

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 首次使用

```bash
# 1. 先获取数据（会自动缓存）
python main.py diagnose 000001

# 2. 运行选股
python main.py screen --strategy limit_up_consolidation

# 3. 生成报告
python main.py report 000001
```

---

## 📖 使用说明

### CLI 命令行

```bash
# 诊断个股
python main.py diagnose 000001           # 诊断平安银行
python main.py diagnose 600519           # 诊断贵州茅台

# 选股扫描
python main.py screen --strategy limit_up_consolidation  # 涨停回调选股
python main.py screen --strategy bottom_breakout         # 底部放量选股
python main.py screen --strategy vol_shrink_pullback     # 缩量回调选股
python main.py screen --strategy list                    # 列出所有策略

# 数据管理
python main.py update                  # 更新缓存数据
python main.py update --all            # 更新全市场数据（耗时较长）

# Web 界面
python main.py web                     # 启动 Streamlit (localhost:8501)
```

### Web 界面

```bash
# 方式一：通过 CLI
python main.py web

# 方式二：直接启动
streamlit run web/app.py
```

Web 界面功能：
- **个股诊断页**: 输入代码 → K线图 + 技术指标 + 阶段判定 + 筹码分析
- **选股扫描页**: 选择策略 → 一键扫描 → 结果表格 + 评分分布图

### 配置说明

#### 全局配置 `config/settings.yaml`

```yaml
data_source: akshare          # 数据源
cache_dir: ./data/cache       # 缓存目录
analysis:
  macd_params: [12, 26, 9]    # MACD 参数
  divergence_window: 60       # 背离检测窗口
  phase_confidence_threshold: 60  # 阶段判定阈值
screener:
  exclude_st: true            # 排除 ST 股票
  exclude_new_stock_days: 60  # 排除次新股
```

#### 策略配置 `config/strategies.yaml`

可调整每个策略的参数和阶段判定的特征权重。

---

## 🏗 项目结构

```
stock-analyzer/
├── config/
│   ├── settings.yaml          # 全局配置
│   └── strategies.yaml        # 策略配置
├── data/
│   ├── cache/                 # Parquet 数据缓存
│   ├── reports/               # 生成的报告
│   └── logs/                  # 运行日志
├── src/
│   ├── data_fetcher.py        # 数据获取（AKShare）
│   ├── indicators.py          # 技术指标计算
│   ├── chip_analysis.py       # 筹码分布分析
│   ├── fund_flow.py           # 资金流向分析
│   ├── phase_detector.py      # 阶段判定引擎
│   ├── stock_screener.py      # 选股引擎
│   ├── divergence.py          # 背离检测
│   ├── reporter.py            # 报告生成
│   └── scheduler.py           # 定时调度
├── web/
│   └── app.py                 # Streamlit Web 界面
├── strategies/custom/         # 自定义策略目录
├── tests/                     # 单元测试
├── main.py                    # CLI 入口
├── requirements.txt           # 依赖列表
└── README.md                  # 本文件
```

---

## 📋 报告示例

运行 `python main.py diagnose 000001` 后生成报告包含：

1. **基本行情** - 开高低收、涨跌幅、成交量等
2. **技术指标** - 均线系统、MACD、KDJ、布林带、OBV
3. **阶段判定** - 吸筹/拉升/洗盘/出货评分及依据
4. **背离检测** - 顶背离/底背离信号
5. **筹码分析** - 获利盘/套牢盘、集中度
6. **资金流向** - 主力方向、各周期净流入
7. **风险提示** - 自动检测风险因素
8. **操作建议** - 基于分析结果的建议

---

## 🧪 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行单个测试文件
pytest tests/test_indicators.py -v
pytest tests/test_phase.py -v
pytest tests/test_screener.py -v
```

---

## ⚙️ 定时任务

```bash
# 启动定时调度器（每日收盘后自动更新和选股）
python src/scheduler.py
```

默认任务：
- 每交易日 15:30 自动更新数据
- 每交易日 16:00/16:15 自动执行选股扫描

---

## 🔧 自定义策略

在代码中使用自定义策略引擎：

```python
from src.stock_screener import run_custom_strategy

# 定义条件
my_strategy = {
    "name": "放量突破MA60",
    "conditions": [
        {"field": "volume_ratio", "op": ">", "value": 2.0},
        {"field": "close", "op": ">", "value": 0},
        {"field": "pct_change", "op": ">", "value": 3.0},
    ],
    "logic": "all",  # all=全部满足 / any=任一满足
}

results = run_custom_strategy(my_strategy)
```

---

## ⚠️ 免责声明

本系统仅供学习和研究使用，不构成任何投资建议。股市有风险，投资需谨慎。
使用者应自行承担投资决策的全部责任。

---

## 📄 技术栈

- **数据源**: AKShare（东方财富数据）
- **数据处理**: Pandas, NumPy
- **可视化**: Matplotlib, Plotly
- **Web 框架**: Streamlit
- **定时任务**: APScheduler
- **缓存格式**: Parquet（高性能列式存储）
