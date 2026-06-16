# ops-timesFM

基于 [Google TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m) 的**数据中心 AIOps 动态阈值告警**与 **BTC 行情回测**示例工程。用时间序列基础模型替代固定阈值，做无阈值异常检测和金融时序预测。

> 上游 TimesFM 库的原始说明见 [README_UPSTREAM.md](./README_UPSTREAM.md)。

---

## 能干什么

| 模块 | 路径 | 作用 |
|------|------|------|
| 可视化面板 | `viz/` | 浏览器里看 TimesFM 动态阈值告警（CPU% / P95 时延 × 1m/5m/15m） |
| 异常检测 | `anomaly_eval/` | 对 mock 时序做实时流式检测，输出告警 |
| BTC 回测 | `btc_eval/` | 用 TimesFM 滚动预测 BTC/USDT 1h 收盘价，回测策略 |
| TimesFM 模型 | `src/timesfm/` | 上游模型代码（pip editable 安装） |

---

## 目录结构

```
ops-timesFM/
├── viz/                       # 前端可视化（ECharts 静态页）
│   ├── index.html             # 浏览器打开这个
│   ├── data.json              # 预生成的预测结果（149KB，可直接看页面）
│   └── prepare_data.py        # 用 TimesFM 重新生成 data.json
├── anomaly_eval/              # 异常检测
│   ├── data/                  # mock 时序数据（cpu/latency/memory/qps.csv）
│   ├── detector.py            # 动态阈值检测核心
│   ├── generate_*.py          # mock 数据生成脚本
│   ├── run_detection.py       # 入口：跑 CPU 流式检测
│   └── results/               # 输出（gitignored）
├── btc_eval/                  # BTC 回测
│   ├── data/btcusdt_1h.csv    # BTC/USDT 1h K 线（mock 样本）
│   ├── metrics.py
│   ├── fetch_klines.py        # 从币安拉新数据
│   └── run_backtest.py        # 入口：跑回测
├── src/timesfm/               # TimesFM 2.5 模型代码（上游）
├── tests/                     # 单测
├── requirements.txt
├── pyproject.toml
└── README.md                  # 本文件
```

---

## 环境要求

- **Python ≥ 3.10**（在 3.13 上测过）
- 首次推理时 TimesFM 会自动从 HuggingFace 下载 ~800MB 的 `google/timesfm-2.5-200m` 权重，需要联网
- CPU 可跑（torch CPU 版即可），有 GPU 更快

---

## 🚀 快速启动（5 分钟看效果）

只想看可视化面板、不跑模型？跟着走：

```bash
# 1. clone
git clone https://github.com/ee07b505/ops-timesFM.git
cd ops-timesFM

# 2. 起一个静态文件服务器（任意一种都行）
python -m http.server 8000

# 3. 浏览器打开
#    http://127.0.0.1:8000/viz/
```

`viz/data.json` 已经预生成好，不需要跑模型就能看到完整面板。

---

## 完整启动（跑 TimesFM 推理）

### 1. 建虚拟环境 + 装依赖

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 安装基础依赖 + 运行时依赖 + 本地 timesfm 包
pip install -r requirements.txt
pip install torch pandas matplotlib
pip install -e .
```

### 2. 跑 CPU 异常检测

```bash
cd anomaly_eval
python run_detection.py
# → 读 data/cpu.csv，流式推理，输出 results/{alerts.csv, summary.json, timeline.png}
```

### 3. 跑 BTC 回测

```bash
cd btc_eval
python run_backtest.py
# → 读 data/btcusdt_1h.csv，滚动预测，输出 ../results/
```

### 4. 重新生成可视化数据

如果你改了 mock 数据或想刷新面板：

```bash
cd viz
python prepare_data.py
# → 用 TimesFM 重新推理，覆盖 data.json

# 然后再起 http server 看效果
python -m http.server 8000
```

---

## Mock 数据说明

所有数据都是脱敏 / 合成的样例：

| 文件 | 来源 | 说明 |
|------|------|------|
| `anomaly_eval/data/cpu.csv` | `generate_cpu.py` 合成 | 10 天 CPU 利用率，注入了 OOM、夜间死循环、崩溃等异常 |
| `anomaly_eval/data/latency.csv` | `generate_latency.py` 合成 | P95 时延，含 DB 慢查询、GC 停顿 |
| `anomaly_eval/data/memory.csv` | `generate_memory.py` 合成 | 内存使用 |
| `anomaly_eval/data/qps.csv` | `generate_qps.py` 合成 | 业务 QPS |
| `btc_eval/data/btcusdt_1h.csv` | `fetch_klines.py` 从币安拉取 | BTC/USDT 1h K 线样本 |

想换自己的数据：直接替换对应 CSV，列名保持一致即可。

---

## 致谢

- TimesFM 模型与核心代码 © Google Research，Apache 2.0 协议，详见 [LICENSE](./LICENSE) 与 [README_UPSTREAM.md](./README_UPSTREAM.md)
- 论文：[A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688)，ICML 2024
