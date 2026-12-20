# 美股 ETF 等权再平衡回测

使用本地 `futu_data`，比较组合等权再平衡和将同样的本金分别全仓买入并持有每只 ETF。运行回测时只读取本地行情和公司行动。

## 运行

需要 Git 和 Python 3.11 或更新版本。以下命令适用于 Linux 和 macOS。

### 克隆仓库并创建虚拟环境

```bash
git clone https://github.com/aka-matt/rotation8.git
cd rotation8
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`python3 -m venv .venv` 在项目目录中创建独立环境。也可以用 `python3 -m venv path/to/venv` 指定其他位置，并用 `source path/to/venv/bin/activate` 激活对应环境。

### 放置本地行情

`futu_data` 未纳入 Git。将已有的 `futu_data` 目录复制到仓库根目录，或在 [rotation.toml](rotation.toml) 中将 `data_dir` 设为已有数据目录的路径。例如，默认配置下 QQQ 的 2019 年行情位于 `futu_data/symbols/US.QQQ/5m/2019.parquet`，公司行动位于 `futu_data/symbols/US.QQQ/actions.json`。每个配置中的标的都需要回测区间对应年份的行情和公司行动文件。

### 运行回测

```bash
python rotation.py --config rotation.toml
```

编辑 [rotation.toml](rotation.toml) 可调整标的、日期、本金、再平衡周期、交易成本和路径。相对路径以配置文件所在目录为基准。配置中的初始本金为 100,000 美元，交易成本为 0 基点，区间为 2019-01-01 至 2026-12-01（含首尾日期），按月再平衡。

下次打开终端，进入仓库后可再次运行 `source .venv/bin/activate`，或直接运行 `.venv/bin/python rotation.py --config rotation.toml`。使用 `deactivate` 退出已激活的虚拟环境。

## 计算口径

- 根据 NYSE 交易日历提取本地未复权 5 分钟 K 线的收盘价，包括提前收盘日。缺失收盘价时报告对应标的和日期并退出。
- 两类策略都在区间内首个交易日按收盘价建仓，允许碎股。组合在每周期最后一个交易日以收盘价恢复等权。区间最后一个交易日只估值，持仓按市值计入期末净值。
- 分红按除息日确认，先按原股数计入现金，再按公司行动调整股数。组合在下次再平衡时投资现金。单标的基准全程持有，分红留在现金中。现金不计息，回测未计税。
- 成本按买卖成交金额双向计收，包括建仓。再平衡时扣除成本后按相同金额配置每只标的。
- 盈亏为含现金的期末净值减初始本金。最大回撤为日收盘净值相对历史高点的最大跌幅，历史高点包含初始本金。年化波动率按日收益率样本标准差乘以 √252。

## 结果

- `rotation_results/summary.csv` 汇总期末净值、盈亏、总收益率、年化收益率、最大回撤、年化波动率、累计分红、交易成本、成交额和再平衡次数。CSV 中的比率使用小数，例如 `0.25` 对应 25%。
- `rotation_results/daily.csv` 包含每个策略的每日净值、现金、分红、交易成本、成交额、调仓标记和回撤。`allocated` 包括首次建仓。
