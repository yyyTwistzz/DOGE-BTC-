# DOGE 与 BTC 每日最高价

[打开项目展示网页](https://yyytwistzz.github.io/doge-btc-price-analysis/)

我负责 Member C 的每日最高价聚合与线性图。两种资产按各自的样本区间展示，DOGE 原始数据未注明计价单位，BTC 以 USDT 计价。

DS 2043 第 14 组课程项目。[整合脚本](Dogecoin_Data_Analytics.py) 包含数据清洗、历史极值、每日聚合、线性与对数作图。我的工作可搜索 `calculate_daily_high` 定位。

![DOGE 每日最高价图](output/figures/DOGE_daily_high_linear.png)

输入为 `data/02doge.csv` 与 BTC 月度日线压缩包。运行后在 `output/` 查看清洗数据、每日最高价、统计和图表。

## 在本地运行

在仓库根目录执行以下命令。

```
python -m pip install pandas matplotlib
python Dogecoin_Data_Analytics.py
```

网页入口为根目录的 `index.html`。GitHub Pages 发布目录为当前分支的 `/(root)`。
