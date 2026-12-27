"""
chip_analysis.py - 筹码分布分析模块

使用成本均线法模拟筹码分布，计算获利盘/套牢盘比例、筹码集中度等。
"""

import logging
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def calc_cost_ma(df: pd.DataFrame, periods: list = None) -> pd.DataFrame:
    """
    计算成本均线（成交均价线）。

    用成交额/成交量近似计算各周期的平均持仓成本。
    参数:
        periods: 均线周期列表，默认 [5, 10, 20, 60, 120, 250]
    """
    if periods is None:
        periods = [5, 10, 20, 60, 120, 250]

    df = df.copy()

    # 计算日均成交价 = 成交额 / 成交量
    if "turnover" in df.columns and "volume" in df.columns:
        df["avg_price"] = df["turnover"] / df["volume"].replace(0, np.nan)
    else:
        # 使用典型价格近似
        df["avg_price"] = (df["high"] + df["low"] + df["close"]) / 3

    # 各周期成本均线
    for p in periods:
        vol_sum = df["volume"].rolling(window=p, min_periods=1).sum()
        turnover_sum = df["turnover"].rolling(window=p, min_periods=1).sum() if "turnover" in df.columns else None

        if turnover_sum is not None:
            df[f"cost_ma{p}"] = turnover_sum / vol_sum.replace(0, np.nan)
        else:
            df[f"cost_ma{p}"] = df["avg_price"].rolling(window=p, min_periods=1).mean()

    return df


def calc_chip_distribution(df: pd.DataFrame, price_bins: int = 100) -> Dict:
    """
    模拟筹码分布。

    使用成交量加权的价格分布来近似筹码分布。
    假设：每个交易日成交的股票在当日价格区间内均匀分布。

    参数：
        df: 行情 DataFrame
        price_bins: 价格区间划分数量

    返回：
        {
            "price_levels": 价格区间列表,
            "chip_pct": 各价格区间的筹码占比,
            "peak_price": 筹码最密集的价格,
            "concentration": 筹码集中度 (0-100),
        }
    """
    if df is None or len(df) < 5:
        return {"price_levels": [], "chip_pct": [], "peak_price": 0, "concentration": 0}

    # 使用最近 120 个交易日的数据
    data = df.tail(120).copy()

    # 计算每个交易日的典型价格
    if "turnover" in data.columns and "volume" in data.columns:
        data["typical_price"] = data["turnover"] / data["volume"].replace(0, np.nan)
        data["typical_price"] = data["typical_price"].fillna((data["high"] + data["low"] + data["close"]) / 3)
    else:
        data["typical_price"] = (data["high"] + data["low"] + data["close"]) / 3

    # 以时间衰减权重：越近的交易日筹码权重越高（半衰期30天）
    n = len(data)
    decay_weights = np.exp(-0.693 * np.arange(n)[::-1] / 30)  # 半衰期30天
    data["weight"] = decay_weights * data["volume"]

    # 构建价格-成交量分布
    price_min = data["low"].min()
    price_max = data["high"].max()

    if price_max <= price_min:
        return {"price_levels": [], "chip_pct": [], "peak_price": 0, "concentration": 0}

    bin_edges = np.linspace(price_min, price_max, price_bins + 1)
    chip_values = np.zeros(price_bins)

    for _, row in data.iterrows():
        # 当日价格区间 [low, high]
        low = row["low"]
        high = row["high"]
        vol = row["weight"]

        if np.isnan(low) or np.isnan(high) or np.isnan(vol) or vol <= 0:
            continue

        # 找到价格区间对应的 bins
        low_bin = np.searchsorted(bin_edges, low, side="right") - 1
        high_bin = np.searchsorted(bin_edges, high, side="right") - 1

        low_bin = max(0, min(low_bin, price_bins - 1))
        high_bin = max(0, min(high_bin, price_bins - 1))

        if high_bin >= low_bin:
            vol_per_bin = vol / (high_bin - low_bin + 1)
            chip_values[low_bin:high_bin + 1] += vol_per_bin

    # 归一化为百分比
    total = chip_values.sum()
    if total > 0:
        chip_pct = chip_values / total * 100
    else:
        chip_pct = chip_values

    # 价格区间中心点
    price_levels = (bin_edges[:-1] + bin_edges[1:]) / 2

    # 筹码最密集的价格（峰值）
    peak_idx = np.argmax(chip_pct)
    peak_price = price_levels[peak_idx]

    # 筹码集中度：用 70% 筹码覆盖的价格区间宽度来衡量
    # 集中度 = 100 - 区间宽度百分比
    sorted_idx = np.argsort(chip_pct)[::-1]
    cumsum = np.cumsum(chip_pct[sorted_idx])
    n70 = np.searchsorted(cumsum, 70) + 1
    if n70 > 0:
        top_prices = price_levels[sorted_idx[:n70]]
        width_pct = (top_prices.max() - top_prices.min()) / peak_price * 100 if peak_price > 0 else 100
        concentration = max(0, min(100, 100 - width_pct * 2))
    else:
        concentration = 0

    return {
        "price_levels": price_levels.tolist(),
        "chip_pct": chip_pct.tolist(),
        "peak_price": round(float(peak_price), 2),
        "concentration": round(float(concentration), 1),
    }


def calc_profit_ratio(df: pd.DataFrame) -> Dict:
    """
    计算获利盘和套牢盘比例。

    使用成本均线法：
    - 以各周期成本均线的成交量为权重
    - 成本 < 当前收盘价的为获利盘
    - 成本 > 当前收盘价的为套牢盘

    返回:
        {"profit_ratio": 获利盘比例%, "loss_ratio": 套牢盘比例%}
    """
    if df is None or len(df) < 5:
        return {"profit_ratio": 0, "loss_ratio": 0}

    data = df.tail(120).copy()

    # 计算各周期成本
    periods = [5, 10, 20, 60, 120]
    costs = {}
    volumes = {}

    for p in periods:
        if p > len(data):
            continue
        vol_sum = data["volume"].tail(p).sum()
        if "turnover" in data.columns:
            turnover_sum = data["turnover"].tail(p).sum()
            if vol_sum > 0:
                costs[p] = turnover_sum / vol_sum
            else:
                costs[p] = data["close"].tail(p).mean()
        else:
            costs[p] = data["close"].tail(p).mean()
        volumes[p] = vol_sum

    if not costs:
        return {"profit_ratio": 0, "loss_ratio": 0}

    current_price = data["close"].iloc[-1]

    # 加权计算获利盘比例
    total_vol = sum(volumes.values())
    profit_vol = 0

    for p, cost in costs.items():
        if cost < current_price:
            profit_vol += volumes[p]

    profit_ratio = profit_vol / total_vol * 100 if total_vol > 0 else 0
    loss_ratio = 100 - profit_ratio

    return {
        "profit_ratio": round(profit_ratio, 1),
        "loss_ratio": round(loss_ratio, 1),
    }


def get_chip_summary(df: pd.DataFrame) -> dict:
    """
    获取筹码分析的综合摘要。

    返回:
        {
            "profit_ratio": 获利盘比例,
            "loss_ratio": 套牢盘比例,
            "chip_peak_price": 筹码峰值价格,
            "chip_concentration": 筹码集中度,
            "current_vs_peak": 当前价相对筹码峰值的位置(%),
        }
    """
    chip_dist = calc_chip_distribution(df)
    profit_info = calc_profit_ratio(df)

    current_price = df["close"].iloc[-1] if len(df) > 0 else 0
    peak_price = chip_dist.get("peak_price", 0)

    # 当前价相对筹码峰值的位置
    if peak_price > 0:
        current_vs_peak = (current_price - peak_price) / peak_price * 100
    else:
        current_vs_peak = 0

    return {
        "profit_ratio": profit_info["profit_ratio"],
        "loss_ratio": profit_info["loss_ratio"],
        "chip_peak_price": peak_price,
        "chip_concentration": chip_dist.get("concentration", 0),
        "current_vs_peak": round(current_vs_peak, 1),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_fetcher import fetch_stock_daily

    df = fetch_stock_daily("000001", start_date="20240101")
    if not df.empty:
        summary = get_chip_summary(df)
        print("筹码分析摘要:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
