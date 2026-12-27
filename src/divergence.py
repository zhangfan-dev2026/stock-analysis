"""
divergence.py - 背离检测算法

检测 MACD 顶背离和底背离，用于判断趋势反转信号。
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DivergenceSignal:
    """背离信号数据结构"""
    type: str           # "top" 顶背离 / "bottom" 底背离
    start_date: str     # 背离起点日期
    end_date: str       # 背离终点日期（最新）
    strength: float     # 背离强度 0-100
    description: str    # 背离描述

    def to_dict(self) -> dict:
        return asdict(self)


def _find_local_extrema(series: pd.Series, window: int = 5, mode: str = "max") -> List[int]:
    """
    查找局部极值点的索引。

    使用滑动窗口比较法（不依赖 scipy），找到比左右各 window 个值都大/小的点。

    参数：
        series: 数值序列
        window: 左右各比较的窗口大小
        mode: "max" 找极大值 / "min" 找极小值

    返回：
        极值点在序列中的索引列表
    """
    indices = []
    values = series.values
    n = len(values)

    for i in range(window, n - window):
        left = values[max(0, i - window):i]
        right = values[i + 1:min(n, i + window + 1)]

        if len(left) == 0 or len(right) == 0:
            continue

        if mode == "max":
            if values[i] >= np.max(left) and values[i] >= np.max(right) and values[i] > 0:
                indices.append(i)
        elif mode == "min":
            if values[i] <= np.min(left) and values[i] <= np.min(right):
                indices.append(i)

    return indices


def detect_divergence(df: pd.DataFrame, window: int = 60,
                      extrema_window: int = 5) -> List[DivergenceSignal]:
    """
    检测 MACD 背离信号。

    顶背离：价格创新高，但 MACD (DIF) 未创新高 → 看跌信号
    底背离：价格创新低，但 MACD (DIF) 未创新低 → 看涨信号

    参数：
        df: 含 close, dif 列的 DataFrame（需先计算 MACD）
        window: 检测窗口，默认最近60个交易日
        extrema_window: 局部极值检测窗口

    返回：
        DivergenceSignal 列表
    """
    signals = []

    if df is None or len(df) < 20:
        return signals

    if "dif" not in df.columns:
        logger.warning("DataFrame 缺少 dif 列，请先计算 MACD")
        return signals

    # 取最近 window 个交易日的数据
    data = df.tail(window).copy().reset_index(drop=True)

    if len(data) < 20:
        return signals

    dates = data["date"].values if "date" in data.columns else np.arange(len(data))
    close = data["close"]
    dif = data["dif"]

    # ─── 检测顶背离 ───
    # 找价格的局部极大值点
    price_peaks = _find_local_extrema(close, window=extrema_window, mode="max")
    # 找 DIF 的局部极大值点
    dif_peaks = _find_local_extrema(dif, window=extrema_window, mode="max")

    # 比较相邻的价格峰值和 DIF 峰值
    if len(price_peaks) >= 2 and len(dif_peaks) >= 2:
        # 取最近两个价格峰值
        p1_idx = price_peaks[-2]
        p2_idx = price_peaks[-1]

        # 在价格第二个峰值附近寻找对应的 DIF 峰值
        # 允许一定的时间偏移（前后 extrema_window 天）
        offset = extrema_window * 2
        dif_p1_candidates = [i for i in dif_peaks if abs(i - p1_idx) <= offset]
        dif_p2_candidates = [i for i in dif_peaks if abs(i - p2_idx) <= offset]

        if dif_p1_candidates and dif_p2_candidates:
            dif_p1 = dif_p1_candidates[-1]
            dif_p2 = dif_p2_candidates[-1]

            # 顶背离条件：价格新高 但 DIF 未新高
            if close.iloc[p2_idx] > close.iloc[p1_idx] and dif.iloc[dif_p2] < dif.iloc[dif_p1]:
                # 计算强度：DIF 差值占前高的比例
                dif_decline_pct = (dif.iloc[dif_p1] - dif.iloc[dif_p2]) / (abs(dif.iloc[dif_p1]) + 1e-10) * 100
                strength = min(100, max(20, dif_decline_pct * 50 + 30))

                date_start = str(dates[p1_idx])[:10]
                date_end = str(dates[p2_idx])[:10]

                signals.append(DivergenceSignal(
                    type="top",
                    start_date=date_start,
                    end_date=date_end,
                    strength=round(strength, 1),
                    description=(
                        f"顶背离: 价格从{close.iloc[p1_idx]:.2f}涨到{close.iloc[p2_idx]:.2f}(创新高)，"
                        f"但DIF从{dif.iloc[dif_p1]:.4f}降至{dif.iloc[dif_p2]:.4f}(未创新高)"
                    )
                ))

    # ─── 检测底背离 ───
    # 找价格的局部极小值点
    price_troughs = _find_local_extrema(close, window=extrema_window, mode="min")
    # 找 DIF 的局部极小值点
    dif_troughs = _find_local_extrema(dif, window=extrema_window, mode="min")

    if len(price_troughs) >= 2 and len(dif_troughs) >= 2:
        # 取最近两个价格低谷
        t1_idx = price_troughs[-2]
        t2_idx = price_troughs[-1]

        offset = extrema_window * 2
        dif_t1_candidates = [i for i in dif_troughs if abs(i - t1_idx) <= offset]
        dif_t2_candidates = [i for i in dif_troughs if abs(i - t2_idx) <= offset]

        if dif_t1_candidates and dif_t2_candidates:
            dif_t1 = dif_t1_candidates[-1]
            dif_t2 = dif_t2_candidates[-1]

            # 底背离条件：价格新低 但 DIF 未新低
            if close.iloc[t2_idx] < close.iloc[t1_idx] and dif.iloc[dif_t2] > dif.iloc[dif_t1]:
                # 计算强度
                dif_rise_pct = (dif.iloc[dif_t2] - dif.iloc[dif_t1]) / (abs(dif.iloc[dif_t1]) + 1e-10) * 100
                strength = min(100, max(20, dif_rise_pct * 50 + 30))

                date_start = str(dates[t1_idx])[:10]
                date_end = str(dates[t2_idx])[:10]

                signals.append(DivergenceSignal(
                    type="bottom",
                    start_date=date_start,
                    end_date=date_end,
                    strength=round(strength, 1),
                    description=(
                        f"底背离: 价格从{close.iloc[t1_idx]:.2f}跌到{close.iloc[t2_idx]:.2f}(创新低)，"
                        f"但DIF从{dif.iloc[dif_t1]:.4f}升至{dif.iloc[dif_t2]:.4f}(未创新低)"
                    )
                ))

    return signals


def check_macd_golden_cross(df: pd.DataFrame, lookback: int = 5) -> bool:
    """
    检测 MACD 是否在近期出现金叉。

    金叉定义：DIF 从下方穿越 DEA（前一日 DIF < DEA，当日 DIF >= DEA）

    参数：
        df: 含 dif, dea 列的 DataFrame
        lookback: 检查最近N日是否有金叉

    返回：
        bool
    """
    if df is None or len(df) < lookback + 1:
        return False
    if "dif" not in df.columns or "dea" not in df.columns:
        return False

    recent = df.tail(lookback + 1)
    for i in range(1, len(recent)):
        if recent.iloc[i - 1]["dif"] < recent.iloc[i - 1]["dea"] and \
           recent.iloc[i]["dif"] >= recent.iloc[i]["dea"]:
            return True
    return False


def check_macd_death_cross(df: pd.DataFrame, lookback: int = 5) -> bool:
    """
    检测 MACD 是否在近期出现死叉。

    死叉定义：DIF 从上方穿越 DEA（前一日 DIF > DEA，当日 DIF <= DEA）
    """
    if df is None or len(df) < lookback + 1:
        return False
    if "dif" not in df.columns or "dea" not in df.columns:
        return False

    recent = df.tail(lookback + 1)
    for i in range(1, len(recent)):
        if recent.iloc[i - 1]["dif"] > recent.iloc[i - 1]["dea"] and \
           recent.iloc[i]["dif"] <= recent.iloc[i]["dea"]:
            return True
    return False


def check_macd_near_golden_cross(df: pd.DataFrame) -> bool:
    """
    检测 MACD 是否即将金叉（DIF 与 DEA 差距在缩小且 DIF 接近 DEA）。
    """
    if df is None or len(df) < 3:
        return False
    if "dif" not in df.columns or "dea" not in df.columns:
        return False

    last = df.iloc[-1]
    dif = last["dif"]
    dea = last["dea"]

    # DIF < DEA 但差距很小（DIF 在 DEA 的 95% 以上）
    if dif < dea and dea != 0:
        ratio = dif / dea
        if 0.9 < ratio < 1.0:
            return True
    # 或者已经金叉
    if dif >= dea:
        return True
    return False


def get_divergence_summary(df: pd.DataFrame, window: int = 60) -> dict:
    """
    获取背离检测的综合摘要。

    返回：
        {
            "has_top_divergence": bool,
            "has_bottom_divergence": bool,
            "signals": [DivergenceSignal dicts],
            "macd_golden_cross": bool,
            "macd_death_cross": bool,
            "macd_near_golden_cross": bool,
        }
    """
    signals = detect_divergence(df, window=window)

    return {
        "has_top_divergence": any(s.type == "top" for s in signals),
        "has_bottom_divergence": any(s.type == "bottom" for s in signals),
        "signals": [s.to_dict() for s in signals],
        "macd_golden_cross": check_macd_golden_cross(df),
        "macd_death_cross": check_macd_death_cross(df),
        "macd_near_golden_cross": check_macd_near_golden_cross(df),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_fetcher import fetch_stock_daily
    from indicators import calc_macd

    df = fetch_stock_daily("000001", start_date="20230101")
    if not df.empty:
        df = calc_macd(df)
        signals = detect_divergence(df)
        for s in signals:
            print(f"[{s.type}] {s.start_date} -> {s.end_date}: {s.description}")
            print(f"  强度: {s.strength}")
