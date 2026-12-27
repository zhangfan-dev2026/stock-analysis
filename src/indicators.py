"""
indicators.py - 技术指标计算模块

纯 numpy/pandas 实现，不依赖 TA-Lib。
所有函数接收标准 DataFrame（含 open/high/low/close/volume/turnover 列），
计算结果作为新列添加到 DataFrame 中并返回。
"""

import logging
from typing import Tuple, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────
def _ema(series: pd.Series, period: int) -> pd.Series:
    """
    指数移动平均线 (EMA)
    使用标准公式：EMA_t = price_t * k + EMA_{t-1} * (1-k)
    其中 k = 2 / (period + 1)
    """
    return series.ewm(span=period, adjust=False).mean()


def _sma(series: pd.Series, period: int) -> pd.Series:
    """简单移动平均线 (SMA)"""
    return series.rolling(window=period, min_periods=1).mean()


def _validate_df(df: pd.DataFrame) -> pd.DataFrame:
    """校验并返回副本，避免修改原始数据"""
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame 缺少必要列: {missing}")
    return df.copy()


# ──────────────────────────────────────────────
# 1. 成交量指标 (VOL)
# ──────────────────────────────────────────────
def calc_volume(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算成交量相关指标：
    - vol_ma5 / vol_ma10 / vol_ma20: 5/10/20日均量
    - volume_ratio: 量比 = 当日成交量 / 5日平均成交量
    """
    df = _validate_df(df)
    df["vol_ma5"] = df["volume"].rolling(window=5, min_periods=1).mean()
    df["vol_ma10"] = df["volume"].rolling(window=10, min_periods=1).mean()
    df["vol_ma20"] = df["volume"].rolling(window=20, min_periods=1).mean()
    # 量比：当日成交量 / 过去5日平均成交量
    df["volume_ratio"] = df["volume"] / df["vol_ma5"].replace(0, np.nan)
    return df


# ──────────────────────────────────────────────
# 2. MACD 指标
# ──────────────────────────────────────────────
def calc_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """
    计算 MACD 指标（标准 EMA 算法）

    参数：
        fast: 快线周期，默认12
        slow: 慢线周期，默认26
        signal: 信号线周期，默认9

    计算步骤：
        1. DIF = EMA(close, fast) - EMA(close, slow)
        2. DEA = EMA(DIF, signal)
        3. MACD柱 = (DIF - DEA) * 2
    """
    df = _validate_df(df)
    ema_fast = _ema(df["close"], fast)
    ema_slow = _ema(df["close"], slow)
    df["dif"] = ema_fast - ema_slow
    df["dea"] = _ema(df["dif"], signal)
    df["macd_hist"] = (df["dif"] - df["dea"]) * 2  # MACD 柱状图（国内习惯×2）
    return df


# ──────────────────────────────────────────────
# 3. OBV 能量潮
# ──────────────────────────────────────────────
def calc_obv(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算 OBV (On Balance Volume) 能量潮指标

    算法：
        - 收盘价上涨日：OBV = 前日OBV + 当日成交量
        - 收盘价下跌日：OBV = 前日OBV - 当日成交量
        - 收盘价不变日：OBV = 前日OBV
    """
    df = _validate_df(df)
    # 价格变化方向：1=上涨, -1=下跌, 0=不变
    direction = np.sign(df["close"].diff())
    direction.iloc[0] = 0  # 第一行没有 diff
    # 累计 OBV
    df["obv"] = (direction * df["volume"]).cumsum()
    # OBV 的均线，用于趋势判断
    df["obv_ma5"] = df["obv"].rolling(window=5, min_periods=1).mean()
    df["obv_ma20"] = df["obv"].rolling(window=20, min_periods=1).mean()
    return df


# ──────────────────────────────────────────────
# 4. 换手率指标
# ──────────────────────────────────────────────
def calc_turnover(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算换手率相关指标：
    - turnover_rate: 当日换手率（若数据源已提供则保留）
    - turnover_ma5: 5日平均换手率
    - turnover_ma10: 10日平均换手率
    - turnover_trend: 换手率变化趋势 = 当日换手率 / 5日均值
    """
    df = _validate_df(df)
    if "turnover_rate" not in df.columns:
        df["turnover_rate"] = np.nan
    df["turnover_ma5"] = df["turnover_rate"].rolling(window=5, min_periods=1).mean()
    df["turnover_ma10"] = df["turnover_rate"].rolling(window=10, min_periods=1).mean()
    # 换手率趋势 = 当日 / 5日均值（>1 表示放量，<1 表示缩量）
    df["turnover_trend"] = df["turnover_rate"] / df["turnover_ma5"].replace(0, np.nan)
    return df


# ──────────────────────────────────────────────
# 5. 均线系统 (MA)
# ──────────────────────────────────────────────
def calc_ma(df: pd.DataFrame, periods: list = None) -> pd.DataFrame:
    """
    计算移动平均线系统

    参数：
        periods: 均线周期列表，默认 [5, 10, 20, 60, 120, 250]

    生成列: ma5, ma10, ma20, ma60, ma120, ma250
    """
    df = _validate_df(df)
    if periods is None:
        periods = [5, 10, 20, 60, 120, 250]
    for p in periods:
        df[f"ma{p}"] = df["close"].rolling(window=p, min_periods=1).mean()
    return df


def check_ma_alignment(df: pd.DataFrame) -> str:
    """
    判断均线排列状态。

    多头排列：MA5 > MA10 > MA20 > MA60（短期均线在上）
    空头排列：MA5 < MA10 < MA20 < MA60（短期均线在下）
    其他情况返回 "neutral"（交叉/震荡）

    返回: "bullish" / "bearish" / "neutral"
    """
    if len(df) < 1:
        return "neutral"

    last = df.iloc[-1]
    mas = {}
    for p in [5, 10, 20, 60]:
        col = f"ma{p}"
        if col not in df.columns:
            return "neutral"
        mas[p] = last[col]

    # 多头排列: 短期均线 > 长期均线
    if mas[5] > mas[10] > mas[20] > mas[60]:
        return "bullish"
    # 空头排列: 短期均线 < 长期均线
    elif mas[5] < mas[10] < mas[20] < mas[60]:
        return "bearish"
    else:
        return "neutral"


# ──────────────────────────────────────────────
# 6. 布林带 (BOLL)
# ──────────────────────────────────────────────
def calc_boll(df: pd.DataFrame, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """
    计算布林带 (Bollinger Bands)

    参数：
        period: 中轨均线周期，默认20
        num_std: 标准差倍数，默认2.0

    计算：
        中轨 = MA(close, period)
        上轨 = 中轨 + num_std * STD(close, period)
        下轨 = 中轨 - num_std * STD(close, period)
        带宽 = (上轨 - 下轨) / 中轨
    """
    df = _validate_df(df)
    df["boll_mid"] = df["close"].rolling(window=period, min_periods=1).mean()
    rolling_std = df["close"].rolling(window=period, min_periods=1).std()
    df["boll_upper"] = df["boll_mid"] + num_std * rolling_std
    df["boll_lower"] = df["boll_mid"] - num_std * rolling_std
    # 带宽 = (上轨 - 下轨) / 中轨 * 100
    df["boll_width"] = (df["boll_upper"] - df["boll_lower"]) / df["boll_mid"].replace(0, np.nan) * 100
    return df


# ──────────────────────────────────────────────
# 7. KDJ 随机指标
# ──────────────────────────────────────────────
def calc_kdj(df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3) -> pd.DataFrame:
    """
    计算 KDJ 随机指标

    参数：
        n: RSV 周期，默认9
        m1: K 平滑因子，默认3
        m2: D 平滑因子，默认3

    计算：
        RSV = (close - LLV(low,n)) / (HHV(high,n) - LLV(low,n)) * 100
        K = SMA(RSV, m1)   [此处 SMA 为递推平滑]
        D = SMA(K, m2)
        J = 3*K - 2*D
    """
    df = _validate_df(df)

    low_n = df["low"].rolling(window=n, min_periods=1).min()
    high_n = df["high"].rolling(window=n, min_periods=1).max()

    # RSV 计算，避免分母为零
    rsv = (df["close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    rsv = rsv.fillna(50)  # 分母为零时 RSV 取中值50

    # K、D 使用递推平滑（与通达信公式一致）
    # K_t = (1/m1) * RSV_t + (1 - 1/m1) * K_{t-1}
    k_values = np.zeros(len(df))
    d_values = np.zeros(len(df))
    k_values[0] = 50  # 初始值
    d_values[0] = 50

    for i in range(1, len(df)):
        k_values[i] = (1.0 / m1) * rsv.iloc[i] + (1 - 1.0 / m1) * k_values[i - 1]
        d_values[i] = (1.0 / m2) * k_values[i] + (1 - 1.0 / m2) * d_values[i - 1]

    df["kdj_k"] = k_values
    df["kdj_d"] = d_values
    df["kdj_j"] = 3 * df["kdj_k"] - 2 * df["kdj_d"]

    return df


# ──────────────────────────────────────────────
# 综合计算函数
# ──────────────────────────────────────────────
def calc_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    一次性计算所有技术指标。

    参数：
        df: 含标准列的行情 DataFrame

    返回：
        添加了所有指标列的 DataFrame
    """
    if df is None or df.empty:
        return df

    df = calc_volume(df)
    df = calc_macd(df)
    df = calc_obv(df)
    df = calc_turnover(df)
    df = calc_ma(df)
    df = calc_boll(df)
    df = calc_kdj(df)

    # 额外计算：振幅、涨跌幅（如果数据源未提供）
    if "pct_change" not in df.columns or df["pct_change"].isna().all():
        df["pct_change"] = df["close"].pct_change() * 100

    if "amplitude" not in df.columns or df["amplitude"].isna().all():
        df["amplitude"] = (df["high"] - df["low"]) / df["close"].shift(1).replace(0, np.nan) * 100

    return df


def get_latest_indicators(df: pd.DataFrame) -> dict:
    """
    获取最新一根 K 线的所有指标值，返回字典。
    方便报告生成和阶段判定使用。
    """
    if df is None or df.empty:
        return {}

    last = df.iloc[-1]
    result = {}
    for col in df.columns:
        val = last[col]
        if isinstance(val, (np.floating, np.integer)):
            result[col] = float(val)
        elif isinstance(val, (float, int)):
            result[col] = val
        else:
            result[col] = val
    result["ma_alignment"] = check_ma_alignment(df)
    return result


if __name__ == "__main__":
    # 快速测试
    logging.basicConfig(level=logging.INFO)
    from data_fetcher import fetch_stock_daily
    df = fetch_stock_daily("000001", start_date="20240101")
    if not df.empty:
        df = calc_all_indicators(df)
        info = get_latest_indicators(df)
        print("最新指标:")
        for k, v in sorted(info.items()):
            print(f"  {k}: {v}")
