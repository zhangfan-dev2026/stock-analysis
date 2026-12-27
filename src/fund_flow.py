"""
fund_flow.py - 资金流向分析模块

基于成交量和价格变化估算资金流向，拆分大单/中单/小单。
当 AKShare 资金流向接口可用时优先使用接口数据。
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def estimate_fund_flow(df: pd.DataFrame) -> pd.DataFrame:
    """
    基于价量关系估算每日资金流向。

    算法思路：
    - 用日内价格位置（收盘价在最高最低价的相对位置）判断多空力量
    - 价格位置 > 0.5 视为买方主导，资金净流入
    - 价格位置 < 0.5 视为卖方主导，资金净流出
    - 净流入额 = 成交额 × (价格位置 × 2 - 1)

    参数位置指标 (Money Flow Position)：
        MFP = (close - low) / (high - low)
        净流入 = turnover × MFP
        净流出 = turnover × (1 - MFP)
    """
    df = df.copy()

    # 计算日内价格位置
    price_range = df["high"] - df["low"]
    price_range = price_range.replace(0, np.nan)
    df["money_flow_position"] = (df["close"] - df["low"]) / price_range
    df["money_flow_position"] = df["money_flow_position"].fillna(0.5)

    # 估算资金流向
    if "turnover" in df.columns:
        df["net_inflow"] = df["turnover"] * (df["money_flow_position"] * 2 - 1)
    else:
        # 用成交量×均价近似
        avg_price = (df["high"] + df["low"] + df["close"]) / 3
        estimated_turnover = df["volume"] * avg_price
        df["net_inflow"] = estimated_turnover * (df["money_flow_position"] * 2 - 1)

    # 大单/中单/小单拆分（基于振幅和成交量的经验规则）
    # 振幅大且成交量大的交易日，大单占比高
    if "amplitude" in df.columns:
        amp = df["amplitude"].fillna(0)
    else:
        amp = (df["high"] - df["low"]) / df["close"].shift(1).replace(0, np.nan) * 100
        amp = amp.fillna(0)

    # 大单比例估算：振幅越大，大单占比越高
    # 经验公式：大单占比 = min(80%, 振幅% × 10)
    df["large_order_ratio"] = np.clip(amp * 10, 5, 80) / 100
    df["medium_order_ratio"] = np.clip((1 - df["large_order_ratio"]) * 0.4, 5, 40) / 100
    df["small_order_ratio"] = 1 - df["large_order_ratio"] - df["medium_order_ratio"]

    # 各类资金净流入
    abs_inflow = df["net_inflow"].abs()
    df["large_net_inflow"] = abs_inflow * df["large_order_ratio"] * np.sign(df["net_inflow"])
    df["medium_net_inflow"] = abs_inflow * df["medium_order_ratio"] * np.sign(df["net_inflow"])
    df["small_net_inflow"] = abs_inflow * df["small_order_ratio"] * np.sign(df["net_inflow"])

    return df


def calc_fund_flow_summary(df: pd.DataFrame, periods: list = None) -> Dict:
    """
    计算资金流向摘要。

    参数：
        df: 行情 DataFrame（需先调用 estimate_fund_flow）
        periods: 统计周期列表，默认 [1, 3, 5, 10, 20]

    返回：
        各周期的资金净流入汇总
    """
    if periods is None:
        periods = [1, 3, 5, 10, 20]

    if "net_inflow" not in df.columns:
        df = estimate_fund_flow(df)

    summary = {}
    for p in periods:
        recent = df.tail(p)
        summary[f"{p}d"] = {
            "net_inflow": round(recent["net_inflow"].sum(), 0),
            "large_net_inflow": round(recent["large_net_inflow"].sum(), 0) if "large_net_inflow" in recent.columns else 0,
            "medium_net_inflow": round(recent["medium_net_inflow"].sum(), 0) if "medium_net_inflow" in recent.columns else 0,
            "small_net_inflow": round(recent["small_net_inflow"].sum(), 0) if "small_net_inflow" in recent.columns else 0,
            "avg_daily_inflow": round(recent["net_inflow"].mean(), 0),
        }

    # 资金流向趋势：近5日 vs 前5日
    if len(df) >= 10:
        recent_5 = df.tail(5)["net_inflow"].sum()
        prev_5 = df.tail(10).head(5)["net_inflow"].sum()
        summary["trend"] = "improving" if recent_5 > prev_5 else "deteriorating"
        summary["trend_value"] = round(recent_5 - prev_5, 0)
    else:
        summary["trend"] = "unknown"
        summary["trend_value"] = 0

    return summary


def try_fetch_akshare_fund_flow(stock_code: str) -> Optional[pd.DataFrame]:
    """
    尝试使用 AKShare 获取个股资金流向数据（如有接口可用）。

    返回标准 DataFrame 或 None。
    """
    try:
        import akshare as ak
        df = ak.stock_individual_fund_flow(stock=stock_code, market="sh" if stock_code.startswith("6") else "sz")
        if df is not None and not df.empty:
            logger.info(f"AKShare 获取到 {stock_code} 资金流向数据")
            return df
    except Exception as e:
        logger.debug(f"AKShare 资金流向接口不可用: {e}")
    return None


def get_fund_flow_summary(df: pd.DataFrame) -> dict:
    """
    获取资金流向的综合摘要（对外接口）。

    返回:
        {
            "periods": 各周期汇总,
            "large_order_trend": 大单趋势,
            "main_force_direction": 主力方向(净流入/净流出/平衡),
        }
    """
    df = estimate_fund_flow(df)
    periods_summary = calc_fund_flow_summary(df)

    # 判断主力方向
    if len(df) >= 5:
        recent_5_large = df.tail(5)["large_net_inflow"].sum()
        threshold = df.tail(5)["turnover"].sum() * 0.05  # 近5日成交额的5%
        if recent_5_large > threshold:
            main_direction = "大单净流入（主力买入）"
        elif recent_5_large < -threshold:
            main_direction = "大单净流出（主力卖出）"
        else:
            main_direction = "大单平衡（主力观望）"
    else:
        main_direction = "数据不足"

    return {
        "periods": periods_summary,
        "main_force_direction": main_direction,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_fetcher import fetch_stock_daily

    df = fetch_stock_daily("000001", start_date="20240101")
    if not df.empty:
        summary = get_fund_flow_summary(df)
        print("资金流向摘要:")
        print(f"  主力方向: {summary['main_force_direction']}")
        for period, data in summary["periods"].items():
            if isinstance(data, dict):
                print(f"  {period}: 净流入={data['net_inflow']:.0f}")
