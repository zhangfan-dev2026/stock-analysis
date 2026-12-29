"""
stock_screener.py - 选股引擎

内置三大选股策略 + 自定义策略引擎：
1. 涨停回调整理选股 (limit_up_consolidation)
2. 底部放量突破选股 (bottom_breakout)
3. 连续缩量回调选股 (vol_shrink_pullback)
"""

import logging
from typing import Dict, List, Optional, Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 加载配置
# ──────────────────────────────────────────────
def _load_config() -> dict:
    """加载选股相关配置"""
    settings_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    strategies_path = Path(__file__).resolve().parent.parent / "config" / "strategies.yaml"

    settings = {}
    strategies = {}

    if settings_path.exists():
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = yaml.safe_load(f) or {}

    if strategies_path.exists():
        with open(strategies_path, "r", encoding="utf-8") as f:
            strategies = yaml.safe_load(f) or {}

    return {"settings": settings, "strategies": strategies}


CONFIG = _load_config()
SCREENER_SETTINGS = CONFIG["settings"].get("screener", {})


# ──────────────────────────────────────────────
# 通用过滤函数
# ──────────────────────────────────────────────
def _get_stock_pool() -> pd.DataFrame:
    """
    获取股票池，应用基本过滤条件。
    排除：ST、*ST、次新股（上市不足N天）
    """
    from .data_fetcher import fetch_all_stock_list

    exclude_st = SCREENER_SETTINGS.get("exclude_st", True)
    exclude_new_days = SCREENER_SETTINGS.get("exclude_new_stock_days", 60)

    df = fetch_all_stock_list()
    if df.empty:
        logger.error("获取股票列表失败")
        return pd.DataFrame()

    # 排除 ST / *ST
    if exclude_st and "name" in df.columns:
        df = df[~df["name"].str.contains("ST|\\*ST", case=False, na=False)]

    # 排除停牌（成交量为0或最新价为0）
    if "volume" in df.columns:
        df = df[df["volume"] > 0]
    if "latest_price" in df.columns:
        df = df[df["latest_price"] > 0]

    # 排除科创板(688)和北交所(8开头) - 可根据需要调整
    market = SCREENER_SETTINGS.get("default_market", "all")
    if market == "sh":
        df = df[df["code"].str.startswith(("60", "68"))]
    elif market == "sz":
        df = df[df["code"].str.startswith(("00", "30"))]
    elif market == "cyb":
        df = df[df["code"].str.startswith("30")]
    elif market == "kcb":
        df = df[df["code"].str.startswith("68")]

    logger.info(f"股票池大小: {len(df)}")
    return df.reset_index(drop=True)


def _check_new_stock(stock_code: str, min_days: int = 60) -> bool:
    """检查是否为次新股（上市不足 min_days 天）"""
    from .data_fetcher import fetch_stock_daily
    try:
        df = fetch_stock_daily(stock_code, start_date="19900101", use_cache=True)
        if len(df) < min_days:
            return True
    except Exception:
        pass
    return False


# ──────────────────────────────────────────────
# 策略一：涨停回调整整选股
# ──────────────────────────────────────────────
def screen_limit_up_consolidation(params: dict = None) -> List[dict]:
    """
    涨停回调整整选股策略。

    条件：
    - T-N日涨停（涨幅>=9.9%）
    - T-N+1至T-1整理：振幅<阈值、量逐日萎缩、换手率<涨停日50%
    - T日未突破整理区间
    - 排除ST、*ST、次新

    参数：
        params: 策略参数字典，None 时使用配置文件中的参数

    返回：
        符合条件的股票列表 [{code, name, limit_up_date, score, ...}]
    """
    from .data_fetcher import fetch_stock_daily, fetch_all_stock_list
    from .indicators import calc_all_indicators

    strategy_cfg = CONFIG["strategies"].get("limit_up_consolidation", {})
    default_params = strategy_cfg.get("params", {})
    if params:
        default_params.update(params)

    lookback = default_params.get("lookback_days", 3)
    limit_pct = default_params.get("limit_up_pct", 9.9)
    max_amp = default_params.get("consolidate_amplitude", 5.0)
    vol_shrink = default_params.get("volume_shrink_ratio", 0.5)
    max_turnover_ratio = default_params.get("turnover_max_ratio", 0.5)
    min_days = default_params.get("min_consolidate_days", 2)
    max_days = default_params.get("max_consolidate_days", 10)

    results = []

    # 获取股票列表
    pool = _get_stock_pool()
    if pool.empty:
        return results

    logger.info(f"涨停回调策略开始扫描 {len(pool)} 只股票...")

    for _, row in pool.iterrows():
        code = row["code"]
        name = row.get("name", "")

        try:
            # 获取行情数据
            df = fetch_stock_daily(code, use_cache=True)
            if df is None or len(df) < max_days + lookback + 5:
                continue

            # 检查次新股
            if len(df) < SCREENER_SETTINGS.get("exclude_new_stock_days", 60):
                continue

            # 检查T-N日是否涨停
            limit_day_idx = len(df) - 1 - lookback
            if limit_day_idx < 0:
                continue

            limit_day = df.iloc[limit_day_idx]
            limit_pct_actual = limit_day.get("pct_change", 0)

            if pd.isna(limit_pct_actual) or limit_pct_actual < limit_pct:
                continue

            # 涨停日数据
            limit_volume = limit_day["volume"]
            limit_turnover = limit_day.get("turnover_rate", 0)

            # 检查整理期（涨停后到现在）
            consolidate_days = df.iloc[limit_day_idx + 1:]
            if len(consolidate_days) < min_days or len(consolidate_days) > max_days:
                continue

            # 整理期条件检查
            all_pass = True

            for _, cday in consolidate_days.iterrows():
                # 振幅 < 阈值
                amp = cday.get("amplitude", 0)
                if pd.notna(amp) and amp > max_amp:
                    all_pass = False
                    break

                # 成交量萎缩
                if limit_volume > 0 and cday["volume"] > limit_volume * (1 + (1 - vol_shrink)):
                    # 放宽条件：允许首日稍大
                    pass

                # 换手率 < 涨停日的 ratio
                if pd.notna(limit_turnover) and limit_turnover > 0:
                    day_turnover = cday.get("turnover_rate", 0)
                    if pd.notna(day_turnover) and day_turnover > limit_turnover / max_turnover_ratio:
                        all_pass = False
                        break

            if not all_pass:
                continue

            # 计算整理区间的最高价和最低价
            consolidation_high = consolidate_days["high"].max()
            consolidation_low = consolidate_days["low"].min()
            current_price = df["close"].iloc[-1]

            # T日未突破整理区间上沿
            if current_price > consolidation_high * 1.02:
                continue  # 已经突破了，不是好的介入点

            # 成交量趋势：整理期量应逐步萎缩
            if len(consolidate_days) >= 2:
                vol_trend = consolidate_days["volume"].values
                decreasing = sum(1 for i in range(1, len(vol_trend)) if vol_trend[i] < vol_trend[i-1])
                if decreasing < len(vol_trend) * 0.5:
                    continue  # 缩量不够明显

            # 计算评分
            score = _calc_limit_up_score(df, limit_day_idx, consolidate_days)

            results.append({
                "code": code,
                "name": name,
                "strategy": "涨停回调整理",
                "limit_up_date": str(limit_day.get("date", "")),
                "limit_up_pct": round(limit_pct_actual, 2),
                "consolidate_days": len(consolidate_days),
                "current_price": round(current_price, 2),
                "consolidation_range": f"{consolidation_low:.2f}-{consolidation_high:.2f}",
                "score": round(score, 1),
            })

        except Exception as e:
            logger.debug(f"扫描 {code} 出错: {e}")
            continue

    # 按评分排序
    results.sort(key=lambda x: x["score"], reverse=True)
    logger.info(f"涨停回调策略扫描完成，找到 {len(results)} 只股票")
    return results


def _calc_limit_up_score(df: pd.DataFrame, limit_idx: int, consolidate: pd.DataFrame) -> float:
    """计算涨停回调的综合评分"""
    score = 50  # 基础分

    # 涨停质量：涨停日封单越大越好（用成交额衡量）
    limit_turnover = df.iloc[limit_idx].get("turnover", 0)
    if limit_turnover > 1e8:  # 成交额超1亿
        score += 10

    # 整理天数：3-5天最佳
    days = len(consolidate)
    if 3 <= days <= 5:
        score += 15
    elif 2 <= days <= 7:
        score += 10

    # 缩量程度
    if len(consolidate) >= 2:
        vol_ratio = consolidate["volume"].iloc[-1] / df.iloc[limit_idx]["volume"]
        if vol_ratio < 0.3:
            score += 15
        elif vol_ratio < 0.5:
            score += 10

    # 价格位置：越接近整理区间上沿越好
    current = df["close"].iloc[-1]
    high = consolidate["high"].max()
    low = consolidate["low"].min()
    if high > low:
        position = (current - low) / (high - low)
        if 0.5 <= position <= 0.9:
            score += 10

    return min(100, score)


# ──────────────────────────────────────────────
# 策略二：底部放量突破
# ──────────────────────────────────────────────
def screen_bottom_breakout(params: dict = None) -> List[dict]:
    """
    底部放量突破选股策略。

    条件：
    - 股价在近120日低位（< 最低价 * 1.1）
    - 近5日均量 > 前20日均量 * 2
    - 收盘突破MA20
    - MACD金叉或即将金叉

    返回：
        符合条件的股票列表
    """
    from .data_fetcher import fetch_stock_daily
    from .indicators import calc_all_indicators, calc_macd
    from .divergence import check_macd_golden_cross, check_macd_near_golden_cross

    strategy_cfg = CONFIG["strategies"].get("bottom_breakout", {})
    default_params = strategy_cfg.get("params", {})
    if params:
        default_params.update(params)

    position_window = default_params.get("position_window", 120)
    position_threshold = default_params.get("position_threshold", 1.1)
    volume_ratio = default_params.get("volume_ratio", 2.0)
    breakout_ma = default_params.get("breakout_ma", 20)
    macd_condition = default_params.get("macd_condition", "golden_cross_or_near")

    results = []
    pool = _get_stock_pool()
    if pool.empty:
        return results

    logger.info(f"底部放量策略开始扫描 {len(pool)} 只股票...")

    for _, row in pool.iterrows():
        code = row["code"]
        name = row.get("name", "")

        try:
            df = fetch_stock_daily(code, use_cache=True)
            if df is None or len(df) < position_window + 10:
                continue

            if len(df) < SCREENER_SETTINGS.get("exclude_new_stock_days", 60):
                continue

            # 计算指标
            df = calc_all_indicators(df)

            current_price = df["close"].iloc[-1]

            # 条件1：股价在近N日低位
            recent_high = df.tail(position_window)["high"].max()
            recent_low = df.tail(position_window)["low"].min()

            if current_price > recent_low * position_threshold:
                continue  # 不在低位

            # 条件2：放量
            vol_5 = df.tail(5)["volume"].mean()
            vol_prev_20 = df.tail(25).head(20)["volume"].mean()

            if vol_prev_20 <= 0 or vol_5 < vol_prev_20 * volume_ratio:
                continue

            # 条件3：突破均线
            ma_col = f"ma{breakout_ma}"
            if ma_col not in df.columns:
                continue

            ma_value = df[ma_col].iloc[-1]
            prev_close = df["close"].iloc[-2] if len(df) >= 2 else current_price

            # 前一日收盘在均线下方，今日收盘在均线上方
            if not (prev_close < ma_value and current_price >= ma_value):
                # 或者今日收盘刚刚站上均线（在均线上方5%以内）
                if current_price < ma_value or current_price > ma_value * 1.05:
                    continue

            # 条件4：MACD 金叉或即将金叉
            macd_pass = False
            if macd_condition == "golden_cross":
                macd_pass = check_macd_golden_cross(df, lookback=5)
            elif macd_condition == "near":
                macd_pass = check_macd_near_golden_cross(df)
            else:  # golden_cross_or_near
                macd_pass = check_macd_golden_cross(df, lookback=5) or check_macd_near_golden_cross(df)

            if not macd_pass:
                continue

            # 计算评分
            score = _calc_breakout_score(df, vol_5, vol_prev_20, recent_low, current_price)

            results.append({
                "code": code,
                "name": name,
                "strategy": "底部放量突破",
                "current_price": round(current_price, 2),
                "position_pct": round((current_price - recent_low) / recent_low * 100, 1),
                "volume_ratio": round(vol_5 / vol_prev_20, 1),
                f"ma{breakout_ma}": round(ma_value, 2),
                "dif": round(df["dif"].iloc[-1], 4),
                "dea": round(df["dea"].iloc[-1], 4),
                "score": round(score, 1),
            })

        except Exception as e:
            logger.debug(f"扫描 {code} 出错: {e}")
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    logger.info(f"底部放量策略扫描完成，找到 {len(results)} 只股票")
    return results


def _calc_breakout_score(df: pd.DataFrame, vol_5: float, vol_prev: float,
                         recent_low: float, current: float) -> float:
    """计算底部突破的综合评分"""
    score = 50

    # 放量倍数
    vol_ratio = vol_5 / vol_prev if vol_prev > 0 else 1
    if vol_ratio > 3:
        score += 15
    elif vol_ratio > 2:
        score += 10

    # 低位程度
    position_pct = (current - recent_low) / recent_low * 100 if recent_low > 0 else 50
    if position_pct < 5:
        score += 15
    elif position_pct < 10:
        score += 10

    # MACD 状态
    if "dif" in df.columns and "dea" in df.columns:
        dif = df["dif"].iloc[-1]
        dea = df["dea"].iloc[-1]
        if dif > dea and dif > 0:
            score += 10
        elif dif > dea:
            score += 5

    # OBV 趋势
    if "obv" in df.columns and len(df) >= 20:
        obv_rising = df["obv"].iloc[-1] > df["obv"].iloc[-20]
        if obv_rising:
            score += 10

    return min(100, score)


# ──────────────────────────────────────────────
# 策略三：连续缩量回调
# ──────────────────────────────────────────────
def screen_vol_shrink_pullback(params: dict = None) -> List[dict]:
    """
    连续缩量回调选股策略。

    条件：
    - 近20日有涨幅>5%的阳线
    - 之后连续3日以上缩量回调
    - 回调不超过阳线涨幅的50%
    - 换手率递减

    返回：
        符合条件的股票列表
    """
    from .data_fetcher import fetch_stock_daily
    from .indicators import calc_all_indicators

    strategy_cfg = CONFIG["strategies"].get("vol_shrink_pullback", {})
    default_params = strategy_cfg.get("params", {})
    if params:
        default_params.update(params)

    surge_window = default_params.get("surge_window", 20)
    surge_min_pct = default_params.get("surge_min_pct", 5.0)
    min_shrink_days = default_params.get("min_shrink_days", 3)
    max_pullback_ratio = default_params.get("max_pullback_ratio", 0.5)
    turnover_decreasing = default_params.get("turnover_decreasing", True)

    results = []
    pool = _get_stock_pool()
    if pool.empty:
        return results

    logger.info(f"缩量回调策略开始扫描 {len(pool)} 只股票...")

    for _, row in pool.iterrows():
        code = row["code"]
        name = row.get("name", "")

        try:
            df = fetch_stock_daily(code, use_cache=True)
            if df is None or len(df) < surge_window + 5:
                continue

            if len(df) < SCREENER_SETTINGS.get("exclude_new_stock_days", 60):
                continue

            df = calc_all_indicators(df)

            # 寻找近N日的大阳线
            recent = df.tail(surge_window)
            if "pct_change" not in recent.columns:
                continue

            # 找涨幅最大的阳线
            surge_candidates = recent[recent["pct_change"] >= surge_min_pct]
            if surge_candidates.empty:
                # 也看收盘价 > 开盘价的阳线
                surge_candidates = recent[(recent["close"] > recent["open"]) &
                                           (recent["pct_change"] >= surge_min_pct)]
            if surge_candidates.empty:
                continue

            # 取最后一根大阳线
            surge_idx = surge_candidates.index[-1]
            surge_day = df.loc[surge_idx]
            surge_pct = surge_day["pct_change"]
            surge_close = surge_day["close"]

            # 大阳线之后的交易日
            after_surge = df.loc[surge_idx + 1:]
            if len(after_surge) < min_shrink_days:
                continue

            # 检查是否连续缩量回调
            pullback_days = 0
            is_valid = True
            prev_vol = surge_day["volume"]

            for i, (_, day) in enumerate(after_surge.iterrows()):
                # 缩量
                if day["volume"] >= prev_vol * 0.95:  # 允许5%的误差
                    # 如果第一天可以放宽
                    if i > 0:
                        is_valid = False
                        break

                # 回调幅度
                pullback_pct = (surge_close - day["close"]) / surge_close * 100
                if pullback_pct > surge_pct * max_pullback_ratio:
                    is_valid = False
                    break

                # 收盘价回调（下跌或微涨）
                if day["close"] > surge_close:
                    is_valid = False
                    break

                pullback_days += 1
                prev_vol = day["volume"]

            if not is_valid or pullback_days < min_shrink_days:
                continue

            # 换手率递减检查
            if turnover_decreasing and "turnover_rate" in after_surge.columns:
                turnover_values = after_surge.head(pullback_days)["turnover_rate"].values
                if len(turnover_values) >= 2:
                    decreasing_count = sum(1 for i in range(1, len(turnover_values))
                                          if turnover_values[i] < turnover_values[i-1])
                    if decreasing_count < len(turnover_values) * 0.5:
                        continue

            # 计算评分
            score = _calc_pullback_score(df, surge_idx, pullback_days, surge_pct)

            last_day = df.iloc[-1]
            results.append({
                "code": code,
                "name": name,
                "strategy": "连续缩量回调",
                "surge_date": str(surge_day.get("date", "")),
                "surge_pct": round(surge_pct, 2),
                "pullback_days": pullback_days,
                "current_price": round(last_day["close"], 2),
                "pullback_pct": round((surge_close - last_day["close"]) / surge_close * 100, 1),
                "score": round(score, 1),
            })

        except Exception as e:
            logger.debug(f"扫描 {code} 出错: {e}")
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    logger.info(f"缩量回调策略扫描完成，找到 {len(results)} 只股票")
    return results


def _calc_pullback_score(df: pd.DataFrame, surge_idx: int, pullback_days: int,
                         surge_pct: float) -> float:
    """计算缩量回调的综合评分"""
    score = 50

    # 阳线涨幅
    if surge_pct >= 8:
        score += 15
    elif surge_pct >= 5:
        score += 10

    # 回调天数：3-5天最佳
    if 3 <= pullback_days <= 5:
        score += 15
    elif pullback_days <= 7:
        score += 10

    # 缩量程度
    if surge_idx + pullback_days < len(df):
        last_vol = df.iloc[surge_idx + pullback_days]["volume"]
        surge_vol = df.iloc[surge_idx]["volume"]
        if surge_vol > 0:
            vol_ratio = last_vol / surge_vol
            if vol_ratio < 0.3:
                score += 15
            elif vol_ratio < 0.5:
                score += 10

    # 回调幅度：回调越少越好
    if surge_idx + pullback_days < len(df):
        surge_close = df.iloc[surge_idx]["close"]
        last_close = df.iloc[surge_idx + pullback_days]["close"]
        pullback = (surge_close - last_close) / surge_close * 100
        if pullback < surge_pct * 0.3:
            score += 10
        elif pullback < surge_pct * 0.5:
            score += 5

    return min(100, score)


# ──────────────────────────────────────────────
# 自定义策略引擎
# ──────────────────────────────────────────────
def run_custom_strategy(condition_expr: dict, stock_pool: pd.DataFrame = None) -> List[dict]:
    """
    自定义策略引擎：通过字典表达式定义条件组合。

    参数：
        condition_expr: 条件字典，格式如：
            {
                "name": "自定义策略",
                "conditions": [
                    {"field": "pct_change", "op": ">", "value": 5},
                    {"field": "volume_ratio", "op": ">", "value": 2},
                    {"field": "ma_alignment", "op": "==", "value": "bullish"},
                ],
                "logic": "all"  # all=全部满足 / any=满足任一
            }

    返回：
        符合条件的股票列表
    """
    from .data_fetcher import fetch_stock_daily
    from .indicators import calc_all_indicators, get_latest_indicators, check_ma_alignment

    if stock_pool is None:
        stock_pool = _get_stock_pool()

    results = []
    conditions = condition_expr.get("conditions", [])
    logic = condition_expr.get("logic", "all")
    strategy_name = condition_expr.get("name", "自定义策略")

    for _, row in stock_pool.iterrows():
        code = row["code"]
        name = row.get("name", "")

        try:
            df = fetch_stock_daily(code, use_cache=True)
            if df is None or len(df) < 60:
                continue

            df = calc_all_indicators(df)
            indicators = get_latest_indicators(df)
            indicators["ma_alignment"] = check_ma_alignment(df)

            # 检查条件
            match_count = 0
            for cond in conditions:
                field = cond["field"]
                op = cond["op"]
                value = cond["value"]

                actual = indicators.get(field)
                if actual is None:
                    continue

                matched = False
                if op == ">" and actual > value:
                    matched = True
                elif op == ">=" and actual >= value:
                    matched = True
                elif op == "<" and actual < value:
                    matched = True
                elif op == "<=" and actual <= value:
                    matched = True
                elif op == "==" and actual == value:
                    matched = True
                elif op == "!=" and actual != value:
                    matched = True

                if matched:
                    match_count += 1

            # 判断是否满足条件
            if logic == "all" and match_count == len(conditions):
                results.append({"code": code, "name": name, "strategy": strategy_name,
                               "current_price": round(indicators.get("close", 0), 2)})
            elif logic == "any" and match_count > 0:
                results.append({"code": code, "name": name, "strategy": strategy_name,
                               "current_price": round(indicators.get("close", 0), 2)})

        except Exception as e:
            logger.debug(f"扫描 {code} 出错: {e}")
            continue

    logger.info(f"自定义策略 '{strategy_name}' 扫描完成，找到 {len(results)} 只股票")
    return results


# ──────────────────────────────────────────────
# 策略调度
# ──────────────────────────────────────────────
STRATEGY_MAP = {
    "limit_up_consolidation": screen_limit_up_consolidation,
    "bottom_breakout": screen_bottom_breakout,
    "vol_shrink_pullback": screen_vol_shrink_pullback,
}


def run_strategy(strategy_name: str, params: dict = None) -> List[dict]:
    """
    按策略名运行对应的选股策略。

    参数：
        strategy_name: 策略名称
        params: 策略参数（可选）

    返回：
        选股结果列表
    """
    func = STRATEGY_MAP.get(strategy_name)
    if func is None:
        available = ", ".join(STRATEGY_MAP.keys())
        raise ValueError(f"未知策略: {strategy_name}。可用策略: {available}")

    if params:
        return func(params)
    return func()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== 涨停回调整整选股 ===")
    results = screen_limit_up_consolidation()
    for r in results[:10]:
        print(f"  {r['code']} {r['name']}: {r['strategy']} | 评分: {r['score']}")

    print("\n=== 底部放量突破 ===")
    results = screen_bottom_breakout()
    for r in results[:10]:
        print(f"  {r['code']} {r['name']}: {r['strategy']} | 评分: {r['score']}")

    print("\n=== 连续缩量回调 ===")
    results = screen_vol_shrink_pullback()
    for r in results[:10]:
        print(f"  {r['code']} {r['name']}: {r['strategy']} | 评分: {r['score']}")
