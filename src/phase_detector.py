"""
phase_detector.py - 阶段判定引擎

采用多因子综合评分机制，判断股票当前所处的阶段：
- 吸筹（Accumulation）
- 拉升（Markup）
- 洗盘（Shakeout）
- 出货（Distribution）

每个阶段对应一组特征条件及权重，计算相似度得分（0-100）。
"""

import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


@dataclass
class PhaseResult:
    """阶段判定结果"""
    top_phase: str        # 最可能的阶段
    top_score: float      # 最高得分
    second_phase: str     # 第二可能的阶段
    second_score: float   # 第二得分
    all_scores: dict      # 所有阶段得分
    confidence: float     # 置信度
    reasons: list         # 判定依据

    def to_dict(self) -> dict:
        return asdict(self)


# ──────────────────────────────────────────────
# 加载策略配置中的权重
# ──────────────────────────────────────────────
def _load_phase_weights() -> dict:
    """从 strategies.yaml 加载阶段判定权重"""
    config_path = Path(__file__).resolve().parent.parent / "config" / "strategies.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            if cfg and "phase_detection" in cfg:
                return cfg["phase_detection"]
    # 默认权重
    return {}


PHASE_WEIGHTS = _load_phase_weights()


# ──────────────────────────────────────────────
# 特征评分函数（每个返回 0-100 的分值）
# ──────────────────────────────────────────────

def _score_low_range(df: pd.DataFrame) -> float:
    """
    评估是否处于低位横盘状态。
    条件：当前价在近120日价格的低位区间（<30%分位），且近20日振幅较小。
    """
    if len(df) < 120:
        return 50  # 数据不足时给中间值

    recent_120 = df.tail(120)
    current_price = df["close"].iloc[-1]

    # 价格在120日中的分位数
    price_percentile = (recent_120["close"] < current_price).sum() / len(recent_120) * 100

    # 近20日振幅
    recent_20 = df.tail(20)
    if "amplitude" in recent_20.columns:
        avg_amplitude = recent_20["amplitude"].mean()
    else:
        avg_amplitude = ((recent_20["high"] - recent_20["low"]) / recent_20["close"].shift(1) * 100).mean()

    # 评分：低位 + 窄幅整理
    low_score = max(0, 100 - price_percentile * 2)  # 越低分越高
    narrow_score = max(0, 100 - avg_amplitude * 20)  # 振幅越小分越高

    return (low_score * 0.6 + narrow_score * 0.4)


def _score_volume_gentle_increase(df: pd.DataFrame) -> float:
    """
    评估成交量是否温和放大。
    条件：近10日均量 > 前20日均量，但增幅不超过3倍。
    """
    if len(df) < 30:
        return 50

    vol_10 = df.tail(10)["volume"].mean()
    vol_prev_20 = df.tail(30).head(20)["volume"].mean()

    if vol_prev_20 <= 0:
        return 50

    ratio = vol_10 / vol_prev_20

    # 温和放大：1.2 ~ 3.0 倍为最佳区间
    if 1.2 <= ratio <= 3.0:
        return 80 + (3.0 - abs(ratio - 2.0)) * 10
    elif ratio < 1.2:
        return max(0, ratio / 1.2 * 60)
    else:
        return max(20, 100 - (ratio - 3.0) * 20)


def _score_obv_rise(df: pd.DataFrame) -> float:
    """评估 OBV 是否呈上升趋势"""
    if len(df) < 20 or "obv" not in df.columns:
        return 50

    obv_recent = df.tail(20)["obv"]
    obv_start = obv_recent.iloc[0]
    obv_end = obv_recent.iloc[-1]

    if obv_start == 0:
        return 50

    change_pct = (obv_end - obv_start) / (abs(obv_start) + 1) * 100

    if change_pct > 0:
        return min(100, 50 + change_pct * 2)
    else:
        return max(0, 50 + change_pct * 2)


def _score_turnover_moderate(df: pd.DataFrame) -> float:
    """评估换手率是否适中（不过高不过低）"""
    if "turnover_rate" not in df.columns or df["turnover_rate"].isna().all():
        return 50

    recent_turnover = df.tail(10)["turnover_rate"].mean()

    # 适中换手率：2%-8%
    if 2 <= recent_turnover <= 8:
        return 80
    elif 1 <= recent_turnover < 2 or 8 < recent_turnover <= 15:
        return 60
    elif recent_turnover < 1:
        return max(20, recent_turnover * 30)
    else:
        return max(20, 100 - recent_turnover * 3)


def _score_chip_concentrate(chip_concentration: float) -> float:
    """评估筹码是否集中"""
    # chip_concentration: 0-100, 越高越集中
    return min(100, max(0, chip_concentration))


def _score_macd_bottom_divergence_golden_cross(divergence_info: dict) -> float:
    """评估是否有 MACD 底背离后金叉"""
    score = 0

    # 底背离
    if divergence_info.get("has_bottom_divergence", False):
        score += 60

    # 金叉或即将金叉
    if divergence_info.get("macd_golden_cross", False):
        score += 40
    elif divergence_info.get("macd_near_golden_cross", False):
        score += 25

    return min(100, score)


def _score_ma_neutral(df: pd.DataFrame) -> float:
    """评估均线是否走平（中性排列）"""
    from .indicators import check_ma_alignment
    alignment = check_ma_alignment(df)

    if alignment == "neutral":
        return 80
    elif alignment == "bearish":
        return 50
    else:  # bullish - 可能已经过了吸筹阶段
        return 30


def _score_ma_bullish(df: pd.DataFrame) -> float:
    """评估均线是否多头排列"""
    from .indicators import check_ma_alignment
    alignment = check_ma_alignment(df)

    if alignment == "bullish":
        return 95
    elif alignment == "neutral":
        return 40
    else:
        return 10


def _score_volume_steady(df: pd.DataFrame) -> float:
    """评估成交量是否稳步放大"""
    if len(df) < 20:
        return 50

    # 检查近20日成交量是否呈递增趋势
    vol_recent = df.tail(20)["volume"].values

    # 简单线性回归斜率
    x = np.arange(len(vol_recent))
    if np.std(vol_recent) == 0:
        return 50

    slope = np.polyfit(x, vol_recent, 1)[0]
    avg_vol = np.mean(vol_recent)

    if avg_vol <= 0:
        return 50

    # 归一化斜率
    normalized_slope = slope / avg_vol * 100

    if normalized_slope > 0:
        return min(100, 50 + normalized_slope * 30)
    else:
        return max(0, 50 + normalized_slope * 30)


def _score_macd_above_zero(df: pd.DataFrame) -> float:
    """评估 MACD 是否在零轴之上运行"""
    if "dif" not in df.columns or "dea" not in df.columns:
        return 50

    last = df.iloc[-1]
    dif = last["dif"]
    dea = last["dea"]

    if dif > 0 and dea > 0:
        # 零轴上方，且 DIF > DEA（多头）
        if dif > dea:
            return 95
        else:
            return 70
    elif dif > 0 or dea > 0:
        return 50
    else:
        return 10


def _score_turnover_active(df: pd.DataFrame) -> float:
    """评估换手率是否活跃但不极端"""
    if "turnover_rate" not in df.columns or df["turnover_rate"].isna().all():
        return 50

    recent = df.tail(10)["turnover_rate"].mean()

    # 活跃但不极端：3%-12%
    if 3 <= recent <= 12:
        return 90
    elif 1 <= recent < 3 or 12 < recent <= 20:
        return 60
    elif recent > 20:
        return max(10, 100 - recent * 3)  # 极端换手率扣分
    else:
        return max(20, recent * 20)


def _score_chip_rise(chip_summary: dict) -> float:
    """评估筹码峰是否上移"""
    current_vs_peak = chip_summary.get("current_vs_peak", 0)
    profit_ratio = chip_summary.get("profit_ratio", 50)

    # 当前价在筹码峰值附近或上方，且获利盘较多
    if current_vs_peak >= -5:
        return min(100, 60 + profit_ratio * 0.4)
    else:
        return max(0, 60 + current_vs_peak * 2)


def _score_price_strength(df: pd.DataFrame) -> float:
    """评估价格强势程度"""
    if len(df) < 20:
        return 50

    recent = df.tail(20)
    up_days = (recent["close"] > recent["open"]).sum()
    total_days = len(recent)

    # 阳线占比
    up_ratio = up_days / total_days

    # 近20日涨幅
    pct_20 = (df["close"].iloc[-1] / df["close"].iloc[-20] - 1) * 100 if len(df) >= 20 else 0

    score = up_ratio * 50 + min(50, max(-50, pct_20 * 2.5))
    return min(100, max(0, score))


def _score_momentum(df: pd.DataFrame) -> float:
    """评估上升动量"""
    if len(df) < 10 or "macd_hist" not in df.columns:
        return 50

    recent_hist = df.tail(10)["macd_hist"]
    # MACD 柱连续为正且递增
    positive_count = (recent_hist > 0).sum()
    increasing = (recent_hist.diff() > 0).sum()

    score = positive_count / 10 * 50 + increasing / 9 * 50
    return min(100, score)


def _score_volume_shrink(df: pd.DataFrame) -> float:
    """评估是否缩量"""
    if len(df) < 20:
        return 50

    recent_5 = df.tail(5)["volume"].mean()
    prev_15 = df.tail(20).head(15)["volume"].mean()

    if prev_15 <= 0:
        return 50

    ratio = recent_5 / prev_15

    # 明显缩量：ratio < 0.6
    if ratio < 0.4:
        return 95
    elif ratio < 0.6:
        return 80
    elif ratio < 0.8:
        return 60
    else:
        return max(0, 100 - ratio * 50)


def _score_turnover_drop(df: pd.DataFrame) -> float:
    """评估换手率是否骤降"""
    if "turnover_rate" not in df.columns or df["turnover_rate"].isna().all():
        return 50

    recent_5 = df.tail(5)["turnover_rate"].mean()
    prev_15 = df.tail(20).head(15)["turnover_rate"].mean()

    if prev_15 <= 0:
        return 50

    ratio = recent_5 / prev_15

    if ratio < 0.5:
        return 95
    elif ratio < 0.7:
        return 75
    elif ratio < 0.9:
        return 55
    else:
        return max(10, 100 - ratio * 50)


def _score_macd_no_death_cross(df: pd.DataFrame) -> float:
    """评估 MACD 是否未死叉或快速金叉"""
    from .divergence import check_macd_death_cross, check_macd_golden_cross

    has_death = check_macd_death_cross(df, lookback=10)
    has_golden = check_macd_golden_cross(df, lookback=5)

    if has_golden:
        return 90  # 快速金叉，强洗盘信号
    elif not has_death:
        return 75  # 未死叉
    else:
        return 30  # 死叉了


def _score_obv_stable(df: pd.DataFrame) -> float:
    """评估 OBV 是否稳定（未明显下降）"""
    if "obv" not in df.columns or len(df) < 20:
        return 50

    obv_5 = df.tail(5)["obv"].mean()
    obv_prev = df.tail(20).head(15)["obv"].mean()

    if obv_prev == 0:
        return 50

    change = (obv_5 - obv_prev) / (abs(obv_prev) + 1) * 100

    if change >= 0:
        return min(100, 70 + change)
    elif change > -10:
        return max(40, 70 + change * 3)
    else:
        return max(0, 40 + change)


def _score_chip_stable(chip_summary: dict) -> float:
    """评估筹码是否集中稳定"""
    concentration = chip_summary.get("chip_concentration", 50)
    if concentration > 60:
        return 85
    elif concentration > 40:
        return 65
    else:
        return 40


def _score_price_support(df: pd.DataFrame) -> float:
    """评估价格是否有支撑（回调到重要均线附近获得支撑）"""
    if len(df) < 60:
        return 50

    current = df["close"].iloc[-1]
    ma20 = df["ma20"].iloc[-1] if "ma20" in df.columns else current
    ma60 = df["ma60"].iloc[-1] if "ma60" in df.columns else current

    # 价格在 MA20 附近（上下5%以内）
    dist_ma20 = abs(current - ma20) / ma20 * 100
    dist_ma60 = abs(current - ma60) / ma60 * 100

    if dist_ma20 < 3:
        return 85
    elif dist_ma20 < 5:
        return 70
    elif dist_ma60 < 5:
        return 65
    else:
        return 40


def _score_high_volume_stagnant(df: pd.DataFrame) -> float:
    """评估是否高位放量滞涨"""
    if len(df) < 60:
        return 30

    recent_10 = df.tail(10)
    current = df["close"].iloc[-1]

    # 是否高位
    high_120 = df.tail(120)["high"].max()
    is_high = current > high_120 * 0.9  # 在近120日高位的90%以上

    # 是否放量
    vol_10 = recent_10["volume"].mean()
    vol_prev = df.tail(30).head(20)["volume"].mean()
    vol_increase = vol_10 / vol_prev if vol_prev > 0 else 1

    # 是否滞涨
    pct_10 = (df["close"].iloc[-1] / df["close"].iloc[-10] - 1) * 100 if len(df) >= 10 else 0
    stagnant = abs(pct_10) < 5  # 10日涨幅不到5%

    score = 0
    if is_high:
        score += 40
    if vol_increase > 1.5:
        score += 30
    if stagnant:
        score += 30

    return min(100, score)


def _score_turnover_extreme(df: pd.DataFrame) -> float:
    """评估换手率是否异常大"""
    if "turnover_rate" not in df.columns or df["turnover_rate"].isna().all():
        return 30

    recent = df.tail(5)["turnover_rate"].mean()
    avg_turnover = df.tail(60)["turnover_rate"].mean() if len(df) >= 60 else recent

    if avg_turnover <= 0:
        return 30

    ratio = recent / avg_turnover

    if ratio > 3:
        return 95
    elif ratio > 2:
        return 75
    elif ratio > 1.5:
        return 55
    else:
        return 30


def _score_macd_top_divergence(divergence_info: dict) -> float:
    """评估是否有 MACD 顶背离"""
    score = 0
    if divergence_info.get("has_top_divergence", False):
        score += 70
    if divergence_info.get("macd_death_cross", False):
        score += 30
    return min(100, score)


def _score_obv_divergence(df: pd.DataFrame) -> float:
    """评估 OBV 是否与价格背离（价格涨但OBV不涨）"""
    if "obv" not in df.columns or len(df) < 30:
        return 30

    price_change = (df["close"].iloc[-1] / df["close"].iloc[-30] - 1) * 100 if len(df) >= 30 else 0
    obv_change = (df["obv"].iloc[-1] / (abs(df["obv"].iloc[-30]) + 1) - 1) * 100

    # 价格涨但 OBV 不涨 = 顶背离
    if price_change > 5 and obv_change < 0:
        return 90
    elif price_change > 3 and obv_change < price_change:
        return 65
    else:
        return 20


def _score_chip_disperse(chip_summary: dict) -> float:
    """评估筹码是否分散"""
    concentration = chip_summary.get("chip_concentration", 50)
    # 筹码越分散，出货可能越大
    return max(0, 100 - concentration)


def _score_large_order_outflow(fund_summary: dict) -> float:
    """评估大单是否净流出"""
    direction = fund_summary.get("main_force_direction", "")
    if "净流出" in direction or "卖出" in direction:
        return 90
    elif "平衡" in direction or "观望" in direction:
        return 45
    else:
        return 15


# ──────────────────────────────────────────────
# 主判定函数
# ──────────────────────────────────────────────
def detect_phase(df: pd.DataFrame, chip_summary: dict = None,
                 divergence_info: dict = None, fund_summary: dict = None,
                 custom_weights: dict = None) -> PhaseResult:
    """
    综合判定股票当前所处阶段。

    参数：
        df: 含所有技术指标的 DataFrame
        chip_summary: 筹码分析摘要
        divergence_info: 背离检测摘要
        fund_summary: 资金流向摘要
        custom_weights: 自定义权重（覆盖配置文件中的权重）

    返回：
        PhaseResult
    """
    # 准备辅助数据
    if chip_summary is None:
        from .chip_analysis import get_chip_summary
        chip_summary = get_chip_summary(df)

    if divergence_info is None:
        from .divergence import get_divergence_summary
        divergence_info = get_divergence_summary(df)

    if fund_summary is None:
        from .fund_flow import get_fund_flow_summary
        fund_summary = get_fund_flow_summary(df)

    # 加载权重
    weights = custom_weights or {}
    if not weights:
        weights = PHASE_WEIGHTS

    # ─── 计算各阶段各特征的得分 ───

    # 吸筹阶段评分
    acc_weights = weights.get("accumulation", {
        "low_range": 15, "volume_gentle": 12, "obv_rise": 13,
        "turnover_moderate": 10, "chip_concentrate": 15,
        "macd_bottom_divergence": 20, "ma_neutral": 15
    })
    acc_features = {
        "low_range": (_score_low_range(df), acc_weights.get("low_range", 15)),
        "volume_gentle": (_score_volume_gentle_increase(df), acc_weights.get("volume_gentle", 12)),
        "obv_rise": (_score_obv_rise(df), acc_weights.get("obv_rise", 13)),
        "turnover_moderate": (_score_turnover_moderate(df), acc_weights.get("turnover_moderate", 10)),
        "chip_concentrate": (_score_chip_concentrate(chip_summary.get("chip_concentration", 50)),
                            acc_weights.get("chip_concentrate", 15)),
        "macd_bottom_divergence": (_score_macd_bottom_divergence_golden_cross(divergence_info),
                                   acc_weights.get("macd_bottom_divergence", 20)),
        "ma_neutral": (_score_ma_neutral(df), acc_weights.get("ma_neutral", 15)),
    }

    # 拉升阶段评分
    mkp_weights = weights.get("markup", {
        "ma_bullish": 20, "volume_steady": 15, "macd_above_zero": 15,
        "turnover_active": 12, "chip_rise": 13, "price_strength": 15, "momentum": 10
    })
    mkp_features = {
        "ma_bullish": (_score_ma_bullish(df), mkp_weights.get("ma_bullish", 20)),
        "volume_steady": (_score_volume_steady(df), mkp_weights.get("volume_steady", 15)),
        "macd_above_zero": (_score_macd_above_zero(df), mkp_weights.get("macd_above_zero", 15)),
        "turnover_active": (_score_turnover_active(df), mkp_weights.get("turnover_active", 12)),
        "chip_rise": (_score_chip_rise(chip_summary), mkp_weights.get("chip_rise", 13)),
        "price_strength": (_score_price_strength(df), mkp_weights.get("price_strength", 15)),
        "momentum": (_score_momentum(df), mkp_weights.get("momentum", 10)),
    }

    # 洗盘阶段评分
    shk_weights = weights.get("shakeout", {
        "volume_shrink": 20, "turnover_drop": 18, "macd_no_death": 17,
        "obv_stable": 15, "chip_stable": 15, "price_support": 15
    })
    shk_features = {
        "volume_shrink": (_score_volume_shrink(df), shk_weights.get("volume_shrink", 20)),
        "turnover_drop": (_score_turnover_drop(df), shk_weights.get("turnover_drop", 18)),
        "macd_no_death": (_score_macd_no_death_cross(df), shk_weights.get("macd_no_death", 17)),
        "obv_stable": (_score_obv_stable(df), shk_weights.get("obv_stable", 15)),
        "chip_stable": (_score_chip_stable(chip_summary), shk_weights.get("chip_stable", 15)),
        "price_support": (_score_price_support(df), shk_weights.get("price_support", 15)),
    }

    # 出货阶段评分
    dst_weights = weights.get("distribution", {
        "high_volume_stagnant": 20, "turnover_extreme": 15,
        "macd_top_divergence": 20, "obv_divergence": 15,
        "chip_disperse": 15, "large_order_outflow": 15
    })
    dst_features = {
        "high_volume_stagnant": (_score_high_volume_stagnant(df), dst_weights.get("high_volume_stagnant", 20)),
        "turnover_extreme": (_score_turnover_extreme(df), dst_weights.get("turnover_extreme", 15)),
        "macd_top_divergence": (_score_macd_top_divergence(divergence_info),
                                dst_weights.get("macd_top_divergence", 20)),
        "obv_divergence": (_score_obv_divergence(df), dst_weights.get("obv_divergence", 15)),
        "chip_disperse": (_score_chip_disperse(chip_summary), dst_weights.get("chip_disperse", 15)),
        "large_order_outflow": (_score_large_order_outflow(fund_summary),
                                dst_weights.get("large_order_outflow", 15)),
    }

    # ─── 计算加权总分 ───
    def calc_weighted_score(features: dict) -> float:
        total_weight = sum(w for _, w in features.values())
        if total_weight == 0:
            return 0
        weighted_sum = sum(score * weight for score, weight in features.values())
        return weighted_sum / total_weight

    scores = {
        "吸筹": calc_weighted_score(acc_features),
        "拉升": calc_weighted_score(mkp_features),
        "洗盘": calc_weighted_score(shk_features),
        "出货": calc_weighted_score(dst_features),
    }

    # 排序
    sorted_phases = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_phase, top_score = sorted_phases[0]
    second_phase, second_score = sorted_phases[1]

    # 置信度：最高分与第二名的差距越大，置信度越高
    gap = top_score - second_score
    confidence = min(100, top_score * 0.6 + gap * 2)

    # 生成判定依据
    reasons = _generate_reasons(top_phase, {
        "吸筹": acc_features, "拉升": mkp_features,
        "洗盘": shk_features, "出货": dst_features
    })

    return PhaseResult(
        top_phase=top_phase,
        top_score=round(top_score, 1),
        second_phase=second_phase,
        second_score=round(second_score, 1),
        all_scores={k: round(v, 1) for k, v in scores.items()},
        confidence=round(confidence, 1),
        reasons=reasons,
    )


def _generate_reasons(top_phase: str, all_features: dict) -> list:
    """根据各特征得分生成可读的判定依据"""
    reasons = []
    features = all_features.get(top_phase, {})

    # 找出得分最高的前3个特征
    sorted_features = sorted(features.items(), key=lambda x: x[1][0], reverse=True)

    feature_names = {
        "low_range": "低位横盘", "volume_gentle": "量能温和放大", "obv_rise": "OBV上升",
        "turnover_moderate": "换手率适中", "chip_concentrate": "筹码集中",
        "macd_bottom_divergence": "MACD底背离后金叉", "ma_neutral": "均线走平",
        "ma_bullish": "均线多头排列", "volume_steady": "量能稳步放大",
        "macd_above_zero": "MACD零轴上方", "turnover_active": "换手活跃",
        "chip_rise": "筹码峰上移", "price_strength": "价格强势", "momentum": "上升动量",
        "volume_shrink": "缩量回调", "turnover_drop": "换手骤降",
        "macd_no_death": "MACD未死叉/快速金叉", "obv_stable": "OBV稳定",
        "chip_stable": "筹码集中稳定", "price_support": "价格有支撑",
        "high_volume_stagnant": "高位放量滞涨", "turnover_extreme": "换手异常大",
        "macd_top_divergence": "MACD顶背离", "obv_divergence": "OBV与价格背离",
        "chip_disperse": "筹码分散", "large_order_outflow": "大单净流出",
    }

    for key, (score, weight) in sorted_features[:3]:
        name = feature_names.get(key, key)
        level = "强" if score >= 70 else "中" if score >= 40 else "弱"
        reasons.append(f"{name}（{level}信号，得分{score:.0f}）")

    return reasons


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_fetcher import fetch_stock_daily
    from indicators import calc_all_indicators

    df = fetch_stock_daily("000001", start_date="20230101")
    if not df.empty:
        df = calc_all_indicators(df)
        result = detect_phase(df)
        print(f"判定结果: {result.top_phase}（置信度: {result.confidence}%）")
        print(f"所有得分: {result.all_scores}")
        print(f"判定依据:")
        for r in result.reasons:
            print(f"  - {r}")
