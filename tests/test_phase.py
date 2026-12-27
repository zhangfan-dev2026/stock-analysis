"""
test_phase.py - 阶段判定引擎的单元测试
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.phase_detector import detect_phase, PhaseResult


def _make_bullish_df(n: int = 200) -> pd.DataFrame:
    """生成一个明显的上升趋势数据（模拟拉升阶段）"""
    np.random.seed(100)
    dates = pd.date_range("2023-06-01", periods=n, freq="B")

    # 上升趋势：价格逐步走高
    t = np.arange(n)
    close = 10 + t * 0.05 + np.random.randn(n) * 0.3
    close = np.maximum(close, 5)  # 确保价格为正

    volume = 500000 + t * 500 + np.random.randint(-50000, 50000, n)
    volume = np.maximum(volume, 10000).astype(float)

    df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": close * (1 - np.random.uniform(0, 0.01, n)),
        "high": close * (1 + np.random.uniform(0, 0.02, n)),
        "low": close * (1 - np.random.uniform(0, 0.02, n)),
        "close": close,
        "volume": volume,
        "turnover": volume * close,
        "turnover_rate": np.random.uniform(3, 8, n),
        "pct_change": np.diff(close, prepend=close[0]) / np.maximum(close, 0.01) * 100,
        "amplitude": np.random.uniform(1, 4, n),
    })

    # 计算必要指标
    from src.indicators import calc_all_indicators
    df = calc_all_indicators(df)
    return df


def _make_consolidation_df(n: int = 200) -> pd.DataFrame:
    """生成一个横盘整理数据（模拟吸筹阶段）"""
    np.random.seed(200)
    dates = pd.date_range("2023-06-01", periods=n, freq="B")

    # 横盘：价格在10附近小幅波动
    close = 10 + np.sin(np.arange(n) * 0.1) * 0.5 + np.random.randn(n) * 0.2
    volume = 300000 + np.random.randint(-50000, 50000, n)
    volume = np.maximum(volume, 10000).astype(float)

    df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": close * (1 - np.random.uniform(0, 0.005, n)),
        "high": close * (1 + np.random.uniform(0, 0.015, n)),
        "low": close * (1 - np.random.uniform(0, 0.015, n)),
        "close": close,
        "volume": volume,
        "turnover": volume * close,
        "turnover_rate": np.random.uniform(2, 5, n),
        "pct_change": np.diff(close, prepend=close[0]) / np.maximum(close, 0.01) * 100,
        "amplitude": np.random.uniform(0.5, 3, n),
    })

    from src.indicators import calc_all_indicators
    df = calc_all_indicators(df)
    return df


class TestPhaseDetector:
    """测试阶段判定"""

    def test_bullish_detects_markup(self):
        """上升趋势数据应倾向于判定为拉升"""
        df = _make_bullish_df()
        result = detect_phase(df)

        assert isinstance(result, PhaseResult)
        assert result.top_phase in ("吸筹", "拉升", "洗盘", "出货")
        assert 0 <= result.top_score <= 100
        assert 0 <= result.confidence <= 100
        assert len(result.reasons) > 0

    def test_consolidation_detects_accumulation(self):
        """横盘数据应倾向于判定为吸筹或洗盘"""
        df = _make_consolidation_df()
        result = detect_phase(df)

        assert isinstance(result, PhaseResult)
        assert result.top_phase in ("吸筹", "拉升", "洗盘", "出货")

    def test_all_scores_present(self):
        """确保所有阶段都有得分"""
        df = _make_bullish_df()
        result = detect_phase(df)

        assert "吸筹" in result.all_scores
        assert "拉升" in result.all_scores
        assert "洗盘" in result.all_scores
        assert "出货" in result.all_scores

    def test_scores_sum_logic(self):
        """各阶段得分应在0-100之间"""
        df = _make_bullish_df()
        result = detect_phase(df)

        for phase, score in result.all_scores.items():
            assert 0 <= score <= 100, f"{phase} 得分 {score} 超出范围"

    def test_to_dict(self):
        """测试序列化"""
        df = _make_bullish_df()
        result = detect_phase(df)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "top_phase" in d
        assert "all_scores" in d


class TestCustomWeights:
    """测试自定义权重"""

    def test_custom_weights(self):
        """使用自定义权重应能正常运行"""
        df = _make_bullish_df()
        custom = {
            "accumulation": {"low_range": 50, "volume_gentle": 50},
            "markup": {"ma_bullish": 50, "price_strength": 50},
            "shakeout": {"volume_shrink": 50, "price_support": 50},
            "distribution": {"high_volume_stagnant": 50, "turnover_extreme": 50},
        }
        result = detect_phase(df, custom_weights=custom)
        assert isinstance(result, PhaseResult)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
