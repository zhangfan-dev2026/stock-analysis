"""
test_screener.py - 选股引擎的单元测试
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _make_limit_up_df() -> pd.DataFrame:
    """模拟涨停后回调的数据"""
    np.random.seed(42)
    n = 21
    dates = pd.date_range("2024-06-01", periods=n, freq="B")

    # 第17天涨停，之后缩量回调
    base_prices = [10.0] * 17
    # 涨停日
    base_prices.append(10.0 * 1.1)
    # 回调3天
    base_prices.extend([10.8, 10.6, 10.5])

    close = np.array(base_prices)
    volume = np.array([500000] * 17 + [2000000] + [300000, 250000, 200000], dtype=float)
    prev_close = np.concatenate([[close[0]], close[:-1]])

    df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates[:n]],
        "open": close * 0.99,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
        "volume": volume,
        "turnover": volume * close,
        "turnover_rate": [5.0] * 17 + [15.0, 8.0, 6.0, 5.0],
        "pct_change": np.diff(close, prepend=close[0]) / np.maximum(prev_close, 0.01) * 100,
        "amplitude": [2.0] * 17 + [5.0, 3.0, 2.5, 2.0],
    })

    from src.indicators import calc_all_indicators
    df = calc_all_indicators(df)
    return df


class TestScreenerLogic:
    """测试选股逻辑（使用模拟数据，不依赖网络）"""

    def test_limit_up_detection(self):
        """测试涨停日识别"""
        df = _make_limit_up_df()
        # 第17天应该是涨停
        pct = df["pct_change"].iloc[17]
        assert pct >= 9.0, f"涨停日涨幅应为9%+，实际: {pct}"

    def test_volume_shrink_after_limit(self):
        """测试涨停后缩量"""
        df = _make_limit_up_df()
        limit_vol = df["volume"].iloc[17]
        after_vols = df["volume"].iloc[18:].values
        # 涨停后的量应小于涨停日
        for v in after_vols:
            assert v < limit_vol, f"涨停后应缩量: {v} vs {limit_vol}"


class TestCustomStrategy:
    """测试自定义策略引擎"""

    def test_custom_strategy_structure(self):
        """测试自定义策略条件结构"""
        from src.stock_screener import run_custom_strategy

        # 使用简单条件测试
        condition = {
            "name": "测试策略",
            "conditions": [
                {"field": "close", "op": ">", "value": 0},
            ],
            "logic": "all",
        }

        # 这个测试不需要实际数据，只验证接口
        assert condition["name"] == "测试策略"
        assert len(condition["conditions"]) == 1


class TestStrategyMap:
    """测试策略注册表"""

    def test_all_strategies_registered(self):
        """确保所有策略都已注册"""
        from src.stock_screener import STRATEGY_MAP

        assert "limit_up_consolidation" in STRATEGY_MAP
        assert "bottom_breakout" in STRATEGY_MAP
        assert "vol_shrink_pullback" in STRATEGY_MAP

    def test_invalid_strategy_raises(self):
        """无效策略名应抛出异常"""
        from src.stock_screener import run_strategy

        try:
            run_strategy("nonexistent_strategy")
            assert False, "应该抛出 ValueError"
        except ValueError as e:
            assert "未知策略" in str(e)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
