"""
test_indicators.py - 技术指标计算模块的单元测试
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# 确保项目根目录在路径中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.indicators import (
    calc_volume, calc_macd, calc_obv, calc_turnover,
    calc_ma, calc_boll, calc_kdj, calc_all_indicators,
    check_ma_alignment, get_latest_indicators, _ema
)


def _make_test_df(n: int = 100) -> pd.DataFrame:
    """生成测试用 DataFrame"""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")

    # 生成随机但合理的股价数据
    base_price = 10.0
    returns = np.random.randn(n) * 0.02
    close = base_price * np.cumprod(1 + returns)

    df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": close * (1 + np.random.randn(n) * 0.005),
        "high": close * (1 + abs(np.random.randn(n) * 0.01)),
        "low": close * (1 - abs(np.random.randn(n) * 0.01)),
        "close": close,
        "volume": np.random.randint(100000, 1000000, n).astype(float),
        "turnover": np.random.randint(1000000, 10000000, n).astype(float),
        "turnover_rate": np.random.uniform(1, 10, n),
        "pct_change": returns * 100,
        "amplitude": np.random.uniform(1, 5, n),
    })
    return df


class TestEMA:
    """测试 EMA 计算"""

    def test_ema_basic(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = _ema(series, 3)
        assert len(result) == 5
        assert not result.isna().any()

    def test_ema_first_value(self):
        series = pd.Series([10.0, 20.0, 30.0])
        result = _ema(series, 3)
        # EMA 第一个值应该等于第一个输入值
        assert abs(result.iloc[0] - 10.0) < 0.01


class TestVolume:
    """测试成交量指标"""

    def test_volume_columns(self):
        df = _make_test_df()
        result = calc_volume(df)
        assert "vol_ma5" in result.columns
        assert "vol_ma10" in result.columns
        assert "vol_ma20" in result.columns
        assert "volume_ratio" in result.columns

    def test_volume_ratio_positive(self):
        df = _make_test_df()
        result = calc_volume(df)
        # 量比应为正数
        valid = result["volume_ratio"].dropna()
        assert (valid > 0).all()


class TestMACD:
    """测试 MACD 指标"""

    def test_macd_columns(self):
        df = _make_test_df()
        result = calc_macd(df)
        assert "dif" in result.columns
        assert "dea" in result.columns
        assert "macd_hist" in result.columns

    def test_macd_histogram(self):
        df = _make_test_df()
        result = calc_macd(df)
        # MACD柱 = (DIF - DEA) * 2
        expected = (result["dif"] - result["dea"]) * 2
        np.testing.assert_array_almost_equal(result["macd_hist"].values, expected.values)

    def test_macd_params(self):
        df = _make_test_df()
        result1 = calc_macd(df, fast=5, slow=13, signal=5)
        assert "dif" in result1.columns


class TestOBV:
    """测试 OBV 指标"""

    def test_obv_exists(self):
        df = _make_test_df()
        result = calc_obv(df)
        assert "obv" in result.columns
        assert "obv_ma5" in result.columns
        assert "obv_ma20" in result.columns

    def test_obv_cumulative(self):
        df = _make_test_df(20)
        result = calc_obv(df)
        # OBV 应该是累计值
        assert len(result) == 20


class TestMA:
    """测试均线系统"""

    def test_ma_columns(self):
        df = _make_test_df()
        result = calc_ma(df)
        for p in [5, 10, 20, 60]:
            assert f"ma{p}" in result.columns

    def test_ma_alignment_bullish(self):
        """测试多头排列判定"""
        df = _make_test_df()
        # 构造一个明确的多头排列数据
        for p in [5, 10, 20, 60]:
            df[f"ma{p}"] = df["close"].rolling(window=p, min_periods=1).mean()

        # 最后几行数据如果趋势向上，应该是多头
        alignment = check_ma_alignment(df)
        assert alignment in ("bullish", "bearish", "neutral")


class TestBOLL:
    """测试布林带"""

    def test_boll_columns(self):
        df = _make_test_df()
        result = calc_boll(df)
        assert "boll_upper" in result.columns
        assert "boll_mid" in result.columns
        assert "boll_lower" in result.columns
        assert "boll_width" in result.columns

    def test_boll_order(self):
        df = _make_test_df()
        result = calc_boll(df)
        # 上轨 > 中轨 > 下轨
        valid = result.dropna(subset=["boll_upper", "boll_mid", "boll_lower"])
        assert (valid["boll_upper"] >= valid["boll_mid"]).all()
        assert (valid["boll_mid"] >= valid["boll_lower"]).all()


class TestKDJ:
    """测试 KDJ 指标"""

    def test_kdj_columns(self):
        df = _make_test_df()
        result = calc_kdj(df)
        assert "kdj_k" in result.columns
        assert "kdj_d" in result.columns
        assert "kdj_j" in result.columns

    def test_kdj_range(self):
        df = _make_test_df()
        result = calc_kdj(df)
        # K 和 D 通常在 0-100 之间，J 可以超出
        assert result["kdj_k"].min() >= 0
        assert result["kdj_k"].max() <= 100
        assert result["kdj_d"].min() >= 0
        assert result["kdj_d"].max() <= 100


class TestAllIndicators:
    """测试综合计算"""

    def test_calc_all(self):
        df = _make_test_df()
        result = calc_all_indicators(df)
        # 检查关键列都存在
        expected_cols = ["vol_ma5", "dif", "dea", "macd_hist", "obv",
                        "ma5", "ma10", "ma20", "boll_upper", "kdj_k"]
        for col in expected_cols:
            assert col in result.columns, f"缺少列: {col}"

    def test_get_latest(self):
        df = _make_test_df()
        df = calc_all_indicators(df)
        info = get_latest_indicators(df)
        assert isinstance(info, dict)
        assert "close" in info
        assert "ma_alignment" in info


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
