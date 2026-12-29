"""
data_fetcher.py - 数据获取模块

负责从 AKShare / BaoStock 获取A股行情数据，并提供本地缓存机制。
缓存格式为 Parquet，按股票代码独立存储，支持增量更新。
"""

import os
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List, Dict

import pandas as pd
import numpy as np
import yaml

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 配置加载
# ──────────────────────────────────────────────
def _load_settings() -> dict:
    """加载全局配置文件"""
    config_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


SETTINGS = _load_settings()
CACHE_DIR = Path(__file__).resolve().parent.parent / SETTINGS.get("cache_dir", "./data/cache").lstrip("./")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RETRY_TIMES = SETTINGS.get("update", {}).get("retry_times", 3)
RETRY_DELAY = SETTINGS.get("update", {}).get("retry_delay", 2)
TIMEOUT = SETTINGS.get("update", {}).get("timeout", 30)


# ──────────────────────────────────────────────
# 网络请求重试装饰器
# ──────────────────────────────────────────────
def retry_on_failure(func):
    """网络请求失败自动重试装饰器"""
    def wrapper(*args, **kwargs):
        last_exception = None
        for attempt in range(1, RETRY_TIMES + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                logger.warning(f"[{func.__name__}] 第{attempt}次请求失败: {e}")
                if attempt < RETRY_TIMES:
                    time.sleep(RETRY_DELAY * attempt)
        logger.error(f"[{func.__name__}] 重试{RETRY_TIMES}次后仍然失败")
        raise last_exception
    return wrapper


# ──────────────────────────────────────────────
# 缓存管理
# ──────────────────────────────────────────────
def _cache_path(stock_code: str) -> Path:
    """获取指定股票的缓存文件路径"""
    return CACHE_DIR / f"{stock_code}.parquet"


def load_cache(stock_code: str) -> Optional[pd.DataFrame]:
    """
    从本地 Parquet 缓存加载数据。
    返回 DataFrame 或 None（缓存不存在时）。
    """
    path = _cache_path(stock_code)
    if path.exists():
        try:
            df = pd.read_parquet(path)
            logger.debug(f"从缓存加载 {stock_code}，共 {len(df)} 条记录")
            return df
        except Exception as e:
            logger.warning(f"缓存文件损坏 {stock_code}: {e}")
    return None


def save_cache(stock_code: str, df: pd.DataFrame) -> None:
    """将 DataFrame 保存到本地 Parquet 缓存"""
    if df is None or df.empty:
        return
    path = _cache_path(stock_code)
    try:
        df.to_parquet(path, index=False)
        logger.debug(f"缓存保存 {stock_code}，共 {len(df)} 条记录")
    except Exception as e:
        logger.error(f"缓存保存失败 {stock_code}: {e}")


def get_cache_date(stock_code: str) -> Optional[str]:
    """获取缓存中最新数据的日期，返回 'YYYYMMDD' 格式字符串"""
    df = load_cache(stock_code)
    if df is not None and not df.empty and "date" in df.columns:
        return str(df["date"].max()).replace("-", "")[:8]
    return None


# ──────────────────────────────────────────────
# AKShare 数据获取
# ──────────────────────────────────────────────
@retry_on_failure
def _ak_daily(stock_code: str, start_date: str = "19700101", end_date: str = "") -> pd.DataFrame:
    """
    使用 AKShare 获取单只股票的日线行情数据。
    参数：
        stock_code: 6位股票代码，如 '000001'
        start_date: 开始日期 'YYYYMMDD'
        end_date:   结束日期 'YYYYMMDD'，空字符串表示到最新
    返回：
        标准列名 DataFrame: date, open, high, low, close, volume, turnover, pct_change
    """
    import akshare as ak

    if not end_date:
        end_date = datetime.now().strftime("%Y%m%d")

    # akshare 1.20.46 起将 stock_zh_a_hist 更名为 stock_zh_a_hist_em，
    # 这里兼容新旧两个版本，参数与返回列一致
    hist_func = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist", None)
    if hist_func is None:
        raise RuntimeError("当前 AKShare 版本未提供 A 股日线行情接口")

    df = hist_func(
        symbol=stock_code,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust="qfq"  # 前复权
    )

    if df is None or df.empty:
        return pd.DataFrame()

    # 统一列名
    col_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "turnover",
        "涨跌幅": "pct_change",
        "涨跌额": "price_change",
        "振幅": "amplitude",
        "换手率": "turnover_rate",
    }
    df = df.rename(columns=col_map)

    # 确保必要列存在
    required = ["date", "open", "high", "low", "close", "volume", "turnover"]
    for c in required:
        if c not in df.columns:
            df[c] = np.nan

    # 类型转换
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close", "volume", "turnover", "pct_change", "turnover_rate", "amplitude"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    return df


@retry_on_failure
def _ak_stock_list() -> pd.DataFrame:
    """
    获取全A股实时行情列表（含股票名称、最新价等）。
    用于选股时过滤 ST 等。
    返回 DataFrame 包含: code, name, latest_price, pct_change, ...
    """
    import akshare as ak

    df = ak.stock_zh_a_spot_em()
    if df is None or df.empty:
        return pd.DataFrame()

    col_map = {
        "代码": "code",
        "名称": "name",
        "最新价": "latest_price",
        "涨跌幅": "pct_change",
        "涨跌额": "price_change",
        "成交量": "volume",
        "成交额": "turnover",
        "振幅": "amplitude",
        "最高": "high",
        "最低": "low",
        "今开": "open",
        "昨收": "pre_close",
        "换手率": "turnover_rate",
        "市盈率-动态": "pe_ratio",
        "市净率": "pb_ratio",
        "总市值": "total_mv",
        "流通市值": "circ_mv",
    }
    df = df.rename(columns=col_map)

    # 数值列转换
    numeric_cols = ["latest_price", "pct_change", "volume", "turnover",
                    "turnover_rate", "pe_ratio", "pb_ratio", "total_mv", "circ_mv"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


@retry_on_failure
def _ak_limit_up_stocks(date: str = "") -> pd.DataFrame:
    """
    获取指定日期的涨停股票列表。
    date: 'YYYYMMDD' 格式，空字符串表示最近交易日
    """
    import akshare as ak

    if not date:
        date = datetime.now().strftime("%Y%m%d")

    try:
        df = ak.stock_zt_pool_em(date=date)
    except Exception:
        # 如果当天非交易日，尝试获取前一个交易日
        dt = datetime.strptime(date, "%Y%m%d") - timedelta(days=1)
        df = ak.stock_zt_pool_em(date=dt.strftime("%Y%m%d"))

    if df is None or df.empty:
        return pd.DataFrame()

    col_map = {
        "代码": "code",
        "名称": "name",
        "涨跌幅": "pct_change",
        "最新价": "close",
        "成交额": "turnover",
        "流通市值": "circ_mv",
        "封板资金": "seal_amount",
        "连板数": "consecutive_days",
    }
    df = df.rename(columns=col_map)
    return df


# ──────────────────────────────────────────────
# 公开 API
# ──────────────────────────────────────────────
def fetch_stock_daily(stock_code: str, start_date: str = "", end_date: str = "",
                      use_cache: bool = True) -> pd.DataFrame:
    """
    获取单只股票日线数据（自动缓存 + 增量更新）。

    参数：
        stock_code: 6位股票代码
        start_date: 开始日期 'YYYY-MM-DD' 或 'YYYYMMDD'
        end_date:   结束日期
        use_cache:  是否使用本地缓存

    返回：
        标准列名 DataFrame
    """
    code = stock_code.replace(" ", "").zfill(6)
    start_clean = start_date.replace("-", "") if start_date else "19700101"
    end_clean = end_date.replace("-", "") if end_date else datetime.now().strftime("%Y%m%d")

    cached = load_cache(code) if use_cache else None

    if cached is not None and not cached.empty:
        cache_last = cached["date"].max()
        # 如果缓存已经包含最新数据，直接返回
        if cache_last >= pd.Timestamp(end_clean).strftime("%Y-%m-%d"):
            logger.info(f"{code} 缓存已是最新")
            return _filter_by_start(cached, start_date)
        else:
            # 增量更新：从缓存最后一天后一天开始
            next_day = (pd.Timestamp(cache_last) + timedelta(days=1)).strftime("%Y%m%d")
            logger.info(f"{code} 增量更新: {next_day} -> {end_clean}")
            try:
                new_data = _ak_daily(code, start_date=next_day, end_date=end_clean)
                if not new_data.empty:
                    df = pd.concat([cached, new_data], ignore_index=True)
                    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
                    save_cache(code, df)
                    return df
                return cached
            except Exception as e:
                logger.warning(f"{code} 在线更新失败，降级使用本地缓存（截至 {cache_last}）：{e}")
                return _filter_by_start(cached, start_date)

    # 不使用缓存或缓存为空，全量获取
    logger.info(f"{code} 全量获取: {start_clean} -> {end_clean}")
    try:
        df = _ak_daily(code, start_date=start_clean, end_date=end_clean)
    except Exception as e:
        raise RuntimeError(
            f"获取 {code} 行情数据失败（AKShare / 东方财富接口）：{e}。"
            "请检查网络连接，或稍后重试；若本地已有缓存会自动降级使用。"
        ) from e
    if not df.empty:
        save_cache(code, df)
    return df


def _filter_by_start(df: pd.DataFrame, start_date: str) -> pd.DataFrame:
    """按起始日期过滤缓存数据"""
    if start_date and "date" in df.columns:
        start_fmt = pd.Timestamp(start_date.replace("-", "")).strftime("%Y-%m-%d")
        df = df[df["date"] >= start_fmt]
    return df.reset_index(drop=True)


def fetch_all_stock_list() -> pd.DataFrame:
    """获取全A股实时行情列表"""
    try:
        return _ak_stock_list()
    except Exception as e:
        raise RuntimeError(
            f"获取全市场股票列表失败（AKShare / 东方财富接口）：{e}。"
            "请检查网络连接或稍后重试，选股功能需要实时行情列表。"
        ) from e


def fetch_limit_up_stocks(date: str = "") -> pd.DataFrame:
    """获取指定日期的涨停股票列表"""
    try:
        return _ak_limit_up_stocks(date)
    except Exception as e:
        raise RuntimeError(
            f"获取涨停股票列表失败（AKShare / 东方财富接口）：{e}。"
            "请检查网络连接或稍后重试。"
        ) from e


def batch_update(stock_codes: Optional[List[str]] = None) -> Dict[str, bool]:
    """
    批量更新股票数据。
    stock_codes: 股票代码列表，None 时更新缓存中所有股票。
    返回: {stock_code: success(bool)}
    """
    if stock_codes is None:
        # 更新所有缓存中的股票
        stock_codes = []
        for f in CACHE_DIR.glob("*.parquet"):
            stock_codes.append(f.stem)

    results = {}
    total = len(stock_codes)
    for i, code in enumerate(stock_codes, 1):
        try:
            fetch_stock_daily(code, use_cache=True)
            results[code] = True
            if i % 10 == 0:
                logger.info(f"更新进度: {i}/{total}")
        except Exception as e:
            logger.error(f"更新失败 {code}: {e}")
            results[code] = False

    success = sum(1 for v in results.values() if v)
    logger.info(f"批量更新完成: {success}/{total} 成功")
    return results


if __name__ == "__main__":
    # 快速测试
    logging.basicConfig(level=logging.INFO)
    print("测试获取平安银行(000001)日线数据...")
    df = fetch_stock_daily("000001", start_date="20240101")
    print(f"获取到 {len(df)} 条记录")
    if not df.empty:
        print(df.tail())
