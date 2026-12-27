"""
scheduler.py - 定时调度模块

使用 APScheduler 实现定时任务：
- 每日收盘后自动更新数据
- 定时执行选股扫描
- 可选通知推送
"""

import logging
from datetime import datetime
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def _load_settings() -> dict:
    """加载配置"""
    config_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def job_update_data():
    """定时任务：更新数据"""
    logger.info("定时任务开始: 更新数据")
    try:
        from src.data_fetcher import batch_update
        results = batch_update()
        success = sum(1 for v in results.values() if v)
        logger.info(f"数据更新完成: {success}/{len(results)} 成功")
    except Exception as e:
        logger.error(f"数据更新失败: {e}")


def job_screening(strategy_name: str = "limit_up_consolidation"):
    """定时任务：执行选股"""
    logger.info(f"定时任务开始: 选股策略 {strategy_name}")
    try:
        from src.stock_screener import run_strategy
        from src.reporter import generate_screening_report, save_report

        results = run_strategy(strategy_name)

        if results:
            report = generate_screening_report(results, strategy_name)
            filepath = save_report(report, f"scheduled_{strategy_name}_{datetime.now():%Y%m%d}.md")
            logger.info(f"选股结果已保存: {filepath}, 共 {len(results)} 只")
        else:
            logger.info("选股结果为空")
    except Exception as e:
        logger.error(f"选股任务失败: {e}")


def start_scheduler():
    """
    启动定时调度器。

    默认任务：
    - 每日 15:30 更新数据（交易日收盘后）
    - 每日 16:00 执行选股扫描
    """
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        logger.error("APScheduler 未安装，请运行: pip install apscheduler")
        return

    settings = _load_settings()
    update_time = settings.get("update", {}).get("update_time", "15:30")
    hour, minute = update_time.split(":")

    scheduler = BlockingScheduler()

    # 任务1：每日更新数据
    scheduler.add_job(
        job_update_data,
        CronTrigger(hour=int(hour), minute=int(minute), day_of_week="mon-fri"),
        id="daily_update",
        name="每日数据更新",
        misfire_grace_time=3600,
    )

    # 任务2：每日选股（更新后30分钟）
    scheduler.add_job(
        lambda: job_screening("limit_up_consolidation"),
        CronTrigger(hour=int(hour), minute=int(minute) + 30, day_of_week="mon-fri"),
        id="daily_screen_1",
        name="涨停回调选股",
        misfire_grace_time=3600,
    )

    scheduler.add_job(
        lambda: job_screening("bottom_breakout"),
        CronTrigger(hour=int(hour), minute=int(minute) + 45, day_of_week="mon-fri"),
        id="daily_screen_2",
        name="底部放量选股",
        misfire_grace_time=3600,
    )

    logger.info(f"定时调度器已启动")
    logger.info(f"  - 数据更新: 每交易日 {update_time}")
    logger.info(f"  - 选股扫描: 每交易日 {update_time} 后30/45分钟")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("调度器已停止")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("启动定时调度器... (Ctrl+C 停止)")
    start_scheduler()
