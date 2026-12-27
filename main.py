#!/usr/bin/env python3
"""
main.py - 股票分析与选股系统 CLI 主入口

用法：
  python main.py diagnose 000001                    # 诊断个股
  python main.py screen --strategy limit_up_consolidation  # 选股
  python main.py screen --strategy bottom_breakout
  python main.py screen --strategy vol_shrink_pullback
  python main.py update                             # 更新数据
  python main.py report 000001                      # 生成完整报告
  python main.py web                                # 启动 Streamlit Web 界面
"""

import sys
import os
import argparse
import logging
from pathlib import Path

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ──────────────────────────────────────────────
# 日志配置
# ──────────────────────────────────────────────
def setup_logging(level: str = "INFO", console: bool = True):
    """配置日志系统"""
    log_level = getattr(logging, level.upper(), logging.INFO)

    # 日志目录
    log_dir = PROJECT_ROOT / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    handlers = []

    # 控制台输出
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_fmt = logging.Formatter("[%(levelname)s] %(message)s")
        console_handler.setFormatter(console_fmt)
        handlers.append(console_handler)

    # 文件输出
    file_handler = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(file_fmt)
    handlers.append(file_handler)

    # 配置根日志
    logging.basicConfig(level=log_level, handlers=handlers)


# ──────────────────────────────────────────────
# CLI 命令实现
# ──────────────────────────────────────────────
def cmd_diagnose(args):
    """诊断个股"""
    from src.data_fetcher import fetch_stock_daily
    from src.indicators import calc_all_indicators, get_latest_indicators
    from src.phase_detector import detect_phase
    from src.divergence import get_divergence_summary
    from src.chip_analysis import get_chip_summary
    from src.fund_flow import get_fund_flow_summary
    from src.reporter import generate_diagnosis_report, save_report

    stock_code = args.code.zfill(6)
    print(f"\n{'='*60}")
    print(f"  正在诊断股票: {stock_code}")
    print(f"{'='*60}\n")

    # 1. 获取数据
    print("[1/5] 获取行情数据...")
    try:
        df = fetch_stock_daily(stock_code, use_cache=True)
    except Exception as e:
        print(f"❌ 获取数据失败: {e}")
        return

    if df is None or df.empty:
        print("❌ 未获取到数据，请检查股票代码是否正确")
        return

    print(f"   获取到 {len(df)} 条记录，最新日期: {df['date'].iloc[-1]}")

    # 2. 计算指标
    print("[2/5] 计算技术指标...")
    df = calc_all_indicators(df)
    indicators = get_latest_indicators(df)
    print(f"   均线排列: {indicators.get('ma_alignment', 'N/A')}")
    print(f"   MACD: DIF={indicators.get('dif', 0):.4f} DEA={indicators.get('dea', 0):.4f}")

    # 3. 阶段判定
    print("[3/5] 进行阶段判定...")
    phase_result = detect_phase(df)
    print(f"   判定结果: {phase_result.top_phase}（置信度: {phase_result.confidence:.0f}%）")
    print(f"   各阶段得分: {phase_result.all_scores}")

    # 4. 辅助分析
    print("[4/5] 辅助分析（背离/筹码/资金）...")
    divergence_info = get_divergence_summary(df)
    chip_summary = get_chip_summary(df)
    fund_summary = get_fund_flow_summary(df)

    print(f"   顶背离: {'是' if divergence_info['has_top_divergence'] else '否'}")
    print(f"   底背离: {'是' if divergence_info['has_bottom_divergence'] else '否'}")
    print(f"   获利盘: {chip_summary['profit_ratio']:.1f}%")
    print(f"   主力方向: {fund_summary['main_force_direction']}")

    # 5. 生成报告
    print("[5/5] 生成诊断报告...")
    report = generate_diagnosis_report(
        stock_code, df, phase_result, chip_summary, fund_summary, divergence_info
    )

    # 保存报告
    filepath = save_report(report, f"diagnosis_{stock_code}.md")
    print(f"   报告已保存: {filepath}")

    # 输出报告内容
    print(f"\n{'='*60}")
    print(report)
    print(f"{'='*60}\n")


def cmd_screen(args):
    """选股"""
    from src.stock_screener import run_strategy, STRATEGY_MAP
    from src.reporter import generate_screening_report, save_report

    strategy_name = args.strategy
    print(f"\n{'='*60}")
    print(f"  选股策略: {strategy_name}")
    print(f"{'='*60}\n")

    # 列出可用策略
    if strategy_name == "list":
        print("可用策略:")
        for name in STRATEGY_MAP.keys():
            print(f"  - {name}")
        return

    # 运行策略
    print(f"正在扫描全市场，请稍候...\n")
    try:
        results = run_strategy(strategy_name)
    except ValueError as e:
        print(f"❌ {e}")
        return
    except Exception as e:
        print(f"❌ 选股过程出错: {e}")
        logging.getLogger(__name__).exception("选股出错")
        return

    # 输出结果
    if not results:
        print("未找到符合条件的股票。")
        return

    print(f"找到 {len(results)} 只符合条件的股票:\n")

    # 格式化输出
    from tabulate import tabulate
    if results:
        table = tabulate(results[:30], headers="keys", tablefmt="simple")
        print(table)

    # 保存报告
    strategy_display = {
        "limit_up_consolidation": "涨停回调整理",
        "bottom_breakout": "底部放量突破",
        "vol_shrink_pullback": "连续缩量回调",
    }.get(strategy_name, strategy_name)

    report = generate_screening_report(results, strategy_display)
    filepath = save_report(report, f"screen_{strategy_name}.md")
    print(f"\n报告已保存: {filepath}")


def cmd_update(args):
    """更新数据"""
    from src.data_fetcher import batch_update, fetch_all_stock_list

    print(f"\n{'='*60}")
    print(f"  数据更新")
    print(f"{'='*60}\n")

    if args.all:
        print("更新全市场数据（耗时较长）...")
        # 先获取股票列表
        stock_list = fetch_all_stock_list()
        if stock_list.empty:
            print("❌ 获取股票列表失败")
            return

        codes = stock_list["code"].tolist()
        print(f"共 {len(codes)} 只股票需要更新")
        results = batch_update(codes)
        success = sum(1 for v in results.values() if v)
        print(f"\n更新完成: {success}/{len(codes)} 成功")
    else:
        print("更新缓存中的数据...")
        results = batch_update()
        success = sum(1 for v in results.values() if v)
        total = len(results)
        print(f"\n更新完成: {success}/{total} 成功")


def cmd_report(args):
    """生成完整报告"""
    # 复用 diagnose 逻辑
    args.code = args.code
    cmd_diagnose(args)


def cmd_web(args):
    """启动 Streamlit Web 界面"""
    import subprocess

    web_app = PROJECT_ROOT / "web" / "app.py"
    if not web_app.exists():
        print(f"❌ Web 界面文件不存在: {web_app}")
        return

    print(f"\n启动 Streamlit Web 界面...")
    print(f"访问地址: http://localhost:8501\n")

    subprocess.run([sys.executable, "-m", "streamlit", "run", str(web_app),
                    "--server.headless", "true", "--server.port", "8501"])


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="📊 股票分析与选股系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py diagnose 000001                     # 诊断平安银行
  python main.py screen --strategy limit_up_consolidation  # 涨停回调选股
  python main.py screen --strategy bottom_breakout   # 底部放量选股
  python main.py screen --strategy vol_shrink_pullback     # 缩量回调选股
  python main.py screen --strategy list              # 列出所有策略
  python main.py update                              # 更新缓存数据
  python main.py update --all                        # 更新全市场数据
  python main.py report 000001                       # 生成完整报告
  python main.py web                                 # 启动 Web 界面
        """
    )

    # 全局参数
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="日志级别 (默认: INFO)")

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # diagnose 子命令
    p_diagnose = subparsers.add_parser("diagnose", help="诊断个股")
    p_diagnose.add_argument("code", type=str, help="股票代码（6位数字）")

    # screen 子命令
    p_screen = subparsers.add_parser("screen", help="选股")
    p_screen.add_argument("--strategy", "-s", type=str, required=True,
                         help="策略名称: limit_up_consolidation / bottom_breakout / vol_shrink_pullback / list")

    # update 子命令
    p_update = subparsers.add_parser("update", help="更新数据")
    p_update.add_argument("--all", action="store_true", help="更新全市场数据（耗时较长）")

    # report 子命令
    p_report = subparsers.add_parser("report", help="生成完整报告")
    p_report.add_argument("code", type=str, help="股票代码（6位数字）")

    # web 子命令
    p_web = subparsers.add_parser("web", help="启动 Streamlit Web 界面")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # 设置日志
    setup_logging(level=args.log_level)

    # 执行命令
    commands = {
        "diagnose": cmd_diagnose,
        "screen": cmd_screen,
        "update": cmd_update,
        "report": cmd_report,
        "web": cmd_web,
    }

    func = commands.get(args.command)
    if func:
        func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
