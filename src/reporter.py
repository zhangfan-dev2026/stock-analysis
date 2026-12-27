"""
reporter.py - 报告生成模块

生成 Markdown 格式的股票诊断报告和选股结果报告。
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def _load_settings() -> dict:
    """加载配置"""
    import yaml
    config_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


SETTINGS = _load_settings()
REPORT_DIR = Path(__file__).resolve().parent.parent / SETTINGS.get("report_dir", "./data/reports").lstrip("./")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def generate_diagnosis_report(stock_code: str, df: pd.DataFrame,
                               phase_result=None, chip_summary: dict = None,
                               fund_summary: dict = None,
                               divergence_info: dict = None) -> str:
    """
    生成个股诊断报告（Markdown 格式）。

    参数：
        stock_code: 股票代码
        df: 含所有指标的 DataFrame
        phase_result: 阶段判定结果 (PhaseResult)
        chip_summary: 筹码分析摘要
        fund_summary: 资金流向摘要
        divergence_info: 背离检测摘要

    返回：
        Markdown 格式的报告字符串
    """
    from .indicators import get_latest_indicators, check_ma_alignment

    if df is None or df.empty:
        return f"# {stock_code} 诊断报告\n\n数据为空，无法生成报告。"

    indicators = get_latest_indicators(df)
    last = df.iloc[-1]
    date_str = last.get("date", datetime.now().strftime("%Y-%m-%d"))

    lines = []
    lines.append(f"# 📊 {stock_code} 诊断报告")
    lines.append(f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"> 数据日期: {date_str}")
    lines.append(f"> 收盘价: **{indicators.get('close', 0):.2f}**")

    # ─── 基本行情 ───
    lines.append("\n## 一、基本行情")
    lines.append(f"| 指标 | 数值 |")
    lines.append(f"|------|------|")
    lines.append(f"| 开盘价 | {indicators.get('open', 0):.2f} |")
    lines.append(f"| 最高价 | {indicators.get('high', 0):.2f} |")
    lines.append(f"| 最低价 | {indicators.get('low', 0):.2f} |")
    lines.append(f"| 收盘价 | {indicators.get('close', 0):.2f} |")
    pct = indicators.get('pct_change', 0)
    pct_emoji = "🔴" if pct > 0 else "🟢" if pct < 0 else "⚪"
    lines.append(f"| 涨跌幅 | {pct_emoji} {pct:.2f}% |")
    lines.append(f"| 成交量 | {indicators.get('volume', 0):,.0f} |")
    lines.append(f"| 成交额 | {indicators.get('turnover', 0):,.0f} |")
    if indicators.get('turnover_rate'):
        lines.append(f"| 换手率 | {indicators['turnover_rate']:.2f}% |")
    if indicators.get('amplitude'):
        lines.append(f"| 振幅 | {indicators['amplitude']:.2f}% |")

    # ─── 技术指标 ───
    lines.append("\n## 二、技术指标")

    # 均线系统
    lines.append("\n### 2.1 均线系统")
    ma_alignment = indicators.get('ma_alignment', 'neutral')
    alignment_text = {"bullish": "🔴 多头排列", "bearish": "🟢 空头排列", "neutral": "⚪ 交叉/震荡"}
    lines.append(f"**排列状态**: {alignment_text.get(ma_alignment, ma_alignment)}")
    lines.append("")
    lines.append("| 均线 | 数值 | 与收盘价关系 |")
    lines.append("|------|------|-------------|")
    for p in [5, 10, 20, 60, 120, 250]:
        ma_val = indicators.get(f'ma{p}', None)
        if ma_val is not None:
            close = indicators.get('close', 0)
            diff_pct = (close - ma_val) / ma_val * 100 if ma_val > 0 else 0
            position = "上方" if close > ma_val else "下方"
            lines.append(f"| MA{p} | {ma_val:.2f} | {position} ({diff_pct:+.1f}%) |")

    # MACD
    lines.append("\n### 2.2 MACD")
    lines.append(f"| 指标 | 数值 |")
    lines.append(f"|------|------|")
    lines.append(f"| DIF | {indicators.get('dif', 0):.4f} |")
    lines.append(f"| DEA | {indicators.get('dea', 0):.4f} |")
    macd_hist = indicators.get('macd_hist', 0)
    hist_emoji = "🔴" if macd_hist > 0 else "🟢"
    lines.append(f"| MACD柱 | {hist_emoji} {macd_hist:.4f} |")

    # 量能
    lines.append("\n### 2.3 量能指标")
    lines.append(f"| 指标 | 数值 |")
    lines.append(f"|------|------|")
    lines.append(f"| 5日均量 | {indicators.get('vol_ma5', 0):,.0f} |")
    lines.append(f"| 10日均量 | {indicators.get('vol_ma10', 0):,.0f} |")
    lines.append(f"| 20日均量 | {indicators.get('vol_ma20', 0):,.0f} |")
    lines.append(f"| 量比 | {indicators.get('volume_ratio', 0):.2f} |")

    # KDJ
    lines.append("\n### 2.4 KDJ")
    lines.append(f"| K | D | J |")
    lines.append(f"|---|---|---|")
    lines.append(f"| {indicators.get('kdj_k', 0):.1f} | {indicators.get('kdj_d', 0):.1f} | {indicators.get('kdj_j', 0):.1f} |")

    # 布林带
    lines.append("\n### 2.5 布林带")
    lines.append(f"| 上轨 | 中轨 | 下轨 | 带宽 |")
    lines.append(f"|------|------|------|------|")
    lines.append(f"| {indicators.get('boll_upper', 0):.2f} | {indicators.get('boll_mid', 0):.2f} | "
                 f"{indicators.get('boll_lower', 0):.2f} | {indicators.get('boll_width', 0):.1f}% |")

    # OBV
    lines.append(f"\n**OBV**: {indicators.get('obv', 0):,.0f}")

    # ─── 阶段判定 ───
    lines.append("\n## 三、阶段判定")
    if phase_result:
        phase_emoji = {"吸筹": "📦", "拉升": "🚀", "洗盘": "🌊", "出货": "📤"}
        emoji = phase_emoji.get(phase_result.top_phase, "📊")

        lines.append(f"\n### 判定结果: {emoji} **{phase_result.top_phase}**")
        lines.append(f"- 置信度: **{phase_result.confidence:.0f}%**")
        lines.append(f"- 综合得分: **{phase_result.top_score:.1f}**")
        lines.append(f"\n### 各阶段得分")
        lines.append("| 阶段 | 得分 |")
        lines.append("|------|------|")
        for phase, score in sorted(phase_result.all_scores.items(), key=lambda x: x[1], reverse=True):
            marker = " ←" if phase == phase_result.top_phase else ""
            lines.append(f"| {phase} | {score:.1f}{marker} |")

        lines.append(f"\n### 判定依据")
        for reason in phase_result.reasons:
            lines.append(f"- {reason}")
    else:
        lines.append("\n_未进行阶段判定_")

    # ─── 背离检测 ───
    lines.append("\n## 四、背离检测")
    if divergence_info:
        if divergence_info.get("has_top_divergence"):
            lines.append("- ⚠️ **检测到顶背离**（看跌信号）")
        if divergence_info.get("has_bottom_divergence"):
            lines.append("- 💡 **检测到底背离**（看涨信号）")
        if not divergence_info.get("has_top_divergence") and not divergence_info.get("has_bottom_divergence"):
            lines.append("- 近60日未检测到明显背离信号")

        if divergence_info.get("macd_golden_cross"):
            lines.append("- ✅ MACD近期出现**金叉**")
        if divergence_info.get("macd_death_cross"):
            lines.append("- ⚠️ MACD近期出现**死叉**")
        if divergence_info.get("macd_near_golden_cross"):
            lines.append("- 🔍 MACD**即将金叉**")

        # 详细信号
        for sig in divergence_info.get("signals", []):
            lines.append(f"  - {sig['description']}（强度: {sig['strength']}）")
    else:
        lines.append("\n_未进行背离检测_")

    # ─── 筹码分析 ───
    lines.append("\n## 五、筹码分析")
    if chip_summary:
        lines.append(f"| 指标 | 数值 |")
        lines.append(f"|------|------|")
        lines.append(f"| 获利盘比例 | {chip_summary.get('profit_ratio', 0):.1f}% |")
        lines.append(f"| 套牢盘比例 | {chip_summary.get('loss_ratio', 0):.1f}% |")
        lines.append(f"| 筹码峰值价格 | {chip_summary.get('chip_peak_price', 0):.2f} |")
        lines.append(f"| 筹码集中度 | {chip_summary.get('chip_concentration', 0):.1f} |")
        lines.append(f"| 当前价vs峰值 | {chip_summary.get('current_vs_peak', 0):+.1f}% |")
    else:
        lines.append("\n_未进行筹码分析_")

    # ─── 资金流向 ───
    lines.append("\n## 六、资金流向")
    if fund_summary:
        lines.append(f"**主力方向**: {fund_summary.get('main_force_direction', '未知')}")

        periods = fund_summary.get("periods", {})
        if periods:
            lines.append("\n| 周期 | 净流入 | 大单净流入 |")
            lines.append("|------|---------|-----------|")
            for period, data in periods.items():
                if isinstance(data, dict):
                    net = data.get("net_inflow", 0)
                    large = data.get("large_net_inflow", 0)
                    net_str = f"{'🔴' if net > 0 else '🟢'}{net/1e4:+.1f}万"
                    large_str = f"{large/1e4:+.1f}万"
                    lines.append(f"| {period} | {net_str} | {large_str} |")
    else:
        lines.append("\n_未进行资金流向分析_")

    # ─── 风险提示 ───
    lines.append("\n## 七、风险提示")
    risks = _assess_risks(indicators, phase_result, divergence_info)
    for risk in risks:
        lines.append(f"- {risk}")

    if not risks:
        lines.append("- 当前未检测到明显风险信号")

    # ─── 操作建议 ───
    lines.append("\n## 八、操作建议")
    suggestions = _generate_suggestions(indicators, phase_result, divergence_info, chip_summary)
    for s in suggestions:
        lines.append(f"- {s}")

    lines.append(f"\n---")
    lines.append(f"*本报告由股票分析系统自动生成，仅供参考，不构成投资建议。*")

    return "\n".join(lines)


def _assess_risks(indicators: dict, phase_result, divergence_info) -> list:
    """评估风险因素"""
    risks = []

    # 均线空头
    if indicators.get("ma_alignment") == "bearish":
        risks.append("⚠️ 均线空头排列，趋势偏弱")

    # MACD 死叉
    if divergence_info and divergence_info.get("macd_death_cross"):
        risks.append("⚠️ MACD 出现死叉")

    # 顶背离
    if divergence_info and divergence_info.get("has_top_divergence"):
        risks.append("⚠️ 检测到 MACD 顶背离，警惕回调风险")

    # 出货阶段
    if phase_result and phase_result.top_phase == "出货":
        risks.append("⚠️ 系统判定处于出货阶段，注意风险")

    # 换手率异常
    turnover = indicators.get("turnover_rate", 0)
    if turnover and turnover > 20:
        risks.append(f"⚠️ 换手率异常高（{turnover:.1f}%），注意异动")

    # 量比过大
    vol_ratio = indicators.get("volume_ratio", 0)
    if vol_ratio > 5:
        risks.append(f"⚠️ 量比过大（{vol_ratio:.1f}），注意异常波动")

    # KDJ 超买
    j_val = indicators.get("kdj_j", 50)
    if j_val > 100:
        risks.append(f"⚠️ KDJ-J值超买（{j_val:.1f}），短期有回调压力")

    return risks


def _generate_suggestions(indicators: dict, phase_result, divergence_info,
                          chip_summary) -> list:
    """生成操作建议"""
    suggestions = []

    if phase_result:
        phase = phase_result.top_phase
        confidence = phase_result.confidence

        if phase == "吸筹" and confidence > 60:
            suggestions.append("💡 系统判断处于**吸筹阶段**，可关注回调到位后的买入机会")
            suggestions.append("💡 建议小仓位试探，设好止损位")
        elif phase == "拉升" and confidence > 60:
            suggestions.append("📈 系统判断处于**拉升阶段**，趋势向好")
            suggestions.append("💡 持仓者可继续持有，空仓者注意追高风险")
        elif phase == "洗盘" and confidence > 60:
            suggestions.append("🔄 系统判断处于**洗盘阶段**，可能即将启动新一轮上涨")
            suggestions.append("💡 可关注缩量企稳后的介入机会")
        elif phase == "出货" and confidence > 60:
            suggestions.append("⚠️ 系统判断处于**出货阶段**，建议减仓或离场")
            suggestions.append("💡 不建议此时介入")

    # 背离信号建议
    if divergence_info:
        if divergence_info.get("has_bottom_divergence"):
            suggestions.append("💡 底背离信号出现，可能是底部反转信号")
        if divergence_info.get("has_top_divergence"):
            suggestions.append("⚠️ 顶背离信号出现，注意止盈或减仓")

    if not suggestions:
        suggestions.append("📊 当前无明显操作信号，建议观望为主")

    suggestions.append("⚠️ 以上建议仅供参考，投资有风险，入市需谨慎")

    return suggestions


def generate_screening_report(results: List[dict], strategy_name: str) -> str:
    """
    生成选股结果报告。

    参数：
        results: 选股结果列表
        strategy_name: 策略名称

    返回：
        Markdown 格式的报告字符串
    """
    lines = []
    lines.append(f"# 📋 选股报告 - {strategy_name}")
    lines.append(f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"> 符合条件股票: **{len(results)}** 只")

    if not results:
        lines.append("\n当前未找到符合条件的股票。")
        return "\n".join(lines)

    # 结果表格
    lines.append("\n## 选股结果")
    lines.append("")

    if results:
        # 获取所有列名
        columns = list(results[0].keys())
        # 构建表头
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join(["---"] * len(columns)) + " |"
        lines.append(header)
        lines.append(separator)

        for r in results[:50]:  # 最多显示50只
            row = "| " + " | ".join([str(r.get(c, "")) for c in columns]) + " |"
            lines.append(row)

    lines.append(f"\n---")
    lines.append(f"*本报告由股票分析系统自动生成，仅供参考，不构成投资建议。*")

    return "\n".join(lines)


def save_report(content: str, filename: str = "") -> str:
    """
    保存报告到文件。

    参数：
        content: 报告内容
        filename: 文件名（不含路径），为空时自动生成

    返回：
        保存的文件路径
    """
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.md"

    filepath = REPORT_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info(f"报告已保存: {filepath}")
    return str(filepath)
