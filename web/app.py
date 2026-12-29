"""
web/app.py - 股票分析系统 · 新手友好版

引导式操作界面，每一步都有详细说明，零基础也能轻松使用。
启动命令：streamlit run web/app.py
"""

import sys
from pathlib import Path

# 确保项目根目录在路径中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

from src.data_fetcher import fetch_stock_daily
from src.indicators import calc_all_indicators, get_latest_indicators, check_ma_alignment
from src.phase_detector import detect_phase
from src.divergence import get_divergence_summary
from src.chip_analysis import get_chip_summary
from src.fund_flow import get_fund_flow_summary
from src.stock_screener import run_strategy


# ──────────────────────────────────────────────
# 页面配置（必须是第一个 Streamlit 命令）
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="📊 股票分析助手",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# 自定义样式
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* 主标题样式 */
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        text-align: center;
        padding: 0.5rem 0;
    }
    /* 步骤编号圆圈 */
    .step-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 50%;
        width: 32px;
        height: 32px;
        text-align: center;
        line-height: 32px;
        font-weight: bold;
        margin-right: 8px;
    }
    /* 提示卡片 */
    .tip-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 10px 0;
    }
    /* 指标卡片 */
    .metric-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        border: 1px solid #333;
    }
    /* 阶段标签 */
    .phase-accumulation { color: #4ECDC4; font-weight: bold; }
    .phase-markup { color: #ef5350; font-weight: bold; }
    .phase-shakeout { color: #FFA07A; font-weight: bold; }
    .phase-distribution { color: #95E1D3; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# 图表绘制函数
# ──────────────────────────────────────────────
def create_kline_chart(df: pd.DataFrame, title: str = "") -> go.Figure:
    """创建 K 线图 + 成交量 + MACD 综合图表"""

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.20, 0.25],
        subplot_titles=["K线图 + 均线", "成交量", "MACD"],
    )

    # K 线图（红涨绿跌，符合A股习惯）
    fig.add_trace(go.Candlestick(
        x=df["date"],
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="K线",
        increasing_line_color="#ef5350",
        decreasing_line_color="#26a69a",
    ), row=1, col=1)

    # 均线
    ma_colors = {"ma5": "#FF6B6B", "ma10": "#4ECDC4", "ma20": "#45B7D1",
                 "ma60": "#FFA07A", "ma120": "#98D8C8"}
    for ma, color in ma_colors.items():
        if ma in df.columns:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df[ma],
                name=ma.upper(),
                line=dict(width=1, color=color),
            ), row=1, col=1)

    # 布林带
    if "boll_upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["boll_upper"],
            name="BOLL上轨",
            line=dict(width=1, color="rgba(128,128,128,0.5)", dash="dot"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["boll_lower"],
            name="BOLL下轨",
            line=dict(width=1, color="rgba(128,128,128,0.5)", dash="dot"),
            fill="tonexty",
            fillcolor="rgba(128,128,128,0.05)",
        ), row=1, col=1)

    # 成交量
    colors_vol = ["#ef5350" if c >= o else "#26a69a"
                  for c, o in zip(df["close"], df["open"])]
    fig.add_trace(go.Bar(
        x=df["date"], y=df["volume"],
        name="成交量",
        marker_color=colors_vol,
        opacity=0.7,
    ), row=2, col=1)

    if "vol_ma5" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["vol_ma5"],
            name="5日均量",
            line=dict(width=1, color="#FF6B6B"),
        ), row=2, col=1)

    # MACD
    if "macd_hist" in df.columns:
        colors_macd = ["#ef5350" if v >= 0 else "#26a69a" for v in df["macd_hist"]]
        fig.add_trace(go.Bar(
            x=df["date"], y=df["macd_hist"],
            name="MACD柱",
            marker_color=colors_macd,
            opacity=0.7,
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["dif"],
            name="DIF",
            line=dict(width=1.5, color="#FF6B6B"),
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["dea"],
            name="DEA",
            line=dict(width=1.5, color="#4ECDC4"),
        ), row=3, col=1)

    fig.update_layout(
        title=title,
        height=750,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=30, t=60, b=30),
    )

    return fig


def create_phase_radar(phase_result) -> go.Figure:
    """创建阶段判定雷达图"""
    phases = list(phase_result.all_scores.keys())
    scores = list(phase_result.all_scores.values())

    fig = go.Figure(data=go.Scatterpolar(
        r=scores + [scores[0]],
        theta=phases + [phases[0]],
        fill="toself",
        name="阶段得分",
        fillcolor="rgba(78, 205, 196, 0.3)",
        line=dict(color="#4ECDC4", width=2),
    ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="阶段判定雷达图",
        height=380,
        template="plotly_dark",
        margin=dict(l=80, r=80, t=60, b=40),
    )

    return fig


def create_fund_flow_chart(fund_summary: dict) -> go.Figure:
    """资金流向柱状图"""
    periods = fund_summary.get("periods", {})
    if not periods:
        return go.Figure()

    labels = []
    net_vals = []
    large_vals = []
    for p in ["1d", "3d", "5d", "10d", "20d"]:
        if p in periods and isinstance(periods[p], dict):
            labels.append({"1d": "1天", "3d": "3天", "5d": "5天",
                           "10d": "10天", "20d": "20天"}[p])
            net_vals.append(round(periods[p].get("net_inflow", 0) / 1e4, 2))
            large_vals.append(round(periods[p].get("large_net_inflow", 0) / 1e4, 2))

    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=net_vals, name="净流入(万)",
                         marker_color="#4ECDC4", opacity=0.8))
    fig.add_trace(go.Bar(x=labels, y=large_vals, name="大单净流入(万)",
                         marker_color="#ef5350", opacity=0.8))
    fig.update_layout(
        title="资金流向趋势",
        barmode="group",
        template="plotly_dark",
        height=350,
        margin=dict(l=50, r=30, t=50, b=30),
    )
    return fig


# ──────────────────────────────────────────────
# 侧边栏
# ──────────────────────────────────────────────
def sidebar():
    """侧边栏导航"""
    st.sidebar.markdown("")
    st.sidebar.markdown("## 📊 股票分析助手")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "📌 选择功能",
        ["🏠 首页 / 新手指南", "🔍 个股诊断", "🔎 智能选股"],
        index=0,
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")

    # 常见问题折叠
    with st.sidebar.expander("💡 常见问题"):
        st.markdown("""
        **Q: 股票代码怎么填？**
        输入6位数字即可，比如：
        - 000001 = 平安银行
        - 600519 = 贵州茅台
        - 300750 = 宁德时代

        **Q: 分析结果准吗？**
        本工具基于技术指标做概率判断，仅供学习参考，**不构成投资建议**。

        **Q: 数据多久更新一次？**
        每次诊断时会从网络拉取最新数据，并自动缓存。

        **Q: 什么是洗盘/出货？**
        - **洗盘**：主力故意打压股价洗掉散户，后续可能上涨
        - **出货**：主力在高位卖出套现，后续可能下跌
        """)

    st.sidebar.markdown("---")
    st.sidebar.caption("⚠️ 本工具仅供学习研究，不构成投资建议。投资有风险，入市需谨慎。")

    return page


# ──────────────────────────────────────────────
# 首页 / 新手指南
# ──────────────────────────────────────────────
def page_home():
    """首页：新手引导 + 功能介绍"""
    st.markdown("")
    st.markdown("## 👋 欢迎使用股票分析助手")
    st.markdown("这是一款帮你 **看懂股票走势、发现潜力股** 的工具，不需要任何专业知识。")
    st.markdown("")

    # ── 两大功能卡片 ──
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🔍 个股诊断
        输入一个股票代码，帮你全面分析这只股票：

        ✅ **它在什么阶段？** 吸筹 / 拉升 / 洗盘 / 出货
        ✅ **资金在流入还是流出？** 主力资金动向一目了然
        ✅ **有没有背离信号？** 自动检测顶背离、底背离
        ✅ **筹码结构怎么样？** 散户多还是主力多

        **适合场景：** 你已经持有一只股票，或者看好某只票想了解它现在什么状态。
        """)

    with col2:
        st.markdown("""
        ### 🔎 智能选股
        让系统帮你从全市场筛选符合条件的股票：

        ✅ **涨停回调整理** → 找涨停后缩量整理的票，抓主升浪
        ✅ **底部放量突破** → 找低位突然放量的票，抓反转机会
        ✅ **连续缩量回调** → 找大涨后缩量回调的票，找买点

        **适合场景：** 你不知道买什么，想让系统帮你筛选候选标的。
        """)

    st.markdown("---")

    # ── 新手操作指南 ──
    st.markdown("### 📖 新手操作指南")
    st.markdown("")

    st.markdown("#### 🟢 功能一：诊断个股（3步搞定）")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        **第 1 步**  
        点左边「🔍 个股诊断」
        """)
    with c2:
        st.markdown("""
        **第 2 步**  
        输入股票代码，如 `000001`
        """)
    with c3:
        st.markdown("""
        **第 3 步**  
        点「开始诊断」按钮，等结果出来就行
        """)

    st.markdown("")
    st.markdown("#### 🔵 功能二：智能选股（2步搞定）")
    c1, c2, _ = st.columns(3)
    with c1:
        st.markdown("""
        **第 1 步**  
        点左边「🔎 智能选股」
        """)
    with c2:
        st.markdown("""
        **第 2 步**  
        选一个策略，点「开始扫描」即可
        """)

    st.markdown("")
    st.markdown("---")

    # ── 名词解释 ──
    with st.expander("📚 看不懂这些名词？点这里", expanded=False):
        st.markdown("""
        | 名词 | 大白话解释 |
        |------|-----------|
        | **MACD** | 判断涨跌趋势的指标，金叉看涨、死叉看跌 |
        | **KDJ** | 短线买卖指标，超过80可能超买（涨多了），低于20可能超卖（跌多了） |
        | **OBV** | 通过成交量判断资金真实流向，价涨量增是好事 |
        | **布林带** | 价格运行的"通道"，碰到上轨可能回调，碰到下轨可能反弹 |
        | **换手率** | 今天有多少筹码被交易了，越高说明越活跃 |
        | **量比** | 今天的成交量和最近几天比是放量还是缩量 |
        | **均线多头排列** | 短期均线在上、长期在下，说明趋势向上 |
        | **顶背离** | 股价创新高但指标没跟上，可能要跌 ⚠️ |
        | **底背离** | 股价创新低但指标没跟上，可能要涨 💡 |
        | **筹码集中度** | 筹码越集中说明主力控盘越强 |
        | **获利盘** | 当前价格下赚钱的持仓比例 |
        | **吸筹** | 主力在低位悄悄买入 |
        | **拉升** | 主力把价格往上推 |
        | **洗盘** | 主力故意打压洗掉不坚定的散户 |
        | **出货** | 主力在高位卖出套现 |
        """)


# ──────────────────────────────────────────────
# 个股诊断页面
# ──────────────────────────────────────────────
def page_diagnosis():
    """个股诊断页面 - 引导式操作"""
    st.markdown("## 🔍 个股诊断")
    st.markdown("输入股票代码，系统帮你全面分析这只股票目前处于什么阶段。")
    st.markdown("")

    # ── 第 1 步：输入股票代码 ──
    st.markdown("##### 📌 第 1 步：输入你要分析的股票")

    col_code, col_days = st.columns([2, 1])
    with col_code:
        stock_code = st.text_input(
            "股票代码（6位数字）",
            value="000001",
            max_chars=6,
            help="输入6位股票代码，比如 000001 是平安银行，600519 是贵州茅台",
            placeholder="例如：000001",
        )
    with col_days:
        days = st.selectbox(
            "分析时间范围",
            [60, 120, 250, 500],
            index=1,
            format_func=lambda x: f"近 {x} 天（约{x//20}个月）",
            help="时间越长，分析越全面，但耗时也越长。建议选 120 天。",
        )

    # 常用股票快捷选择
    st.markdown("**快速选择：**")
    quick_cols = st.columns(6)
    quick_stocks = [
        ("000001", "平安银行"),
        ("600519", "贵州茅台"),
        ("300750", "宁德时代"),
        ("002594", "比亚迪"),
        ("601318", "中国平安"),
        ("000858", "五粮液"),
    ]
    for i, (code, name) in enumerate(quick_stocks):
        if quick_cols[i].button(f"{name}({code})"):
            stock_code = code

    st.markdown("")

    # ── 第 2 步：开始分析 ──
    st.markdown("##### 📌 第 2 步：点击分析")

    if st.button("🚀 开始诊断", type="primary", use_container_width=True):
        stock_code = stock_code.zfill(6)

        progress_bar = st.progress(0, text="正在获取数据...")

        df = None
        try:
            # 获取数据
            progress_bar.progress(20, text="正在获取行情数据...")
            df = fetch_stock_daily(stock_code, use_cache=True)

            if df is None or df.empty:
                st.error("❌ 没有获取到数据，请检查股票代码是否正确。")
                st.info("💡 提示：沪市股票以 6 开头（如 600519），深市以 0 或 3 开头（如 000001、300750）")
                st.stop()

            # 截取分析周期
            progress_bar.progress(40, text="正在计算技术指标...")
            df = df.tail(days).reset_index(drop=True)
            df = calc_all_indicators(df)

            # 执行分析
            progress_bar.progress(60, text="正在进行阶段判定...")
            indicators = get_latest_indicators(df)
            phase_result = detect_phase(df)

            progress_bar.progress(75, text="正在检测背离信号...")
            divergence_info = get_divergence_summary(df)

            progress_bar.progress(85, text="正在分析筹码和资金...")
            chip_summary = get_chip_summary(df)
            fund_summary = get_fund_flow_summary(df)

            progress_bar.progress(100, text="分析完成！")
            st.markdown("")

        except Exception as e:
            st.error(f"❌ 分析出错：{e}")
            st.info("💡 可能是网络问题或股票代码有误，请稍后再试。")
            st.stop()

        # ══════════════════════════════════════
        # 显示分析结果
        # ══════════════════════════════════════

        stock_name = getattr(df, '_stock_name', stock_code)

        # ── 核心结论卡片 ──
        st.markdown("---")
        st.markdown(f"### 📋 {stock_code} 诊断结果")

        # 阶段判定高亮
        phase_emoji = {
            "吸筹": "🟢", "拉升": "🔴", "洗盘": "🟡", "出货": "⚫"
        }
        phase_explain = {
            "吸筹": "主力正在悄悄买入，可以开始关注",
            "拉升": "股价正在上涨趋势中",
            "洗盘": "主力在洗掉不坚定的散户，可能即将继续上涨",
            "出货": "⚠️ 主力可能在卖出，注意风险",
        }

        phase = phase_result.top_phase
        emoji = phase_emoji.get(phase, "")
        explain = phase_explain.get(phase, "")

        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); 
                     border-radius: 16px; padding: 24px; margin: 10px 0;
                     border: 1px solid #333;">
            <div style="font-size: 1.1rem; color: #aaa;">系统判定当前阶段</div>
            <div style="font-size: 2.2rem; font-weight: bold; margin: 8px 0;">
                {emoji} {phase}
            </div>
            <div style="font-size: 1rem; color: #ccc;">{explain}</div>
            <div style="font-size: 0.9rem; color: #888; margin-top: 8px;">
                置信度：{phase_result.confidence:.0f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── 关键指标速览 ──
        st.markdown("")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("收盘价",
                      f"{indicators.get('close', 0):.2f}",
                      f"{indicators.get('pct_change', 0):+.2f}%")
        with m2:
            alignment = indicators.get("ma_alignment", "N/A")
            align_text = {"bullish": "📈 多头", "bearish": "📉 空头", "neutral": "↔️ 震荡"}
            st.metric("均线趋势", align_text.get(alignment, alignment))
        with m3:
            vr = indicators.get("volume_ratio", 0)
            vr_text = "放量" if vr > 1.5 else "缩量" if vr < 0.7 else "正常"
            st.metric("量能状态", f"{vr_text}（量比{vr:.1f}）")
        with m4:
            profit = chip_summary.get("profit_ratio", 0)
            st.metric("获利盘", f"{profit:.0f}%")
        with m5:
            kdj_k = indicators.get("kdj_k", 0)
            kdj_text = "超买⚠️" if kdj_k > 80 else "超卖💡" if kdj_k < 20 else "正常"
            st.metric("KDJ状态", f"{kdj_text}（K={kdj_k:.0f}）")

        # ── K线图 ──
        st.markdown("---")
        st.markdown("### 📈 K线走势图")
        st.caption("👆 可以拖动下方时间轴缩放，悬停查看每日详细数据")
        st.plotly_chart(create_kline_chart(df, f"{stock_code} 技术分析"), use_container_width=True)

        # ── 详细分析（分标签页）──
        st.markdown("---")
        st.markdown("### 📊 详细分析")

        tab1, tab2, tab3, tab4 = st.tabs([
            "🎯 阶段判定详情",
            "⚡ 背离信号",
            "🧩 筹码分析",
            "💰 资金流向"
        ])

        with tab1:
            st.markdown("系统通过 **多维度指标综合评分**，判断股票当前最可能处于哪个阶段：")
            st.markdown("")

            col_left, col_right = st.columns([1, 1])
            with col_left:
                st.plotly_chart(create_phase_radar(phase_result), use_container_width=True)
            with col_right:
                st.markdown("#### 各阶段得分")
                for phase_name, score in sorted(
                    phase_result.all_scores.items(),
                    key=lambda x: x[1], reverse=True
                ):
                    em = phase_emoji.get(phase_name, "")
                    marker = " ← 最可能" if phase_name == phase_result.top_phase else ""
                    st.progress(min(score / 100, 1.0),
                               text=f"{em} {phase_name}：{score:.1f} 分{marker}")

                st.markdown("")
                st.markdown("**判定依据：**")
                for r in phase_result.reasons:
                    st.markdown(f"- {r}")

                st.markdown("")
                with st.expander("💡 四个阶段是什么意思？"):
                    st.markdown("""
                    - 🟢 **吸筹**：股价在低位，主力在悄悄买入建仓。特征是量温和放大、筹码从分散变集中。
                    - 🔴 **拉升**：主力开始推高股价。特征是均线多头排列、量价齐升。
                    - 🟡 **洗盘**：主力故意打压股价，把不坚定的散户"洗"出去。特征是缩量回调，但主力筹码没跑。
                    - ⚫ **出货**：主力在高位卖出套现。特征是放量滞涨、筹码从集中变分散。
                    """)

        with tab2:
            st.markdown('**什么是背离？** 简单说就是股价走势和技术指标"不同步"了，往往预示着趋势要反转。')
            st.markdown("")

            if divergence_info.get("has_top_divergence"):
                st.error("⚠️ 检测到 **顶背离** — 股价创新高但指标没跟上，可能要跌！注意风险。")
            if divergence_info.get("has_bottom_divergence"):
                st.success("💡 检测到 **底背离** — 股价创新低但指标没跟上，可能要涨！可以关注。")
            if not divergence_info.get("has_top_divergence") and \
               not divergence_info.get("has_bottom_divergence"):
                st.info("✅ 近60日未检测到明显背离信号，趋势比较健康。")

            if divergence_info.get("macd_golden_cross"):
                st.success("✅ MACD 近期出现 **金叉**（看涨信号）")
            if divergence_info.get("macd_death_cross"):
                st.warning("⚠️ MACD 近期出现 **死叉**（看跌信号）")

            signals = divergence_info.get("signals", [])
            if signals:
                st.markdown("**背离信号明细：**")
                for sig in signals:
                    st.markdown(f"- {sig['description']}（强度: {sig['strength']}）")

        with tab3:
            st.markdown("**筹码分析** 帮你判断这只股票里，赚钱的人多还是被套的人多，筹码集中在谁手里。")
            st.markdown("")

            c1, c2, c3 = st.columns(3)
            with c1:
                profit = chip_summary.get("profit_ratio", 0)
                st.metric("获利盘比例", f"{profit:.1f}%",
                         help="当前价格下，持仓赚钱的占比")
            with c2:
                loss = chip_summary.get("loss_ratio", 0)
                st.metric("套牢盘比例", f"{loss:.1f}%",
                         help="当前价格下，持仓亏钱的占比")
            with c3:
                conc = chip_summary.get("chip_concentration", 0)
                st.metric("筹码集中度", f"{conc:.1f}",
                         help="数值越高说明筹码越集中，主力控盘越强")

            st.markdown(f"- 📍 **筹码峰值价格**：{chip_summary.get('chip_peak_price', 0):.2f} 元（最多人在这个价位买入）")
            st.markdown(f"- 📍 **当前价 vs 峰值**：{chip_summary.get('current_vs_peak', 0):+.1f}%")

            with st.expander("💡 怎么看筹码数据？"):
                st.markdown("""
                - **获利盘 > 80%**：大多数人赚钱，可能有抛压
                - **套牢盘 > 80%**：大多数人在亏钱，上方压力大
                - **筹码集中度高**：筹码集中在少数人（主力）手里
                - **当前价接近峰值**：大部分人成本在这附近，可能面临解套抛压
                """)

        with tab4:
            direction = fund_summary.get("main_force_direction", "未知")
            direction_emoji = "📈" if "流入" in direction or "买入" in direction else \
                             "📉" if "流出" in direction or "卖出" in direction else "⏸️"
            st.markdown(f"### {direction_emoji} 主力方向：{direction}")

            st.plotly_chart(create_fund_flow_chart(fund_summary), use_container_width=True)

            with st.expander("💡 怎么看资金流向？"):
                st.markdown("""
                - **大单净流入为正** → 主力在买入
                - **大单净流入为负** → 主力在卖出
                - **短期（1-3天）看情绪**，**中长期（5-20天）看趋势**
                - 如果股价涨但资金持续流出，可能是主力边拉边出，要警惕
                """)

        # ── 技术指标一览表 ──
        st.markdown("---")
        with st.expander("📋 查看全部技术指标数值", expanded=False):
            tech_data = {
                "指标": ["收盘价", "开盘价", "最高价", "最低价", "涨跌幅",
                        "MA5", "MA10", "MA20", "MA60",
                        "DIF", "DEA", "MACD柱",
                        "K", "D", "J",
                        "BOLL上轨", "BOLL中轨", "BOLL下轨", "带宽",
                        "OBV", "量比", "换手率"],
                "数值": [
                    f"{indicators.get('close', 0):.2f}",
                    f"{indicators.get('open', 0):.2f}",
                    f"{indicators.get('high', 0):.2f}",
                    f"{indicators.get('low', 0):.2f}",
                    f"{indicators.get('pct_change', 0):+.2f}%",
                    f"{indicators.get('ma5', 0):.2f}",
                    f"{indicators.get('ma10', 0):.2f}",
                    f"{indicators.get('ma20', 0):.2f}",
                    f"{indicators.get('ma60', 0):.2f}",
                    f"{indicators.get('dif', 0):.4f}",
                    f"{indicators.get('dea', 0):.4f}",
                    f"{indicators.get('macd_hist', 0):.4f}",
                    f"{indicators.get('kdj_k', 0):.1f}",
                    f"{indicators.get('kdj_d', 0):.1f}",
                    f"{indicators.get('kdj_j', 0):.1f}",
                    f"{indicators.get('boll_upper', 0):.2f}",
                    f"{indicators.get('boll_mid', 0):.2f}",
                    f"{indicators.get('boll_lower', 0):.2f}",
                    f"{indicators.get('boll_width', 0):.1f}%",
                    f"{indicators.get('obv', 0):,.0f}",
                    f"{indicators.get('volume_ratio', 0):.2f}",
                    f"{indicators.get('turnover_rate', 0):.2f}%",
                ],
                "含义": ["今天的收盘价", "今天的开盘价", "今天最高价", "今天最低价", "今天涨跌百分比",
                        "5日平均价", "10日平均价", "20日平均价", "60日平均价",
                        "MACD快线", "MACD慢线", "MACD柱状线",
                        "KDJ-K值", "KDJ-D值", "KDJ-J值",
                        "布林带上轨", "布林带中轨", "布林带下轨", "布林带宽度",
                        "能量潮指标", "今量/均量", "今日换手率"],
            }
            st.dataframe(pd.DataFrame(tech_data), use_container_width=True, hide_index=True)

        # ── 风险提示 ──
        st.markdown("---")
        warnings = []
        if indicators.get("ma_alignment") == "bearish":
            warnings.append("📉 均线空头排列，整体趋势偏弱")
        if divergence_info.get("has_top_divergence"):
            warnings.append("⚠️ 存在顶背离信号，注意回调风险")
        if indicators.get("kdj_k", 0) > 80:
            warnings.append("📊 KDJ 进入超买区域，短期可能回调")
        if indicators.get("volume_ratio", 0) > 3:
            warnings.append("🔥 成交量异常放大，注意是否为主力对倒")
        if fund_summary.get("main_force_direction", "") in ["大单净流出（主力卖出）"]:
            warnings.append("💸 主力资金持续流出，谨慎操作")

        if warnings:
            st.markdown("### ⚠️ 风险提示")
            for w in warnings:
                st.warning(w)
        else:
            st.success("✅ 暂未发现明显风险信号")

        st.markdown("")
        st.caption("⚠️ 以上分析基于技术指标，仅供参考学习，不构成任何投资建议。投资有风险，入市需谨慎。")


# ──────────────────────────────────────────────
# 智能选股页面
# ──────────────────────────────────────────────
def page_screening():
    """智能选股页面 - 引导式操作"""
    st.markdown("## 🔎 智能选股")
    st.markdown("选一个策略，系统帮你从全市场筛选符合条件的股票。")
    st.markdown("")

    # ── 第 1 步：选择策略 ──
    st.markdown("##### 📌 第 1 步：选择选股策略")

    strategies = {
        "limit_up_consolidation": {
            "name": "📈 涨停回调整理",
            "icon": "📈",
            "desc": "找 3 天前涨停、最近 2 天缩量整理（成交量缩小、换手率低）的股票",
            "suit": "适合捕捉主升浪前的洗盘机会",
            "detail": """
            **筛选条件：**
            1. 3 天前（可调整）出现涨停（涨幅 ≥ 9.9%）
            2. 涨停后连续 2 天以上横盘整理，振幅 < 5%
            3. 整理期间成交量逐日萎缩
            4. 换手率低于涨停日的一半
            5. 今天还没有突破整理区间（明天可能有机会）
            """,
        },
        "bottom_breakout": {
            "name": "🚀 底部放量突破",
            "icon": "🚀",
            "desc": "找股价在低位、突然成交量放大 2 倍以上、突破 20 日均线的股票",
            "suit": "适合捕捉底部反转的机会",
            "detail": """
            **筛选条件：**
            1. 股价在近 120 天最低价的 110% 以内（还在底部区域）
            2. 最近 5 天平均成交量 > 之前 20 天均量的 2 倍（突然放量）
            3. 今天收盘价站上 20 日均线
            4. MACD 金叉或即将金叉
            """,
        },
        "vol_shrink_pullback": {
            "name": "🔄 连续缩量回调",
            "icon": "🔄",
            "desc": "找近期大涨过、然后连续 3 天以上缩量回调、换手率递减的股票",
            "suit": "适合找回调到位的买入机会",
            "detail": """
            **筛选条件：**
            1. 近 20 天内至少有一天涨幅超过 5%（有过大涨）
            2. 之后连续 3 天以上缩量回调
            3. 回调幅度不超过起涨当天的一半
            4. 换手率一天比一天低（抛压减轻）
            """,
        },
    }

    # 策略选择卡片
    selected_strategy = None
    strategy_cols = st.columns(3)

    for i, (key, info) in enumerate(strategies.items()):
        with strategy_cols[i]:
            st.markdown(f"### {info['name']}")
            st.markdown(f"*{info['desc']}*")
            st.markdown(f"👉 {info['suit']}")
            if st.button(f"选择这个策略", key=f"btn_{key}", use_container_width=True):
                selected_strategy = key

    # 用 session_state 记住选中的策略
    if selected_strategy:
        st.session_state["selected_strategy"] = selected_strategy

    current_strategy = st.session_state.get("selected_strategy", "limit_up_consolidation")

    # 显示当前选择的策略详情
    st.markdown("")
    current_info = strategies[current_strategy]
    with st.expander(f"📖 当前选择：{current_info['name']} — 查看详细筛选条件", expanded=False):
        st.markdown(current_info["detail"])

    # ── 第 2 步：开始扫描 ──
    st.markdown("")
    st.markdown("##### 📌 第 2 步：开始扫描")

    strategy_display = st.selectbox(
        "确认策略（也可以在这里切换）",
        options=list(strategies.keys()),
        index=list(strategies.keys()).index(current_strategy),
        format_func=lambda x: strategies[x]["name"],
        label_visibility="collapsed",
    )

    # 扫描结果存入 session_state，切换下拉框时不会丢失
    if st.button("🔍 开始扫描全市场", type="primary", use_container_width=True):
        with st.spinner("🔍 正在扫描全市场股票，这可能需要 1-2 分钟，请耐心等待..."):
            try:
                st.session_state["screening_results"] = run_strategy(strategy_display)
                st.session_state["screening_strategy"] = strategy_display
            except Exception as e:
                st.error(f"❌ 扫描出错：{e}")
                st.info("💡 可能是网络问题，请稍后再试。")
                return

    results = st.session_state.get("screening_results")
    if results is None:
        return

    st.markdown("")
    if not results:
        st.warning("😅 今天没有找到符合条件的股票。\n\n💡 这说明今天市场没有满足这个策略条件的标的，可以换个策略试试，或者过几天再看。")
        return

    # ── 扫描结果 ──
    st.success(f"🎉 找到 **{len(results)}** 只符合条件的股票！")
    st.markdown("")

    # 结果表格
    df_results = pd.DataFrame(results)

    # 尝试美化显示
    display_cols = []
    for col in df_results.columns:
        if col in ["code", "name", "close", "score", "pct_change", "turnover",
                   "volume_ratio", "limit_up_date", "consolidate_days",
                   "vol_shrink_ratio", "pullback_days", "pullback_ratio"]:
            display_cols.append(col)

    if display_cols:
        st.dataframe(
            df_results[display_cols] if display_cols else df_results,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.dataframe(df_results, use_container_width=True, hide_index=True)

    # ── 点击股票查看日线图 ──
    st.markdown("")
    st.markdown("### 📈 查看选中股票的日线图")
    st.caption("从下拉框选择一只筛选出来的股票，即可查看最近 60 个交易日的 K线 + 均线 + 成交量 + MACD")

    options = []
    code_to_name = {}
    for _, r in df_results.iterrows():
        code = str(r["code"]).zfill(6)
        name = str(r.get("name", "") or "")
        code_to_name[code] = name
        options.append(f"{code} {name}".strip())

    selected_label = st.selectbox(
        "选择股票查看日线图",
        options=options,
        key="screening_chart_stock",
        help="筛选结果中的股票，选中后自动绘制日线图",
    )

    if selected_label:
        selected_code = selected_label.split()[0].zfill(6)
        selected_name = code_to_name.get(selected_code, "")
        with st.spinner(f"正在加载 {selected_code} 日线数据..."):
            try:
                df_chart = fetch_stock_daily(selected_code, use_cache=True)
                if df_chart is None or df_chart.empty:
                    st.warning(f"⚠️ 没有获取到 {selected_code} 的日线数据，请稍后重试。")
                else:
                    df_chart = calc_all_indicators(df_chart.tail(60).reset_index(drop=True))
                    st.plotly_chart(
                        create_kline_chart(df_chart, f"{selected_code} {selected_name} 日线图（近 60 个交易日）"),
                        use_container_width=True,
                    )
            except Exception as e:
                st.error(f"❌ 加载 {selected_code} 日线数据失败：{e}")

    st.markdown("---")

    # 评分分布图
    if "score" in df_results.columns and len(df_results) > 0:
        st.markdown("")
        st.markdown("### 📊 评分一览")

        sorted_results = df_results.sort_values("score", ascending=True)
        fig = go.Figure(data=[go.Bar(
            x=sorted_results["score"],
            y=sorted_results.get("name", sorted_results.get("code", sorted_results.index)),
            orientation="h",
            marker_color=["#ef5350" if s >= 70 else "#FFA07A" if s >= 50 else "#95E1D3"
                          for s in sorted_results["score"]],
            text=[f"{s:.0f}分" for s in sorted_results["score"]],
            textposition="outside",
        )])
        fig.update_layout(
            title="选股评分排名（分数越高越好）",
            xaxis_title="综合评分",
            template="plotly_dark",
            height=max(300, len(sorted_results) * 40),
            margin=dict(l=120, r=60, t=50, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    # 风险提示
    st.markdown("---")
    st.warning("""
    ⚠️ **重要提醒**
    - 选出来的股票只是**技术面符合策略条件**，不代表一定会上涨
    - 建议结合个股基本面（业绩、行业）、市场整体环境综合判断
    - **不构成投资建议**，投资有风险，入市需谨慎
    """)

    # 可以对选中的股票进一步诊断
    st.markdown("### 💡 下一步：对感兴趣的股票做详细诊断")
    st.markdown("可在上方下拉框直接查看日线图，或到「🔍 个股诊断」页面做深入分析。")


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────
def main():
    page = sidebar()

    if "🏠" in page:
        page_home()
    elif "🔍" in page:
        page_diagnosis()
    elif "🔎" in page:
        page_screening()


if __name__ == "__main__":
    main()
