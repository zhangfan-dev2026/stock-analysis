#!/bin/bash
# 股票分析助手 - 启动脚本（Mac 双击运行）

cd "$(dirname "$0")" || exit 1

echo "=========================================="
echo "  股票分析助手 - 启动中"
echo "=========================================="
echo ""

if [ ! -d "venv" ]; then
    echo "❌ 尚未安装环境，请先双击「install.command」完成首次安装"
    osascript -e 'display alert "股票分析系统" message "尚未安装运行环境，请先双击 install.command 完成首次安装。"' >/dev/null 2>&1 &
    read -r -p "按回车键退出..." _
    exit 1
fi

VENV_PY="venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "❌ 虚拟环境不完整，请重新双击「install.command」"
    osascript -e 'display alert "股票分析系统" message "虚拟环境不完整，请重新双击 install.command。"' >/dev/null 2>&1 &
    read -r -p "按回车键退出..." _
    exit 1
fi

echo "🚀 正在启动服务并打开浏览器（按 Ctrl+C 可停止）..."
echo ""
"$VENV_PY" launcher.py
CODE=$?
if [ "$CODE" -ne 0 ]; then
    echo ""
    echo "❌ 启动失败（退出码 $CODE）"
    osascript -e "display alert \"股票分析系统\" message \"启动失败（退出码 $CODE），请查看终端窗口提示。\"" >/dev/null 2>&1 &
    read -r -p "按回车键退出..." _
fi
exit "$CODE"
