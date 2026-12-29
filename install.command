#!/bin/bash
# 股票分析助手 - 首次安装脚本（Mac 双击运行）

cd "$(dirname "$0")" || exit 1

echo "=========================================="
echo "  股票分析助手 - 环境安装"
echo "=========================================="
echo ""

# 检查 Python 3
if command -v python3 >/dev/null 2>&1; then
    PY_VERSION=$(python3 -c 'import sys; print("%d.%d" % (sys.version_info[0], sys.version_info[1]))')
    echo "检测到 Python $PY_VERSION"
else
    echo "❌ 未检测到 Python 3，请先安装 Python 3.10+：https://www.python.org/downloads/"
    read -r -p "按回车键退出..." _
    exit 1
fi

PY_MAJOR=$(python3 -c 'import sys; print(sys.version_info[0])')
PY_MINOR=$(python3 -c 'import sys; print(sys.version_info[1])')
if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    echo "❌ Python 版本过低（需要 3.10+），当前为 $PY_VERSION"
    read -r -p "按回车键退出..." _
    exit 1
fi

# 创建虚拟环境
if [ ! -d "venv" ]; then
    echo ""
    echo "📦 正在创建虚拟环境 venv ..."
    python3 -m venv venv || {
        echo "❌ 创建虚拟环境失败"
        read -r -p "按回车键退出..." _
        exit 1
    }
else
    echo ""
    echo "✅ 虚拟环境 venv 已存在，跳过创建"
fi

VENV_PY="venv/bin/python"
echo ""
echo "📥 正在安装依赖（可能需要 2-5 分钟）..."
"$VENV_PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip -q
"$VENV_PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt pytest || {
    echo "❌ 依赖安装失败，请检查网络连接后重试"
    read -r -p "按回车键退出..." _
    exit 1
}

echo ""
echo "=========================================="
echo "✅ 安装完成"
echo "   接下来双击「启动分析系统.command」即可使用"
echo "=========================================="
echo ""
read -r -p "按回车键关闭窗口..." _
