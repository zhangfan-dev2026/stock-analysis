"""
启动器 - 启动 Streamlit 服务并自动打开浏览器
"""
import subprocess
import sys
import os
import time
import webbrowser
import socket
import signal

def find_free_port():
    """找一个可用的端口"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]

def wait_for_server(port, timeout=30):
    """等待服务器启动"""
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection(('localhost', port), timeout=1):
                return True
        except (ConnectionRefusedError, OSError):
            time.sleep(0.5)
    return False

def main():
    # 获取项目根目录
    if getattr(sys, 'frozen', False):
        # PyInstaller 打包后的路径
        base_dir = os.path.dirname(sys.executable)
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    
    os.chdir(base_dir)
    
    # 确保项目根目录在路径中
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    
    app_path = os.path.join(base_dir, 'web', 'app.py')
    
    if not os.path.exists(app_path):
        print(f"错误：找不到应用文件 {app_path}")
        print("请确保 web/app.py 文件存在")
        input("按回车键退出...")
        sys.exit(1)
    
    # 找可用端口
    port = find_free_port()
    
    print("=" * 50)
    print("  📊 股票分析助手")
    print("=" * 50)
    print(f"\n  正在启动服务（端口 {port}）...")
    print(f"  浏览器会自动打开，如果没有请手动访问：")
    print(f"  http://localhost:{port}")
    print(f"\n  按 Ctrl+C 停止服务")
    print("=" * 50)
    
    # 启动 Streamlit
    cmd = [
        sys.executable, '-m', 'streamlit', 'run', app_path,
        '--server.port', str(port),
        '--server.address', 'localhost',
        '--server.headless', 'true',
        '--browser.gatherUsageStats', 'false',
        '--theme.primaryColor', '#FF4B4B',
        '--theme.backgroundColor', '#FFFFFF',
        '--theme.secondaryBackgroundColor', '#F0F2F6',
        '--theme.textColor', '#262730',
    ]
    
    # 延迟打开浏览器
    def open_browser():
        if wait_for_server(port):
            webbrowser.open(f'http://localhost:{port}')
    
    import threading
    timer = threading.Timer(2, open_browser)
    timer.daemon = True
    timer.start()
    
    try:
        process = subprocess.Popen(cmd)
        process.wait()
    except KeyboardInterrupt:
        print("\n\n正在关闭服务...")
        if 'process' in locals():
            process.terminate()
            process.wait(timeout=5)
        print("已关闭。")

if __name__ == '__main__':
    main()
