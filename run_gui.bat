@echo off

echo 正在安装依赖...
python -m pip install -r requirements.txt

if %errorlevel% neq 0 (
    echo 依赖安装失败，请检查网络连接和Python环境
    pause
    exit /b 1
)

echo 依赖安装成功，开始运行YOLOv8交通监控系统（带GUI）...
echo 注意：第一次运行会自动下载YOLOv8权重文件

echo 运行测试脚本...
python test_simple.py

if %errorlevel% neq 0 (
    echo 测试脚本运行失败
    pause
    exit /b 1
)

echo 测试通过，开始运行主程序（带GUI）...
echo 启用交互式车道标记和实时显示功能...
python main.py --view-img

if %errorlevel% neq 0 (
    echo 主程序运行失败
    pause
    exit /b 1
)

echo 程序运行完成！
pause