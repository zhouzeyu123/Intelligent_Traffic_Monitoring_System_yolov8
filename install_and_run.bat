@echo off
chcp 65001 >nul
echo ========================================
echo YOLOv8交通监控系统 - 一键安装运行
echo ========================================
echo.

echo [步骤1] 检查Python版本...
python --version
echo.

echo [步骤2] 安装依赖包...
echo 这可能需要几分钟，请耐心等待...
echo.
pip install ultralytics opencv-python torch torchvision numpy matplotlib PyYAML scipy pillow tqdm tensorboard -i https://pypi.mirrors.ustc.edu.cn/simple/
echo.

echo [步骤3] 验证安装...
python verify_environment.py
echo.

echo [步骤4] 运行主程序...
echo 开始处理视频...
echo.
python main.py --skip-lane-marking
echo.

echo ========================================
echo 运行完成！
echo ========================================
echo.
echo 查看结果：
echo   - counter.txt : 车辆计数结果
echo   - test_out/   : 输出目录
echo.

pause