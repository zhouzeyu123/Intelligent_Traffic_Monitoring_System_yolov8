@echo off

rem 设置Python版本为3.12
set PYTHON_EXE=py -3.12

rem 检查Python版本
echo 检查Python版本...
%PYTHON_EXE% --version

rem 检查并安装依赖
echo 检查并安装依赖...
%PYTHON_EXE% -m pip install --upgrade pip
%PYTHON_EXE% -m pip install -r requirements_new.txt

rem 运行环境检查
echo 运行环境检查...
%PYTHON_EXE% check_env.py

rem 运行项目（跳过车道标记步骤）
echo 运行项目...
%PYTHON_EXE% main.py --skip-lane-marking

rem 显示结果
echo 项目运行完成！
echo 请查看生成的文件和结果。
pause
