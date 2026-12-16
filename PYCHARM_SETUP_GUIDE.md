# PyCharm本地配置完整指南

## 第一步：配置Python解释器

### 1.1 打开设置
1. 在PyCharm中，点击 `File` → `Settings` (或按 `Ctrl + Alt + S`)
2. 导航到 `Project: Intelligent_Traffic_Monitoring_System_yolov8` → `Python Interpreter`

### 1.2 添加新的Python解释器
1. 点击右上角的 **齿轮图标** → `Add...`
2. 选择 `New Environment`
3. 配置如下：
   - **Location**: `D:\Intelligent_Traffic_Monitoring_System_yolov8\venv_new`
   - **Base interpreter**: 选择 `Python 3.12` (重要！必须使用Python 3.8+)
   - 勾选 `Inherit global site-packages`
4. 点击 `OK` 创建虚拟环境

### 1.3 如果找不到Python 3.12
1. 点击 `Add Interpreter` → `Add Local Interpreter`
2. 选择 `System Interpreter`
3. 点击 `...` 浏览按钮
4. 找到Python 3.12的安装路径：
   - 通常在：`C:\Users\你的用户名\AppData\Local\Programs\Python\Python312\python.exe`
   - 或：`C:\Python312\python.exe`

---

## 第二步：安装依赖包

### 2.1 打开PyCharm终端
点击底部工具栏的 `Terminal` 标签

### 2.2 安装依赖
在终端中运行以下命令：

```bash
pip install ultralytics opencv-python torch torchvision numpy matplotlib PyYAML scipy tensorboard tqdm pillow
```

或使用requirements.txt：

```bash
pip install -r requirements.txt
```

### 2.3 使用国内镜像加速（推荐）
```bash
pip install -r requirements.txt -i https://pypi.mirrors.ustc.edu.cn/simple/
```

---

## 第三步：验证安装

### 3.1 创建测试文件
在项目根目录创建 `test_install.py` 文件：

```python
import sys
print(f"Python版本: {sys.version}")

try:
    from ultralytics import YOLO
    print("✓ ultralytics 安装成功")
    
    import cv2
    print(f"✓ OpenCV 版本: {cv2.__version__}")
    
    import torch
    print(f"✓ PyTorch 版本: {torch.__version__}")
    
    import numpy
    print(f"✓ NumPy 版本: {numpy.__version__}")
    
    print("\n所有依赖安装成功！")
except ImportError as e:
    print(f"✗ 导入错误: {e}")
```

### 3.2 运行测试
在PyCharm终端运行：
```bash
python test_install.py
```

---

## 第四步：运行主程序

### 方法一：使用运行配置（推荐）

1. 点击右上角 `Add Configuration...`
2. 点击 `+` → 选择 `Python`
3. 配置：
   - **Name**: `YOLOv8 Traffic Monitoring`
   - **Script path**: 选择 `main.py`
   - **Parameters**: `--skip-lane-marking`
   - **Working directory**: `D:\Intelligent_Traffic_Monitoring_System_yolov8`
4. 点击 `OK`
5. 点击绿色运行按钮 ▶️ 或按 `Shift + F10`

### 方法二：直接运行

在PyCharm终端运行：
```bash
python main.py --skip-lane-marking
```

---

## 第五步：查看运行结果

### 5.1 输出文件
运行完成后，检查以下文件：

1. **counter.txt** - 车辆计数结果
   ```
   up:[35, 0, 2]
   down:[39, 0, 2]
   ```

2. **test_out/** - 输出目录
   - 包含处理后的视频

3. **frame_*.jpg** - 处理后的帧图像

### 5.2 在PyCharm中查看
- 在项目浏览器中双击文件即可查看

---

## 常见问题解决

### 问题1：找不到ultralytics模块
```
ModuleNotFoundError: No module named 'ultralytics'
```

**解决方案**：
```bash
pip install ultralytics
```

### 问题2：Python版本太低
```
ERROR: No matching distribution found for ultralytics
```

**解决方案**：
- ultralytics需要Python 3.8+
- 在设置中更换Python解释器为Python 3.8或更高版本

### 问题3：OpenCV导入错误
```
ImportError: DLL load failed
```

**解决方案**：
```bash
pip uninstall opencv-python
pip install opencv-python
```

### 问题4：CUDA相关错误
**解决方案**：
- 安装CPU版本的PyTorch：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

---

## 快速启动命令

### 基本运行
```bash
python main.py --skip-lane-marking
```

### 带GUI运行
```bash
python main.py --view-img --skip-lane-marking
```

### 处理自定义视频
```bash
python main.py --source your_video.mp4 --skip-lane-marking
```

### 调整检测参数
```bash
python main.py --conf-thres 0.6 --iou-thres 0.5 --skip-lane-marking
```

---

## 项目结构

```
Intelligent_Traffic_Monitoring_System_yolov8/
├── main.py              # 主程序
├── best.pt              # YOLOv8权重文件
├── test.mp4             # 测试视频
├── requirements.txt     # 依赖列表
├── counter.txt          # 计数结果（运行后生成）
├── test_out/            # 输出目录（运行后生成）
├── deep_sort/           # DeepSort跟踪算法
├── counter/             # 计数器模块
└── venv_new/            # 虚拟环境（需要创建）
```

---

## 完整运行流程

1. **配置Python解释器**（Python 3.8+）
2. **安装依赖**：`pip install -r requirements.txt`
3. **测试环境**：`python test_install.py`
4. **运行主程序**：`python main.py --skip-lane-marking`
5. **查看结果**：打开 `counter.txt`

---

## 注意事项

1. **Python版本**：必须使用Python 3.8或更高版本
2. **首次运行**：会自动下载YOLOv8权重文件
3. **处理时间**：视频处理可能需要几分钟
4. **GPU加速**：如果有NVIDIA显卡，安装CUDA版本的PyTorch可加速

---

## 技术支持

如果遇到问题：
1. 检查Python版本是否正确
2. 确认所有依赖已安装
3. 查看PyCharm控制台的错误信息
4. 尝试重新创建虚拟环境