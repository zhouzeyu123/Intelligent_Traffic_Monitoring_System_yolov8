# PyCharm运行YOLOv8交通监控系统指南

## 方法一：使用运行配置（推荐）

### 步骤1：配置Python解释器
1. 打开PyCharm，选择项目目录
2. 点击 `File` → `Settings` (Windows) 或 `PyCharm` → `Preferences` (Mac)
3. 导航到 `Project: Intelligent_Traffic_Monitoring_System_yolov8` → `Python Interpreter`
4. 确保选择了正确的Python解释器（Python 3.8+）
5. 如果没有合适的解释器，点击齿轮图标 → `Add...` → 选择 `System Interpreter` 或创建新的虚拟环境

### 步骤2：安装依赖
1. 打开PyCharm的终端（底部工具栏的 `Terminal` 标签）
2. 运行以下命令安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. 或者使用国内镜像加速：
   ```bash
   pip install -r requirements.txt -i https://pypi.mirrors.ustc.edu.cn/simple/
   ```

### 步骤3：创建运行配置
1. 点击右上角的 `Add Configuration...`
2. 点击 `+` 按钮，选择 `Python`
3. 配置如下：
   - **Name**: `YOLOv8 Traffic Monitoring`
   - **Script path**: 选择 `main.py`
   - **Parameters**: `--skip-lane-marking`
   - **Working directory**: `d:\Intelligent_Traffic_Monitoring_System_yolov8`
4. 点击 `OK` 保存

### 步骤4：运行项目
1. 点击右上角的绿色运行按钮 ▶️
2. 或使用快捷键 `Shift + F10`
3. 查看控制台输出

## 方法二：直接运行main.py

### 步骤1：打开main.py
1. 在项目浏览器中找到 `main.py`
2. 右键点击 `main.py`
3. 选择 `Modify Run Configuration...`

### 步骤2：添加参数
在 `Parameters` 字段中输入：
```
--skip-lane-marking
```

### 步骤3：运行
右键点击 `main.py` → `Run 'main'`

## 方法三：使用终端运行

1. 在PyCharm底部打开 `Terminal` 标签
2. 运行以下命令：
   ```bash
   python main.py --skip-lane-marking
   ```

## 可选参数说明

| 参数 | 说明 | 示例 |
|------|------|------|
| `--skip-lane-marking` | 跳过车道标记步骤 | `--skip-lane-marking` |
| `--view-img` | 显示实时检测结果 | `--view-img` |
| `--source` | 指定输入视频 | `--source test.mp4` |
| `--weights` | 指定权重文件 | `--weights best.pt` |
| `--conf-thres` | 置信度阈值 | `--conf-thres 0.5` |
| `--iou-thres` | IOU阈值 | `--iou-thres 0.5` |
| `--output` | 输出目录 | `--output test_out` |

## 运行示例

### 基本运行（跳过车道标记）
```
--skip-lane-marking
```

### 带GUI运行（实时显示）
```
--view-img --skip-lane-marking
```

### 处理自定义视频
```
--source your_video.mp4 --skip-lane-marking
```

### 调整检测参数
```
--conf-thres 0.6 --iou-thres 0.5 --skip-lane-marking
```

## 常见问题解决

### 问题1：找不到模块
**错误**: `ModuleNotFoundError: No module named 'ultralytics'`

**解决方案**:
```bash
pip install ultralytics
```

### 问题2：CUDA相关错误
**错误**: CUDA相关错误

**解决方案**:
- 确保安装了正确版本的PyTorch
- 或使用CPU版本：`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

### 问题3：OpenCV错误
**错误**: `ImportError: DLL load failed`

**解决方案**:
```bash
pip uninstall opencv-python
pip install opencv-python
```

### 问题4：GUI不显示
**错误**: GUI窗口不显示

**解决方案**:
- 确保在本地运行PyCharm（不是远程SSH）
- 检查是否安装了必要的GUI依赖

## 查看运行结果

运行完成后，检查以下文件：
1. **counter.txt** - 车辆计数结果
2. **test_out/** - 输出目录（包含处理后的视频）
3. **frame_*.jpg** - 处理后的帧图像

## 快速测试

在PyCharm终端运行：
```bash
python test_simple.py
```
这会测试YOLOv8是否正常工作。

## 完整运行流程

1. 安装依赖：`pip install -r requirements.txt`
2. 测试环境：`python test_simple.py`
3. 运行主程序：`python main.py --skip-lane-marking`
4. 查看结果：打开 `counter.txt` 文件

## 注意事项

1. 首次运行会自动下载YOLOv8权重文件
2. 确保有足够的磁盘空间
3. 处理视频可能需要较长时间
4. 建议使用GPU加速（如果可用）