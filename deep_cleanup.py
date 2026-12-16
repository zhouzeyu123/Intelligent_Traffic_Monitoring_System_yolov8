import os
import shutil

def delete_file(file_path):
    try:
        if os.path.exists(file_path):
            if os.path.isfile(file_path):
                os.remove(file_path)
                print(f"[OK] 删除文件: {file_path}")
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
                print(f"[OK] 删除目录: {file_path}")
        else:
            print(f"[SKIP] 不存在: {file_path}")
    except Exception as e:
        print(f"[FAIL] 删除失败 {file_path}: {e}")

print("=" * 60)
print("智能交通监控系统 - 深度精简")
print("=" * 60)
print()

# 1. 删除YOLOv5相关配置文件
print("[1/5] 删除YOLOv5相关配置...")
yolov5_files = [
    "yolov8/models/yolov5s.yaml",
    "yolov8/models/yolov5m.yaml", 
    "yolov8/models/yolov5l.yaml",
    "yolov8/models/yolov5x.yaml",
    "yolov8/models/hub/yolov5-fpn.yaml",
    "yolov8/models/hub/yolov5-panet.yaml"
]
for f in yolov5_files:
    delete_file(f)
print()

# 2. 删除models/hub目录中其他非必要文件
print("[2/5] 删除hub目录中其他文件...")
hub_dir = "yolov8/models/hub"
if os.path.exists(hub_dir):
    for f in os.listdir(hub_dir):
        delete_file(os.path.join(hub_dir, f))
print()

# 3. 删除utils目录中的辅助脚本
print("[3/5] 删除utils目录中的辅助脚本...")
utils_files = [
    "yolov8/utils/evolve.sh",
    "yolov8/utils/google_utils.py"
]
for f in utils_files:
    delete_file(f)
print()

# 4. 删除根目录下的非必要文件
print("[4/5] 删除根目录非必要文件...")
root_files = [
    "cleanup_project.py",
    "yolov8n_attention.yaml"
]
for f in root_files:
    delete_file(f)
print()

# 5. 删除yolov8目录下的非核心文件
print("[5/5] 删除yolov8目录非核心文件...")
yolov8_files = [
    "yolov8/Dockerfile",
    "yolov8/.dockerignore",
    "yolov8/.gitattributes",
    "yolov8/.gitignore",
    "yolov8/LICENSE",
    "yolov8/README.md",
    "yolov8/tutorial.ipynb",
    "yolov8/weights/download_weights.sh",
    "yolov8/.github"
]
for f in yolov8_files:
    delete_file(f)
print()

print("=" * 60)
print("深度精简完成！")
print("=" * 60)
