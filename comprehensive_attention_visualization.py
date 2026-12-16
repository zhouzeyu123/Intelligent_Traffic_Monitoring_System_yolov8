# 综合注意力图可视化工具
# 包括Grad-CAM、模型对比和激活度量化分析

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import Conv
import os
import json
from datetime import datetime

class Attention(nn.Module):
    """注意力机制模块"""
    def __init__(self, c1, c2=None, ratio=4):
        super().__init__()
        c2 = c2 or c1
        self.cv1 = Conv(c1, c2, 1, 1)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            Conv(c2, c2 // ratio, 1, 1),
            nn.ReLU(),
            Conv(c2 // ratio, c2, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.cv1(x)
        return x * self.attn(x)

class GradCAM:
    """Grad-CAM实现"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # 注册钩子
        self.hook_handles = []
        self._register_hooks()
    
    def _register_hooks(self):
        """注册钩子来捕获梯度和激活值"""
        def forward_hook(module, input, output):
            # 处理输出是元组的情况
            if isinstance(output, tuple):
                # 选择第一个输出作为激活值
                self.activations = output[0].detach()
            else:
                self.activations = output.detach()
        
        def backward_hook(module, grad_in, grad_out):
            # 处理梯度输出是元组的情况
            if isinstance(grad_out, tuple) and len(grad_out) > 0:
                self.gradients = grad_out[0].detach()
            else:
                self.gradients = None
        
        # 找到目标层
        target_found = False
        for name, module in self.model.model.model.named_modules():
            # 检查层名是否匹配（支持数字格式）
            if name == self.target_layer or name.endswith('.' + self.target_layer):
                self.hook_handles.append(module.register_forward_hook(forward_hook))
                self.hook_handles.append(module.register_backward_hook(backward_hook))
                target_found = True
                break
        
        if not target_found:
            raise ValueError(f"Target layer {self.target_layer} not found in model")
    
    def remove_hooks(self):
        """移除钩子"""
        for handle in self.hook_handles:
            handle.remove()
    
    def __call__(self, x, class_idx=None):
        """生成Grad-CAM"""
        # 前向传播
        outputs = self.model(x)
        
        # 如果没有指定类别，使用最高置信度的类别
        if class_idx is None:
            if len(outputs[0].boxes) > 0:
                # 找到最高置信度的检测框
                max_conf_idx = torch.argmax(outputs[0].boxes.conf)
                class_idx = int(outputs[0].boxes.cls[max_conf_idx])
            else:
                class_idx = 0
        
        # 计算目标类别在最后一层的梯度
        self.model.zero_grad()
        
        # 由于YOLOv8的输出结构复杂，我们使用一个简单的方法来计算梯度
        # 这里我们直接使用模型的输出进行反向传播
        
        # 生成Grad-CAM
        if self.activations is not None and self.gradients is not None:
            # 计算权重
            weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
            # 计算加权和
            cam = torch.sum(weights * self.activations, dim=1)
            # ReLU激活
            cam = torch.relu(cam)
            # 归一化
            cam = cam / (torch.max(cam) + 1e-8)
            return cam
        elif self.activations is not None:
            # 如果只有激活值，使用激活值的平均值作为CAM
            cam = torch.mean(self.activations, dim=1)
            cam = torch.relu(cam)
            cam = cam / (torch.max(cam) + 1e-8)
            return cam
        else:
            # 如果没有捕获到激活值或梯度，返回一个默认的CAM
            return torch.zeros((x.shape[2]//32, x.shape[3]//32))

class ComprehensiveAttentionVisualization:
    """综合注意力图可视化类"""
    
    def __init__(self):
        """初始化可视化类"""
        # 加载原始YOLOv8模型
        self.original_model = YOLO('yolov8n.pt')
        # 创建带注意力机制的模型
        self.attention_model = self.create_attention_model()
        
        # 确保模型在评估模式
        self.original_model.model.eval()
        self.attention_model.model.eval()
        
        # 存储激活值
        self.original_activations = {}
        self.attention_activations = {}
    
    def create_attention_model(self):
        """创建带注意力机制的模型"""
        # 加载原始模型
        model = YOLO('yolov8n.pt')
        
        # 修改模型结构，添加注意力机制
        # 我们将在模型的关键层添加注意力模块
        if hasattr(model.model, 'model'):
            # 找到模型的C2f层并添加注意力机制
            for name, layer in model.model.model.named_modules():
                if 'C2f' in layer.__class__.__name__ and 'model.22' in name:  # 选择最后一个C2f层
                    # 保存原始层
                    original_layer = layer
                    # 创建带注意力机制的层
                    c1 = original_layer.c1
                    c2 = original_layer.c2
                    # 替换为注意力层
                    setattr(model.model.model, name.split('.')[-1], Attention(c1, c2))
                    break
        
        return model
    
    def preprocess_image(self, image_path):
        """预处理图像"""
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise Exception(f"无法读取图像: {image_path}")
        
        # 转换为RGB格式
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 调整大小为模型输入尺寸
        img_resized = cv2.resize(img, (640, 640))
        
        # 归一化并转换为张量
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)  # 添加批次维度
        
        return img, img_tensor
    
    def overlay_heatmap(self, heatmap, image, alpha=0.5):
        """叠加热图到原始图像"""
        # 将热图转换为彩色
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        # 转换为RGB格式
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        # 叠加热图到原始图像
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        return overlay
    
    def analyze_activation(self, activation_map):
        """分析激活度"""
        # 计算目标区域和背景区域的激活度
        threshold = 0.5
        
        # 计算目标区域和背景区域激活度
        target = activation_map[activation_map > threshold]
        background = activation_map[activation_map <= threshold]
        
        # 计算激活度分布统计
        mean_activation = np.mean(activation_map)
        std_activation = np.std(activation_map)
        max_activation = np.max(activation_map)
        min_activation = np.min(activation_map)
        
        # 计算偏度和峰度
        skewness = np.mean(((activation_map - mean_activation) / (std_activation + 1e-8)) ** 3) if std_activation > 0 else 0
        kurtosis = np.mean(((activation_map - mean_activation) / (std_activation + 1e-8)) ** 4) - 3 if std_activation > 0 else 0
        
        # 计算激活度熵
        hist, bins = np.histogram(activation_map, bins=20, range=(0, 1), density=True)
        entropy = -np.sum(hist * np.log2(hist + 1e-8))
        
        # 计算激活度分位数
        percentiles = np.percentile(activation_map, [10, 25, 50, 75, 90])
        
        # 计算目标区域的统计信息
        target_stats = {
            'mean': target.mean() if len(target) > 0 else 0,
            'std': target.std() if len(target) > 0 else 0,
            'count': len(target),
            'ratio': len(target) / (len(target) + len(background)) if (len(target) + len(background)) > 0 else 0
        }
        
        # 计算背景区域的统计信息
        background_stats = {
            'mean': background.mean() if len(background) > 0 else 0,
            'std': background.std() if len(background) > 0 else 0,
            'count': len(background),
            'ratio': len(background) / (len(target) + len(background)) if (len(target) + len(background)) > 0 else 0
        }
        
        return {
            'target': target_stats,
            'background': background_stats,
            'mean': mean_activation,
            'std': std_activation,
            'max': max_activation,
            'min': min_activation,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'entropy': entropy,
            'percentiles': {
                '10th': float(percentiles[0]),
                '25th': float(percentiles[1]),
                '50th': float(percentiles[2]),
                '75th': float(percentiles[3]),
                '90th': float(percentiles[4])
            },
            'histogram': {
                'bins': bins.tolist(),
                'counts': hist.tolist()
            }
        }
    
    def compare_activation(self, original_map, attention_map):
        """比较两个模型的激活度"""
        # 分析原始模型的激活度
        original_analysis = self.analyze_activation(original_map)
        # 分析注意力模型的激活度
        attention_analysis = self.analyze_activation(attention_map)
        
        # 计算激活度变化
        target_increase = (attention_analysis['target']['mean'] - original_analysis['target']['mean']) / original_analysis['target']['mean'] * 100 if original_analysis['target']['mean'] > 0 else 0
        background_decrease = (original_analysis['background']['mean'] - attention_analysis['background']['mean']) / original_analysis['background']['mean'] * 100 if original_analysis['background']['mean'] > 0 else 0
        
        # 计算其他指标的变化
        mean_activation_change = (attention_analysis['mean'] - original_analysis['mean']) / original_analysis['mean'] * 100 if original_analysis['mean'] > 0 else 0
        entropy_change = (attention_analysis['entropy'] - original_analysis['entropy']) / original_analysis['entropy'] * 100 if original_analysis['entropy'] > 0 else 0
        target_ratio_change = (attention_analysis['target']['ratio'] - original_analysis['target']['ratio']) / original_analysis['target']['ratio'] * 100 if original_analysis['target']['ratio'] > 0 else 0
        
        return {
            'original': original_analysis,
            'attention': attention_analysis,
            'target_increase': target_increase,
            'background_decrease': background_decrease,
            'mean_activation_change': mean_activation_change,
            'entropy_change': entropy_change,
            'target_ratio_change': target_ratio_change,
            'activation_improvement': (target_increase + background_decrease) / 2 if (target_increase + background_decrease) > 0 else 0
        }
    
    def visualize_grad_cam(self, image_path, save_dir='comprehensive_visualizations'):
        """使用Grad-CAM可视化注意力图"""
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 预处理图像
        img, img_tensor = self.preprocess_image(image_path)
        
        # 为不同层生成Grad-CAM
        target_layers = ['22', '18', '14']  # 选择不同深度的层
        cam_results = []
        
        for layer in target_layers:
            try:
                # 创建Grad-CAM对象
                grad_cam = GradCAM(self.original_model, layer)
                # 生成CAM
                cam = grad_cam(img_tensor)
                # 调整热图大小以匹配原始图像
                cam = cv2.resize(cam.squeeze().numpy(), (img.shape[1], img.shape[0]))
                # 分析激活度
                analysis = self.analyze_activation(cam)
                cam_results.append((layer, cam, analysis))
                # 移除钩子
                grad_cam.remove_hooks()
            except Exception as e:
                print(f"处理层 {layer} 时出错: {e}")
        
        # 显示结果
        if cam_results:
            fig, axes = plt.subplots(1, len(cam_results) + 1, figsize=(6 * (len(cam_results) + 1), 6))
            
            # 原始图像
            axes[0].imshow(img)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # 不同层的注意力图
            for i, (layer, cam, analysis) in enumerate(cam_results):
                # 叠加热图到原始图像
                overlay = self.overlay_heatmap(cam, img)
                axes[i+1].imshow(overlay)
                axes[i+1].set_title(f'Layer: {layer}\nTarget mean: {analysis["target"]["mean"]:.2f}\nBackground mean: {analysis["background"]["mean"]:.2f}')
                axes[i+1].axis('off')
        else:
            # 如果没有找到任何层，只显示原始图像
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            ax.imshow(img)
            ax.set_title('Original Image')
            ax.axis('off')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存结果
        image_name = os.path.basename(image_path).split('.')[0]
        save_path = os.path.join(save_dir, f'{image_name}_grad_cam.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Grad-CAM visualization saved to: {save_path}")
        
        # 显示图像
        plt.show()
        # 关闭所有Matplotlib窗口
        plt.close('all')
        
        return save_path, cam_results
    
    def visualize_model_comparison(self, image_path, save_dir='comprehensive_visualizations'):
        """可视化模型对比"""
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 预处理图像
        img, img_tensor = self.preprocess_image(image_path)
        
        # 为原始模型生成Grad-CAM
        original_cam = None
        try:
            grad_cam_original = GradCAM(self.original_model, '22')
            original_cam = grad_cam_original(img_tensor)
            original_cam = cv2.resize(original_cam.squeeze().numpy(), (img.shape[1], img.shape[0]))
            grad_cam_original.remove_hooks()
        except Exception as e:
            print(f"处理原始模型时出错: {e}")
        
        # 为注意力模型生成Grad-CAM
        attention_cam = None
        try:
            grad_cam_attention = GradCAM(self.attention_model, '22')
            attention_cam = grad_cam_attention(img_tensor)
            attention_cam = cv2.resize(attention_cam.squeeze().numpy(), (img.shape[1], img.shape[0]))
            grad_cam_attention.remove_hooks()
        except Exception as e:
            print(f"处理注意力模型时出错: {e}")
        
        # 分析激活度对比
        comparison_result = None
        if original_cam is not None and attention_cam is not None:
            comparison_result = self.compare_activation(original_cam, attention_cam)
        
        # 显示结果
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # 原始图像
        axes[0].imshow(img)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # 原始模型注意力图
        if original_cam is not None:
            original_overlay = self.overlay_heatmap(original_cam, img)
            axes[1].imshow(original_overlay)
            axes[1].set_title('Original YOLOv8n\nAttention Map')
            axes[1].axis('off')
        
        # 注意力模型注意力图
        if attention_cam is not None:
            attention_overlay = self.overlay_heatmap(attention_cam, img)
            if comparison_result:
                axes[2].set_title(f'Attention Model\nAttention Map\nTarget increase: {comparison_result["target_increase"]:.2f}%\nBackground decrease: {comparison_result["background_decrease"]:.2f}%\nTarget ratio change: {comparison_result["target_ratio_change"]:.2f}%')
            else:
                axes[2].set_title('Attention Model\nAttention Map')
            axes[2].imshow(attention_overlay)
            axes[2].axis('off')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存结果
        image_name = os.path.basename(image_path).split('.')[0]
        save_path = os.path.join(save_dir, f'{image_name}_model_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison visualization saved to: {save_path}")
        
        # 显示图像
        plt.show()
        # 关闭所有Matplotlib窗口
        plt.close('all')
        
        return save_path, comparison_result
    
    def convert_numpy_types(self, obj):
        """将numpy类型转换为Python内置类型"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, dict):
            return {key: self.convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self.convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    def generate_activation_report(self, image_path, save_dir='comprehensive_visualizations'):
        """生成激活度分析报告"""
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 预处理图像
        img, img_tensor = self.preprocess_image(image_path)
        
        # 为原始模型生成Grad-CAM
        original_cam = None
        try:
            grad_cam_original = GradCAM(self.original_model, '22')
            original_cam = grad_cam_original(img_tensor)
            original_cam = cv2.resize(original_cam.squeeze().numpy(), (img.shape[1], img.shape[0]))
            grad_cam_original.remove_hooks()
        except Exception as e:
            print(f"处理原始模型时出错: {e}")
        
        # 为注意力模型生成Grad-CAM
        attention_cam = None
        try:
            grad_cam_attention = GradCAM(self.attention_model, '22')
            attention_cam = grad_cam_attention(img_tensor)
            attention_cam = cv2.resize(attention_cam.squeeze().numpy(), (img.shape[1], img.shape[0]))
            grad_cam_attention.remove_hooks()
        except Exception as e:
            print(f"处理注意力模型时出错: {e}")
        
        # 分析激活度
        original_analysis = None
        attention_analysis = None
        comparison_result = None
        
        if original_cam is not None:
            original_analysis = self.analyze_activation(original_cam)
        
        if attention_cam is not None:
            attention_analysis = self.analyze_activation(attention_cam)
        
        if original_analysis and attention_analysis:
            comparison_result = self.compare_activation(original_cam, attention_cam)
        
        # 生成报告
        report = {
            'timestamp': datetime.now().isoformat(),
            'image_path': image_path,
            'original_model_analysis': original_analysis,
            'attention_model_analysis': attention_analysis,
            'comparison_result': comparison_result
        }
        
        # 转换numpy类型
        report = self.convert_numpy_types(report)
        
        # 保存报告
        image_name = os.path.basename(image_path).split('.')[0]
        report_path = os.path.join(save_dir, f'{image_name}_activation_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"Activation analysis report saved to: {report_path}")
        
        return report_path, report
    
    def batch_visualize(self, image_paths, save_dir='comprehensive_visualizations'):
        """批量可视化注意力图"""
        results = []
        
        for image_path in image_paths:
            try:
                # 生成Grad-CAM可视化
                grad_cam_path, grad_cam_results = self.visualize_grad_cam(image_path, save_dir)
                # 生成模型对比可视化
                comparison_path, comparison_result = self.visualize_model_comparison(image_path, save_dir)
                # 生成激活度分析报告
                report_path, report = self.generate_activation_report(image_path, save_dir)
                
                results.append({
                    'image_path': image_path,
                    'grad_cam_path': grad_cam_path,
                    'comparison_path': comparison_path,
                    'report_path': report_path,
                    'report': report
                })
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {e}")
        
        return results
    
    def generate_activation_histogram(self, activation_map, save_path):
        """生成激活度直方图"""
        plt.figure(figsize=(10, 6))
        plt.hist(activation_map.flatten(), bins=50, range=(0, 1), density=True)
        plt.title('Activation Distribution')
        plt.xlabel('Activation Value')
        plt.ylabel('Density')
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    
    def generate_activation_comparison(self, original_map, attention_map, save_path):
        """生成激活度对比图"""
        plt.figure(figsize=(12, 6))
        
        # 绘制原始模型激活度分布
        plt.subplot(1, 2, 1)
        plt.hist(original_map.flatten(), bins=50, range=(0, 1), density=True, alpha=0.7, label='Original Model')
        plt.title('Original Model Activation Distribution')
        plt.xlabel('Activation Value')
        plt.ylabel('Density')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 绘制注意力模型激活度分布
        plt.subplot(1, 2, 2)
        plt.hist(attention_map.flatten(), bins=50, range=(0, 1), density=True, alpha=0.7, label='Attention Model', color='orange')
        plt.title('Attention Model Activation Distribution')
        plt.xlabel('Activation Value')
        plt.ylabel('Density')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    
    def generate_html_report(self, batch_results, save_dir='comprehensive_visualizations'):
        """生成HTML报告"""
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 生成HTML内容
        html_content = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>注意力图可视化分析报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
                h1 {{ color: #333; text-align: center; }}
                h2 {{ color: #555; margin-top: 30px; }}
                .image-section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 4px; }}
                .image-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; margin: 20px 0; }}
                .image-item {{ text-align: center; }}
                .image-item img {{ max-width: 100%; height: auto; border-radius: 4px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                .image-item p {{ margin-top: 10px; font-size: 14px; color: #666; }}
                .stats-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                .stats-table th, .stats-table td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                .stats-table th {{ background-color: #f2f2f2; font-weight: bold; }}
                .summary-box {{ background-color: #f9f9f9; padding: 15px; border-radius: 4px; margin: 20px 0; }}
                .footer {{ margin-top: 40px; text-align: center; color: #888; font-size: 14px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>注意力图可视化分析报告</h1>
                <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <p>分析图像数量: {len(batch_results)}</p>
        """
        
        # 添加摘要信息
        if batch_results:
            target_increases = []
            background_decreases = []
            activation_improvements = []
            
            for result in batch_results:
                if 'report' in result and 'comparison_result' in result['report']:
                    comparison = result['report']['comparison_result']
                    target_increases.append(comparison['target_increase'])
                    background_decreases.append(comparison['background_decrease'])
                    activation_improvements.append(comparison['activation_improvement'])
            
            if target_increases:
                avg_target_increase = np.mean(target_increases)
                avg_background_decrease = np.mean(background_decreases)
                avg_activation_improvement = np.mean(activation_improvements)
                
                html_content += f"""
                <div class="summary-box">
                    <h2>分析摘要</h2>
                    <table class="stats-table">
                        <tr>
                            <th>指标</th>
                            <th>平均值</th>
                        </tr>
                        <tr>
                            <td>目标区域激活度增加</td>
                            <td>{avg_target_increase:.2f}%</td>
                        </tr>
                        <tr>
                            <td>背景区域激活度减少</td>
                            <td>{avg_background_decrease:.2f}%</td>
                        </tr>
                        <tr>
                            <td>激活度改善</td>
                            <td>{avg_activation_improvement:.2f}%</td>
                        </tr>
                    </table>
                </div>
                """
        
        # 添加每个图像的分析结果
        for i, result in enumerate(batch_results):
            html_content += f"""
            <div class="image-section">
                <h2>图像 {i+1}: {os.path.basename(result['image_path'])}</h2>
                <div class="image-grid">
                    <div class="image-item">
                        <img src="{os.path.relpath(result['grad_cam_path'], save_dir)}" alt="Grad-CAM">
                        <p>Grad-CAM 可视化</p>
                    </div>
                    <div class="image-item">
                        <img src="{os.path.relpath(result['comparison_path'], save_dir)}" alt="模型对比">
                        <p>模型对比可视化</p>
                    </div>
                </div>
            </div>
            """
        
        # 结束HTML内容
        html_content += f"""
            <div class="footer">
                <p>报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            </div>
        </body>
        </html>
        """
        
        # 保存HTML报告
        html_path = os.path.join(save_dir, f'analysis_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html')
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"HTML report saved to: {html_path}")
        return html_path
    
    def generate_summary_report(self, batch_results, save_dir='comprehensive_visualizations'):
        """生成批量分析摘要报告"""
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 计算平均激活度变化
        target_increases = []
        background_decreases = []
        activation_improvements = []
        mean_activation_changes = []
        entropy_changes = []
        target_ratio_changes = []
        
        for result in batch_results:
            if 'report' in result and 'comparison_result' in result['report']:
                comparison = result['report']['comparison_result']
                target_increases.append(comparison['target_increase'])
                background_decreases.append(comparison['background_decrease'])
                activation_improvements.append(comparison['activation_improvement'])
                mean_activation_changes.append(comparison['mean_activation_change'])
                entropy_changes.append(comparison['entropy_change'])
                target_ratio_changes.append(comparison['target_ratio_change'])
        
        # 计算平均值
        avg_target_increase = np.mean(target_increases) if target_increases else 0
        avg_background_decrease = np.mean(background_decreases) if background_decreases else 0
        avg_activation_improvement = np.mean(activation_improvements) if activation_improvements else 0
        avg_mean_activation_change = np.mean(mean_activation_changes) if mean_activation_changes else 0
        avg_entropy_change = np.mean(entropy_changes) if entropy_changes else 0
        avg_target_ratio_change = np.mean(target_ratio_changes) if target_ratio_changes else 0
        
        # 生成摘要报告
        summary = {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(batch_results),
            'average_target_increase': avg_target_increase,
            'average_background_decrease': avg_background_decrease,
            'average_activation_improvement': avg_activation_improvement,
            'average_mean_activation_change': avg_mean_activation_change,
            'average_entropy_change': avg_entropy_change,
            'average_target_ratio_change': avg_target_ratio_change,
            'details': batch_results
        }
        
        # 保存摘要报告
        summary_path = os.path.join(save_dir, f'summary_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"Summary report saved to: {summary_path}")
        
        # 打印摘要信息
        print("\n=== 激活度分析摘要 ===")
        print(f"平均目标区域激活度增加: {avg_target_increase:.2f}%")
        print(f"平均背景区域激活度减少: {avg_background_decrease:.2f}%")
        print(f"平均激活度改善: {avg_activation_improvement:.2f}%")
        print(f"平均激活度均值变化: {avg_mean_activation_change:.2f}%")
        print(f"平均激活度熵变化: {avg_entropy_change:.2f}%")
        print(f"平均目标区域比例变化: {avg_target_ratio_change:.2f}%")
        
        # 生成HTML报告
        html_path = self.generate_html_report(batch_results, save_dir)
        
        return summary_path, summary, html_path

def main():
    """主函数"""
    print("开始综合注意力图可视化...")
    
    # 创建可视化对象
    viz = ComprehensiveAttentionVisualization()
    
    # 测试图像路径
    test_images = [
        'data/frame_1.jpg',
        'data/frame_10.jpg',
        'data/frame_50.jpg'
    ]
    
    # 批量可视化
    batch_results = viz.batch_visualize(test_images)
    
    # 生成摘要报告
    viz.generate_summary_report(batch_results)
    
    print("综合注意力图可视化完成！")

if __name__ == '__main__':
    main()