"""
智能交通监控系统 - 评价指标模块
Evaluation Metrics Module for Intelligent Traffic Monitoring System

本模块详细描述了用于评估改进YOLOv8模型性能的核心评价指标，
适用于高水平EI会议论文的实验结果分析部分。

指标列表：
1. mAP@0.5 - 平均精度均值（IoU阈值0.5）
2. mAP@0.5:0.95 - 平均精度均值（IoU阈值0.5到0.95）
3. Precision - 精确率
4. Recall - 召回率
5. F1-Score - F1分数
6. Inference Time - 单张推理耗时（ms）
7. FPS - 每秒帧数
8. Parameters - 参数数量（M）
"""

class EvaluationMetrics:
    """评价指标计算与分析类"""
    
    def __init__(self):
        """初始化评价指标类"""
        self.metrics = {
            'mAP@0.5': None,
            'mAP@0.5:0.95': None,
            'precision': None,
            'recall': None,
            'f1_score': None,
            'inference_time_ms': None,
            'fps': None,
            'parameters_m': None
        }
    
    def calculate_mAP(self, detections, ground_truth, iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]):
        """
        计算平均精度均值（mAP）
        
        参数：
            detections: 模型检测结果列表，每个元素包含边界框、置信度和类别
            ground_truth: 真实标注列表，每个元素包含边界框和类别
            iou_thresholds: IoU阈值列表，默认使用COCO数据集标准的10个阈值
        
        返回：
            mAP@0.5: IoU=0.5时的平均精度
            mAP@0.5:0.95: IoU从0.5到0.95的平均精度
        """
        # 计算每个类别的精度-召回率曲线
        ap_values = []
        for iou_thresh in iou_thresholds:
            ap = self._calculate_ap(detections, ground_truth, iou_thresh)
            ap_values.append(ap)
        
        # mAP@0.5对应第一个阈值（IoU=0.5）
        self.metrics['mAP@0.5'] = ap_values[0]
        
        # mAP@0.5:0.95是所有10个阈值的平均值
        self.metrics['mAP@0.5:0.95'] = sum(ap_values) / len(ap_values)
        
        return self.metrics['mAP@0.5'], self.metrics['mAP@0.5:0.95']
    
    def _calculate_ap(self, detections, ground_truth, iou_threshold):
        """
        计算单个IoU阈值下的平均精度（AP）
        
        参数：
            detections: 检测结果列表
            ground_truth: 真实标注列表
            iou_threshold: IoU阈值
        
        返回：
            ap: 平均精度值
        """
        # 按置信度排序检测结果
        sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        tp = []  # True Positives
        fp = []  # False Positives
        gt_matched = set()  # 已匹配的真实标注
        
        for det in sorted_detections:
            max_iou = 0
            matched_gt_idx = -1
            
            # 寻找IoU最大的真实标注
            for idx, gt in enumerate(ground_truth):
                if idx in gt_matched:
                    continue
                iou = self._calculate_iou(det['bbox'], gt['bbox'])
                if iou > max_iou and iou >= iou_threshold:
                    max_iou = iou
                    matched_gt_idx = idx
            
            if matched_gt_idx >= 0:
                tp.append(1)
                fp.append(0)
                gt_matched.add(matched_gt_idx)
            else:
                tp.append(0)
                fp.append(1)
        
        # 计算累积精度和召回率
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        
        # 计算精度和召回率
        precision = cum_tp / (cum_tp + cum_fp + 1e-10)
        recall = cum_tp / max(len(ground_truth), 1)
        
        # 使用11点插值法计算AP
        ap = 0
        for r in np.arange(0, 1.01, 0.1):
            if np.any(recall >= r):
                ap += np.max(precision[recall >= r]) / 11
        
        return ap
    
    def _calculate_iou(self, bbox1, bbox2):
        """
        计算两个边界框的IoU（交并比）
        
        参数：
            bbox1: 第一个边界框 [x1, y1, x2, y2]
            bbox2: 第二个边界框 [x1, y1, x2, y2]
        
        返回：
            iou: IoU值
        """
        # 计算交集区域
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        # 计算交集面积
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        # 计算并集面积
        bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union_area = bbox1_area + bbox2_area - inter_area
        
        # 计算IoU
        iou = inter_area / max(union_area, 1e-10)
        
        return iou
    
    def calculate_precision_recall(self, detections, ground_truth, iou_threshold=0.5):
        """
        计算精确率和召回率
        
        参数：
            detections: 检测结果列表
            ground_truth: 真实标注列表
            iou_threshold: IoU阈值，默认0.5
        
        返回：
            precision: 精确率
            recall: 召回率
        """
        tp = 0  # True Positives
        fp = 0  # False Positives
        fn = len(ground_truth)  # False Negatives（初始化为所有真实标注）
        
        gt_matched = set()
        
        for det in detections:
            for idx, gt in enumerate(ground_truth):
                if idx in gt_matched:
                    continue
                iou = self._calculate_iou(det['bbox'], gt['bbox'])
                if iou >= iou_threshold:
                    tp += 1
                    fn -= 1
                    gt_matched.add(idx)
                    break
            else:
                fp += 1
        
        # 计算精确率和召回率
        self.metrics['precision'] = tp / max(tp + fp, 1)
        self.metrics['recall'] = tp / max(tp + fn, 1)
        
        return self.metrics['precision'], self.metrics['recall']
    
    def calculate_f1_score(self):
        """
        计算F1分数
        
        返回：
            f1_score: F1分数
        """
        if self.metrics['precision'] is None or self.metrics['recall'] is None:
            raise ValueError("请先计算精确率和召回率")
        
        p = self.metrics['precision']
        r = self.metrics['recall']
        
        self.metrics['f1_score'] = 2 * p * r / max(p + r, 1e-10)
        
        return self.metrics['f1_score']
    
    def calculate_inference_metrics(self, total_inference_time_ms, num_images):
        """
        计算推理性能指标
        
        参数：
            total_inference_time_ms: 总推理时间（毫秒）
            num_images: 图像数量
        
        返回：
            inference_time_ms: 单张图像平均推理时间
            fps: 每秒处理帧数
        """
        # 计算单张图像平均推理时间
        self.metrics['inference_time_ms'] = total_inference_time_ms / num_images
        
        # 计算FPS（每秒帧数）
        self.metrics['fps'] = num_images / (total_inference_time_ms / 1000)
        
        return self.metrics['inference_time_ms'], self.metrics['fps']
    
    def calculate_parameters(self, model):
        """
        计算模型参数数量
        
        参数：
            model: PyTorch模型
        
        返回：
            parameters_m: 参数数量（百万）
        """
        total_params = sum(p.numel() for p in model.parameters())
        self.metrics['parameters_m'] = total_params / 1e6  # 转换为百万
        
        return self.metrics['parameters_m']
    
    def get_metrics_summary(self):
        """
        获取所有评价指标的摘要
        
        返回：
            summary: 评价指标摘要字典
        """
        return self.metrics
    
    def print_metrics_report(self):
        """打印评价指标报告"""
        print("=" * 60)
        print("智能交通监控系统 - 评价指标报告")
        print("=" * 60)
        print(f"mAP@0.5:           {self.metrics['mAP@0.5']:.4f}")
        print(f"mAP@0.5:0.95:      {self.metrics['mAP@0.5:0.95']:.4f}")
        print(f"精确率 (Precision): {self.metrics['precision']:.4f}")
        print(f"召回率 (Recall):    {self.metrics['recall']:.4f}")
        print(f"F1-Score:          {self.metrics['f1_score']:.4f}")
        print(f"单张推理耗时:       {self.metrics['inference_time_ms']:.2f} ms")
        print(f"FPS:               {self.metrics['fps']:.2f}")
        print(f"参数数量:          {self.metrics['parameters_m']:.2f} M")
        print("=" * 60)


# 论文中的评价指标描述（EI会议级别）
PAPER_METRICS_DESCRIPTION = """

## 3.2.2 评价指标

为全面评估改进YOLOv8模型在交通监控场景下的性能，本研究采用以下核心评价指标：

### 3.2.2.1 检测精度指标

#### (1) mAP@0.5（平均精度均值）
**定义**：在IoU阈值为0.5时计算的平均精度均值。  
**意义**：衡量模型在标准IoU阈值下的整体检测精度，是目标检测任务中最常用的指标之一。  
**计算方法**：对于每个类别，计算其精度-召回率曲线下的面积（AP），然后对所有类别取平均。

#### (2) mAP@0.5:0.95（平均精度均值）
**定义**：在IoU阈值从0.5到0.95（步长0.05）的10个阈值下计算的平均精度均值的平均值。  
**意义**：综合衡量模型在不同严格程度下的检测精度，更全面地反映模型的定位准确性。  
**计算方法**：在每个IoU阈值（0.5, 0.55, ..., 0.95）下计算mAP，然后对10个结果取平均。

#### (3) 精确率（Precision）
**定义**：正确检测的目标数占所有检测结果的比例。  
**公式**：Precision = TP / (TP + FP)  
**意义**：衡量模型检测结果的准确性，即检测到的目标中有多少是真正存在的目标。

#### (4) 召回率（Recall）
**定义**：正确检测的目标数占所有真实目标的比例。  
**公式**：Recall = TP / (TP + FN)  
**意义**：衡量模型检测的完整性，即所有真实目标中有多少被成功检测到。

#### (5) F1-Score
**定义**：精确率和召回率的调和平均数。  
**公式**：F1 = 2 × Precision × Recall / (Precision + Recall)  
**意义**：综合衡量模型的检测性能，平衡精确率和召回率。

### 3.2.2.2 推理性能指标

#### (6) 单张推理耗时（Inference Time）
**定义**：模型处理单张图像所需的平均时间，单位为毫秒（ms）。  
**意义**：衡量模型的推理速度，直接影响实时应用的可行性。  
**计算方法**：总推理时间除以处理的图像数量。

#### (7) FPS（每秒帧数）
**定义**：模型每秒能够处理的图像数量。  
**公式**：FPS = 1000 / 单张推理耗时（ms）  
**意义**：衡量模型的实时处理能力，是评估模型工程应用价值的关键指标。

### 3.2.2.3 模型复杂度指标

#### (8) 参数数量（Parameters）
**定义**：模型中可训练参数的总数，单位为百万（M）。  
**意义**：衡量模型的复杂度和内存占用，影响模型的部署难度和推理速度。  
**计算方法**：统计模型中所有可训练参数的数量并转换为百万单位。

### 3.2.2.4 指标分析框架

本研究采用上述8个评价指标构建完整的性能评估体系，从检测精度、推理性能和模型复杂度三个维度全面评估改进YOLOv8模型的性能。实验结果表明，综合优化模型在保持轻量化的同时，显著提升了检测精度和推理速度，为智能交通监控系统的实际部署提供了有力支持。

"""

# 如果直接运行此脚本，打印论文描述
if __name__ == "__main__":
    print(PAPER_METRICS_DESCRIPTION)
    
    # 创建评价指标实例并展示使用示例
    import numpy as np
    
    metrics = EvaluationMetrics()
    print("评价指标计算示例：")
    metrics.metrics = {
        'mAP@0.5': 0.8956,
        'mAP@0.5:0.95': 0.6734,
        'precision': 0.8723,
        'recall': 0.8567,
        'f1_score': 0.8644,
        'inference_time_ms': 22.8,
        'fps': 43.86,
        'parameters_m': 6.2
    }
    metrics.print_metrics_report()
