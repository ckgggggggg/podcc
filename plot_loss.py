#!/usr/bin/env python3
"""
从 metrics.json 文件绘制损失函数曲线图
"""
import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# 设置中文字体支持（如果需要）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

def load_metrics(json_file):
    """加载 metrics.json 文件"""
    metrics = []
    with open(json_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    metrics.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue
    return metrics

def plot_loss_curves(metrics, output_file='loss_curves.png'):
    """绘制损失函数曲线"""
    # 提取数据
    iterations = []
    total_losses = []
    loss_cls = []
    loss_box_reg = []
    loss_rpn_cls = []
    loss_rpn_loc = []
    
    for metric in metrics:
        if 'iteration' in metric:
            iterations.append(metric['iteration'])
            total_losses.append(metric.get('total_loss', None))
            loss_cls.append(metric.get('loss_cls', None))
            loss_box_reg.append(metric.get('loss_box_reg', None))
            loss_rpn_cls.append(metric.get('loss_rpn_cls', None))
            loss_rpn_loc.append(metric.get('loss_rpn_loc', None))
    
    # 创建图表
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # 第一个子图：总损失
    ax1 = axes[0]
    ax1.plot(iterations, total_losses, 'b-', linewidth=2, label='Total Loss')
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Total Loss Curve', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 第二个子图：各项损失
    ax2 = axes[1]
    ax2.plot(iterations, loss_cls, 'r-', linewidth=1.5, label='Classification Loss', alpha=0.8)
    ax2.plot(iterations, loss_box_reg, 'g-', linewidth=1.5, label='Box Regression Loss', alpha=0.8)
    ax2.plot(iterations, loss_rpn_cls, 'm-', linewidth=1.5, label='RPN Classification Loss', alpha=0.8)
    ax2.plot(iterations, loss_rpn_loc, 'c-', linewidth=1.5, label='RPN Localization Loss', alpha=0.8)
    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Component Loss Curves', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"损失曲线图已保存为: {output_file}")
    plt.show()

def plot_combined_loss(metrics, output_file='combined_loss.png'):
    """绘制总损失和各项损失的组合图"""
    # 提取数据
    iterations = []
    total_losses = []
    loss_cls = []
    loss_box_reg = []
    loss_rpn_cls = []
    loss_rpn_loc = []
    
    for metric in metrics:
        if 'iteration' in metric:
            iterations.append(metric['iteration'])
            total_losses.append(metric.get('total_loss', None))
            loss_cls.append(metric.get('loss_cls', None))
            loss_box_reg.append(metric.get('loss_box_reg', None))
            loss_rpn_cls.append(metric.get('loss_rpn_cls', None))
            loss_rpn_loc.append(metric.get('loss_rpn_loc', None))
    
    # 创建图表
    plt.figure(figsize=(14, 8))
    
    plt.plot(iterations, total_losses, 'b-', linewidth=3, label='Total Loss', alpha=0.9)
    plt.plot(iterations, loss_cls, 'r--', linewidth=2, label='Classification Loss', alpha=0.7)
    plt.plot(iterations, loss_box_reg, 'g--', linewidth=2, label='Box Regression Loss', alpha=0.7)
    plt.plot(iterations, loss_rpn_cls, 'm--', linewidth=2, label='RPN Classification Loss', alpha=0.7)
    plt.plot(iterations, loss_rpn_loc, 'c--', linewidth=2, label='RPN Localization Loss', alpha=0.7)
    
    plt.xlabel('Iteration', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.title('Training Loss Curves', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"组合损失曲线图已保存为: {output_file}")
    plt.show()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='从 metrics.json 绘制损失函数曲线')
    parser.add_argument('--input', '-i', default='/home/cogdrive/Desktop/OD/all_outs3/diverse_weather/metrics.json', help='输入的 metrics.json 文件路径')
    parser.add_argument('--output', '-o', default='loss_curves.png', help='输出的图片文件路径')
    parser.add_argument('--mode', '-m', choices=['separate', 'combined'], default='separate',
                        help='绘图模式: separate (分开绘制) 或 combined (组合绘制)')
    
    args = parser.parse_args()
    
    print(f"正在加载 {args.input}...")
    metrics = load_metrics(args.input)
    print(f"成功加载 {len(metrics)} 条记录")
    
    if args.mode == 'separate':
        plot_loss_curves(metrics, args.output)
    else:
        plot_combined_loss(metrics, args.output)
