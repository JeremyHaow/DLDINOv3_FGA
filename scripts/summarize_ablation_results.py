#!/usr/bin/env python3
"""
消融实验结果汇总脚本
从各个实验的日志和checkpoint中提取关键指标，生成对比表格
"""

import os
import json
import argparse
import pandas as pd
from pathlib import Path
import re
import csv


def extract_best_metrics_from_log(log_file):
    """从训练日志中提取最佳指标"""
    if not os.path.exists(log_file):
        return None
    
    best_acc = 0.0
    best_loss = float('inf')
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    log_entry = json.loads(line.strip())
                    if 'test_acc1' in log_entry:
                        acc = log_entry['test_acc1']
                        if acc > best_acc:
                            best_acc = acc
                    if 'test_loss' in log_entry:
                        loss = log_entry['test_loss']
                        if loss < best_loss:
                            best_loss = loss
                except:
                    continue
    except Exception as e:
        print(f"读取日志文件出错 {log_file}: {e}")
        return None
    
    return {
        'best_acc': best_acc,
        'best_loss': best_loss
    }


def extract_eval_metrics_from_csv(result_dir):
    """从评估CSV文件中提取指标"""
    csv_files = list(Path(result_dir).glob('checkpoint-best.pth*.csv'))
    
    if not csv_files:
        return None
    
    # 使用第一个找到的CSV文件
    csv_file = csv_files[0]
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            rows = list(reader)
            
            # 查找mean行
            for row in rows:
                if row and row[0].lower() == 'mean':
                    if len(row) >= 3:
                        return {
                            'mean_acc': float(row[1]),
                            'mean_ap': float(row[2])
                        }
    except Exception as e:
        print(f"读取CSV文件出错 {csv_file}: {e}")
        return None
    
    return None


def count_parameters(exp_dir):
    """从日志中提取参数数量"""
    log_file = os.path.join(exp_dir, 'log.txt')
    if not os.path.exists(log_file):
        return None
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    log_entry = json.loads(line.strip())
                    if 'n_parameters' in log_entry:
                        return log_entry['n_parameters'] / 1e6  # 转换为百万
                except:
                    continue
    except:
        pass
    
    return None


def parse_ablation_config(exp_name):
    """从实验名称解析配置"""
    config = {
        'use_dino': '?',
        'use_fga': '?',
        'use_dwt': '?',
        'use_laplace': '?',
        'use_hema': '?'
    }
    
    # 根据实验名称推断配置
    if 'full_model' in exp_name:
        config = {'use_dino': '✓', 'use_fga': '✓', 'use_dwt': '✓', 'use_laplace': '✓', 'use_hema': '✓'}
    elif 'no_fga' in exp_name:
        config = {'use_dino': '✓', 'use_fga': '✗', 'use_dwt': '✓', 'use_laplace': '✓', 'use_hema': '✓'}
    elif 'no_hema' in exp_name:
        config = {'use_dino': '✓', 'use_fga': '✓', 'use_dwt': '✓', 'use_laplace': '✓', 'use_hema': '✗'}
    elif 'dwt_only_no_hema' in exp_name:
        config = {'use_dino': '✓', 'use_fga': '✓', 'use_dwt': '✓', 'use_laplace': '✗', 'use_hema': '✗'}
    elif 'dwt_only' in exp_name:
        config = {'use_dino': '✓', 'use_fga': '✓', 'use_dwt': '✓', 'use_laplace': '✗', 'use_hema': '✓'}
    elif 'laplace_only' in exp_name:
        config = {'use_dino': '✓', 'use_fga': '✓', 'use_dwt': '✗', 'use_laplace': '✓', 'use_hema': '✓'}
    elif 'no_dino' in exp_name:
        config = {'use_dino': '✗', 'use_fga': '✗', 'use_dwt': '✓', 'use_laplace': '✓', 'use_hema': '✓'}
    elif 'minimal' in exp_name:
        config = {'use_dino': '✓', 'use_fga': '✗', 'use_dwt': '✓', 'use_laplace': '✗', 'use_hema': '✗'}
    
    return config


def summarize_ablation_results(result_dir):
    """汇总所有消融实验结果"""
    result_dir = Path(result_dir)
    
    if not result_dir.exists():
        print(f"错误：结果目录不存在 {result_dir}")
        return
    
    # 查找所有实验子目录
    exp_dirs = [d for d in result_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if not exp_dirs:
        print(f"警告：未找到实验目录在 {result_dir}")
        return
    
    print(f"找到 {len(exp_dirs)} 个消融实验")
    print("=" * 80)
    
    results = []
    
    for exp_dir in sorted(exp_dirs):
        exp_name = exp_dir.name
        print(f"\n处理实验: {exp_name}")
        
        # 提取配置
        config = parse_ablation_config(exp_name)
        
        # 提取训练指标
        log_file = exp_dir / 'log.txt'
        metrics = extract_best_metrics_from_log(log_file)
        
        # 提取评估指标
        eval_metrics = extract_eval_metrics_from_csv(exp_dir)
        
        # 提取参数数量
        n_params = count_parameters(exp_dir)
        
        # 组装结果
        result = {
            '实验名称': exp_name,
            'DINOv3': config['use_dino'],
            'FGA': config['use_fga'],
            'DWT': config['use_dwt'],
            'Laplace': config['use_laplace'],
            'HEMA': config['use_hema'],
        }
        
        if metrics:
            result['最佳验证准确率(%)'] = f"{metrics['best_acc']*100:.2f}"
            result['最佳验证损失'] = f"{metrics['best_loss']:.4f}"
        else:
            result['最佳验证准确率(%)'] = 'N/A'
            result['最佳验证损失'] = 'N/A'
        
        if eval_metrics:
            result['平均测试准确率(%)'] = f"{eval_metrics['mean_acc']:.2f}"
            result['平均测试AP(%)'] = f"{eval_metrics['mean_ap']:.2f}"
        else:
            result['平均测试准确率(%)'] = 'N/A'
            result['平均测试AP(%)'] = 'N/A'
        
        if n_params:
            result['参数量(M)'] = f"{n_params:.2f}"
        else:
            result['参数量(M)'] = 'N/A'
        
        results.append(result)
        
        print(f"  - 最佳验证准确率: {result['最佳验证准确率(%)']}")
        print(f"  - 平均测试准确率: {result['平均测试准确率(%)']}")
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 按实验名称排序，确保full_model在最前面
    order_map = {
        'full_model': 0,
        'no_fga': 1,
        'no_hema': 2,
        'dwt_only': 3,
        'laplace_only': 4,
        'dwt_only_no_hema': 5,
        'minimal': 6,
        'no_dino': 7,
    }
    
    def get_order(name):
        for key, value in order_map.items():
            if key in name:
                return value
        return 999
    
    df['_order'] = df['实验名称'].apply(get_order)
    df = df.sort_values('_order').drop('_order', axis=1)
    
    # 保存结果
    output_csv = result_dir / 'ablation_summary.csv'
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存到: {output_csv}")
    
    # 打印漂亮的表格
    print("\n" + "=" * 120)
    print("消融实验结果汇总")
    print("=" * 120)
    print(df.to_string(index=False))
    print("=" * 120)
    
    # 生成Markdown格式的表格
    output_md = result_dir / 'ablation_summary.md'
    with open(output_md, 'w', encoding='utf-8') as f:
        f.write("# 消融实验结果汇总\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## 说明\n\n")
        f.write("- ✓ 表示该组件已启用\n")
        f.write("- ✗ 表示该组件已禁用\n")
        f.write("- **DINOv3**: DINOv3视觉Transformer分支\n")
        f.write("- **FGA**: Feature-wise Gated Adapter (特征门控适配器)\n")
        f.write("- **DWT**: 离散小波变换高频特征\n")
        f.write("- **Laplace**: Laplace锐化特征\n")
        f.write("- **HEMA**: Height-Width Efficient Mixed Attention (高效混合注意力)\n")
    
    print(f"\nMarkdown格式结果已保存到: {output_md}")
    
    # 计算各组件的贡献
    print("\n" + "=" * 80)
    print("组件贡献分析")
    print("=" * 80)
    
    # 提取数值用于比较
    def extract_acc(acc_str):
        try:
            return float(acc_str.replace('%', '').replace('N/A', '0'))
        except:
            return 0.0
    
    df['_val_acc'] = df['最佳验证准确率(%)'].apply(extract_acc)
    
    # 找到完整模型
    full_model = df[df['实验名称'].str.contains('full_model')]['_val_acc'].values
    if len(full_model) > 0:
        full_acc = full_model[0]
        print(f"\n完整模型准确率: {full_acc:.2f}%")
        
        # 计算各组件移除后的性能下降
        comparisons = [
            ('移除FGA', 'no_fga'),
            ('移除HEMA', 'no_hema'),
            ('移除Laplace(仅DWT)', 'dwt_only'),
            ('移除DWT(仅Laplace)', 'laplace_only'),
            ('移除DINOv3', 'no_dino'),
        ]
        
        for desc, pattern in comparisons:
            ablated = df[df['实验名称'].str.contains(pattern)]['_val_acc'].values
            if len(ablated) > 0:
                ablated_acc = ablated[0]
                diff = full_acc - ablated_acc
                print(f"{desc}: {ablated_acc:.2f}% (下降 {diff:.2f}%)")
    
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='汇总消融实验结果')
    parser.add_argument('--result_dir', type=str, required=True,
                        help='消融实验结果根目录')
    
    args = parser.parse_args()
    
    summarize_ablation_results(args.result_dir)


if __name__ == '__main__':
    main()

