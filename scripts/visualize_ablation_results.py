#!/usr/bin/env python3
"""
消融实验结果可视化脚本
生成柱状图、雷达图等可视化图表
"""

import os
import json
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_summary_data(result_dir):
    """加载汇总数据"""
    csv_file = Path(result_dir) / 'ablation_summary.csv'
    if not csv_file.exists():
        print(f"错误：未找到汇总文件 {csv_file}")
        print("请先运行 summarize_ablation_results.py 生成汇总数据")
        return None
    
    df = pd.read_csv(csv_file)
    return df


def extract_numeric_acc(acc_str):
    """提取数值准确率"""
    try:
        return float(str(acc_str).replace('%', '').replace('N/A', '0'))
    except:
        return 0.0


def plot_accuracy_comparison(df, output_dir):
    """绘制准确率对比柱状图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 提取实验名称和准确率
    df['val_acc'] = df['最佳验证准确率(%)'].apply(extract_numeric_acc)
    df['test_acc'] = df['平均测试准确率(%)'].apply(extract_numeric_acc)
    
    # 简化实验名称以便显示
    df['简称'] = df['实验名称'].apply(lambda x: x.split('_')[0] if '_' in x else x)
    
    # 绘制验证准确率
    colors = sns.color_palette("husl", len(df))
    bars1 = ax1.bar(df['简称'], df['val_acc'], color=colors, alpha=0.8, edgecolor='black')
    ax1.set_xlabel('实验配置', fontsize=12, fontweight='bold')
    ax1.set_ylabel('验证准确率 (%)', fontsize=12, fontweight='bold')
    ax1.set_title('消融实验 - 验证准确率对比', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上显示数值
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
    
    # 绘制测试准确率
    bars2 = ax2.bar(df['简称'], df['test_acc'], color=colors, alpha=0.8, edgecolor='black')
    ax2.set_xlabel('实验配置', fontsize=12, fontweight='bold')
    ax2.set_ylabel('测试准确率 (%)', fontsize=12, fontweight='bold')
    ax2.set_title('消融实验 - 测试准确率对比', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上显示数值
    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    output_file = Path(output_dir) / 'accuracy_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"准确率对比图已保存: {output_file}")
    plt.close()


def plot_component_contribution(df, output_dir):
    """绘制组件贡献分析图"""
    # 找到完整模型的准确率
    full_model_row = df[df['实验名称'].str.contains('full_model')]
    if len(full_model_row) == 0:
        print("警告：未找到完整模型数据，跳过组件贡献分析")
        return
    
    full_acc = extract_numeric_acc(full_model_row['最佳验证准确率(%)'].values[0])
    
    # 定义组件对应的实验
    components = {
        'FGA适配器': 'no_fga',
        'HEMA注意力': 'no_hema',
        'Laplace特征': 'dwt_only',
        'DWT特征': 'laplace_only',
        'DINOv3分支': 'no_dino',
    }
    
    contributions = {}
    for comp_name, exp_pattern in components.items():
        exp_row = df[df['实验名称'].str.contains(exp_pattern)]
        if len(exp_row) > 0:
            exp_acc = extract_numeric_acc(exp_row['最佳验证准确率(%)'].values[0])
            contribution = full_acc - exp_acc
            contributions[comp_name] = max(0, contribution)  # 避免负值
    
    # 绘制组件贡献
    fig, ax = plt.subplots(figsize=(10, 6))
    
    comp_names = list(contributions.keys())
    comp_values = list(contributions.values())
    
    colors = sns.color_palette("rocket", len(comp_names))
    bars = ax.barh(comp_names, comp_values, color=colors, alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('性能贡献 (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('组件名称', fontsize=12, fontweight='bold')
    ax.set_title('各组件对模型性能的贡献分析', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # 在柱子上显示数值
    for bar in bars:
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.2f}%', ha='left', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    output_file = Path(output_dir) / 'component_contribution.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"组件贡献分析图已保存: {output_file}")
    plt.close()


def plot_feature_extraction_comparison(df, output_dir):
    """绘制特征提取方法对比（DWT vs Laplace vs 融合）"""
    # 查找相关实验
    full_model = df[df['实验名称'].str.contains('full_model')]
    dwt_only = df[df['实验名称'].str.contains('dwt_only') & ~df['实验名称'].str.contains('no_hema')]
    laplace_only = df[df['实验名称'].str.contains('laplace_only')]
    
    methods = []
    val_accs = []
    test_accs = []
    
    if len(full_model) > 0:
        methods.append('DWT + Laplace\n(融合)')
        val_accs.append(extract_numeric_acc(full_model['最佳验证准确率(%)'].values[0]))
        test_accs.append(extract_numeric_acc(full_model['平均测试准确率(%)'].values[0]))
    
    if len(dwt_only) > 0:
        methods.append('仅DWT')
        val_accs.append(extract_numeric_acc(dwt_only['最佳验证准确率(%)'].values[0]))
        test_accs.append(extract_numeric_acc(dwt_only['平均测试准确率(%)'].values[0]))
    
    if len(laplace_only) > 0:
        methods.append('仅Laplace')
        val_accs.append(extract_numeric_acc(laplace_only['最佳验证准确率(%)'].values[0]))
        test_accs.append(extract_numeric_acc(laplace_only['平均测试准确率(%)'].values[0]))
    
    if len(methods) == 0:
        print("警告：未找到足够的特征提取对比数据")
        return
    
    # 绘制对比图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, val_accs, width, label='验证准确率', 
                   color='steelblue', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, test_accs, width, label='测试准确率', 
                   color='coral', alpha=0.8, edgecolor='black')
    
    ax.set_ylabel('准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('频域特征提取方法对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 显示数值
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    output_file = Path(output_dir) / 'feature_extraction_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"特征提取对比图已保存: {output_file}")
    plt.close()


def plot_configuration_heatmap(df, output_dir):
    """绘制配置-性能热力图"""
    # 准备数据
    config_cols = ['DINOv3', 'FGA', 'DWT', 'Laplace', 'HEMA']
    
    # 转换✓/✗为1/0
    config_matrix = []
    for _, row in df.iterrows():
        config_row = []
        for col in config_cols:
            val = row[col]
            if val == '✓':
                config_row.append(1)
            elif val == '✗':
                config_row.append(0)
            else:
                config_row.append(0.5)  # 未知
        config_matrix.append(config_row)
    
    config_matrix = np.array(config_matrix)
    
    # 获取准确率作为颜色映射
    accs = df['最佳验证准确率(%)'].apply(extract_numeric_acc).values
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 绘制热力图
    im = ax.imshow(config_matrix.T, cmap='RdYlGn', aspect='auto', alpha=0.6)
    
    # 设置坐标轴
    ax.set_xticks(np.arange(len(df)))
    ax.set_yticks(np.arange(len(config_cols)))
    ax.set_xticklabels([name.split('_')[0] for name in df['实验名称']], rotation=45, ha='right')
    ax.set_yticklabels(config_cols)
    
    # 在每个单元格中显示符号
    for i in range(len(df)):
        for j in range(len(config_cols)):
            val = config_matrix[i, j]
            text = '✓' if val == 1 else '✗'
            color = 'white' if val == 1 else 'black'
            ax.text(i, j, text, ha='center', va='center', 
                   color=color, fontsize=14, fontweight='bold')
    
    # 在x轴上方显示准确率
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(np.arange(len(df)))
    ax2.set_xticklabels([f'{acc:.1f}%' for acc in accs], rotation=45, ha='left')
    ax2.set_xlabel('验证准确率', fontsize=12, fontweight='bold')
    
    ax.set_xlabel('实验配置', fontsize=12, fontweight='bold')
    ax.set_ylabel('组件', fontsize=12, fontweight='bold')
    ax.set_title('消融实验配置与性能热力图', fontsize=14, fontweight='bold', pad=60)
    
    plt.tight_layout()
    output_file = Path(output_dir) / 'configuration_heatmap.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"配置热力图已保存: {output_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='可视化消融实验结果')
    parser.add_argument('--result_dir', type=str, required=True,
                        help='消融实验结果根目录')
    
    args = parser.parse_args()
    
    # 加载数据
    df = load_summary_data(args.result_dir)
    if df is None:
        return
    
    print(f"加载了 {len(df)} 个实验的数据")
    
    # 创建可视化输出目录
    vis_dir = Path(args.result_dir) / 'visualizations'
    vis_dir.mkdir(exist_ok=True)
    
    print("\n开始生成可视化图表...")
    print("=" * 60)
    
    # 生成各种图表
    plot_accuracy_comparison(df, vis_dir)
    plot_component_contribution(df, vis_dir)
    plot_feature_extraction_comparison(df, vis_dir)
    plot_configuration_heatmap(df, vis_dir)
    
    print("=" * 60)
    print(f"\n所有可视化图表已保存到: {vis_dir}")
    print("\n生成的图表包括:")
    print("  1. accuracy_comparison.png - 准确率对比柱状图")
    print("  2. component_contribution.png - 组件贡献分析图")
    print("  3. feature_extraction_comparison.png - 特征提取方法对比")
    print("  4. configuration_heatmap.png - 配置-性能热力图")


if __name__ == '__main__':
    main()

