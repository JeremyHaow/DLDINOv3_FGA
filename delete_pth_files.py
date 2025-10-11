#!/usr/bin/env python3
"""
删除 results/ 目录下的所有 .pth 文件
"""

import os
import glob
from pathlib import Path
import argparse

def delete_pth_files(results_dir, dry_run=False, verbose=True):
    """
    删除指定目录下的所有 .pth 文件
    
    Args:
        results_dir: results 目录路径
        dry_run: 如果为 True，只显示要删除的文件，不实际删除
        verbose: 是否显示详细信息
    """
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"错误: 目录 {results_dir} 不存在")
        return
    
    # 查找所有 .pth 文件
    pth_pattern = str(results_path / "**" / "*.pth")
    pth_files = glob.glob(pth_pattern, recursive=True)
    
    if not pth_files:
        print(f"在 {results_dir} 中未找到 .pth 文件")
        return
    
    print(f"找到 {len(pth_files)} 个 .pth 文件")
    
    if dry_run:
        print("\n=== 预览模式 - 以下文件将被删除 ===")
        for file_path in sorted(pth_files):
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"  {file_path} ({file_size:.2f} MB)")
        print(f"\n总计: {len(pth_files)} 个文件")
        return
    
    # 确认删除
    total_size = sum(os.path.getsize(f) for f in pth_files) / (1024 * 1024)  # MB
    print(f"总大小: {total_size:.2f} MB")
    
    response = input(f"\n确定要删除这 {len(pth_files)} 个 .pth 文件吗? (y/N): ")
    if response.lower() not in ['y', 'yes']:
        print("操作已取消")
        return
    
    # 执行删除
    deleted_count = 0
    failed_count = 0
    
    for file_path in pth_files:
        try:
            os.remove(file_path)
            deleted_count += 1
            if verbose:
                print(f"已删除: {file_path}")
        except Exception as e:
            failed_count += 1
            print(f"删除失败 {file_path}: {e}")
    
    print(f"\n删除完成:")
    print(f"  成功删除: {deleted_count} 个文件")
    if failed_count > 0:
        print(f"  删除失败: {failed_count} 个文件")

def main():
    parser = argparse.ArgumentParser(description='删除 results/ 目录下的所有 .pth 文件')
    parser.add_argument('--results_dir', 
                       default='/home/ganzhihua2010/hqs/DLCLIP_FGA/results',
                       help='results 目录路径')
    parser.add_argument('--dry_run', action='store_true',
                       help='预览模式，只显示要删除的文件，不实际删除')
    parser.add_argument('--quiet', action='store_true',
                       help='静默模式，不显示详细信息')
    
    args = parser.parse_args()
    
    delete_pth_files(
        results_dir=args.results_dir,
        dry_run=args.dry_run,
        verbose=not args.quiet
    )

if __name__ == '__main__':
    main()
