#!/usr/bin/env python3
"""递归计算文件夹大小，按大小排序，方便整理磁盘空间。

用法:
    python folder_sizes.py [路径]                # 该路径下第一层子目录的大小
    python folder_sizes.py /root -d 2 -n 30      # 递归 2 层，显示前 30 大
    python folder_sizes.py /root --files         # 顺带列出最大的文件
    python folder_sizes.py /root -m 100          # 只显示 >= 100M 的目录
    python folder_sizes.py /root -x node_modules -x __pycache__   # 排除某些目录名
"""
import argparse
import os
import sys

UNITS = ["B", "K", "M", "G", "T", "P"]


def human(n: float) -> str:
    for unit in UNITS:
        if n < 1024 or unit == UNITS[-1]:
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n:.1f}P"


def main() -> int:
    ap = argparse.ArgumentParser(description="递归计算文件夹大小并排序")
    ap.add_argument("path", nargs="?", default=".", help="要统计的根目录 (默认当前目录)")
    ap.add_argument("-d", "--depth", type=int, default=1, help="递归层数 (默认 1)")
    ap.add_argument("-n", "--top", type=int, default=30, help="显示前 N 大 (默认 30, 0=全部)")
    ap.add_argument("-m", "--min-size", default=None, help="只显示大于此大小的目录, 如 100M/1G")
    ap.add_argument("-x", "--exclude", action="append", default=[],
                    help="按目录名排除 (可多次), 如 -x __pycache__ -x node_modules")
    ap.add_argument("--files", action="store_true", help="顺带列出最大的 N 个文件")
    args = ap.parse_args()

    root = os.path.realpath(args.path)
    if not os.path.isdir(root):
        print(f"不是目录: {root}", file=sys.stderr)
        return 1
    excludes = set(args.exclude)
    min_size = 0
    if args.min_size:
        num = float(args.min_size.rstrip("KMGTP") or "0")
        unit = args.min_size[-1].upper() if args.min_size[-1].isalpha() else "B"
        min_size = num * (1024 ** UNITS.index(unit))

    # 一遍 walk: 累加每个目录自己的文件, 再向父目录回传
    dir_size = {}
    file_sizes = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
        # 排除子目录 (原地修改, walk 不会进入)
        dirnames[:] = [d for d in dirnames if d not in excludes]
        total = 0
        for f in filenames:
            try:
                size = os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                continue
            total += size
            if args.files:
                file_sizes.append((size, os.path.join(dirpath, f)))
        dir_size[dirpath] = dir_size.get(dirpath, 0) + total

    # 子目录大小汇总到父目录: 按深度从深到浅单遍相加, 每个目录只加给父目录一次, 不会重复计数
    prefix = root + os.sep
    for d in sorted(dir_size, key=lambda x: x.count(os.sep), reverse=True):
        if d == root:
            continue
        p = os.path.dirname(d)
        if p == root or p.startswith(prefix):
            dir_size[p] = dir_size.get(p, 0) + dir_size[d]

    # 按深度筛出要展示的目录
    rel_depth = len(root.split(os.sep))
    rows = []
    for d, s in dir_size.items():
        depth = len(d.split(os.sep)) - rel_depth
        if 0 < depth <= args.depth and s >= min_size:
            rows.append((s, d))
    rows.sort(reverse=True)
    total = dir_size.get(root, 0)
    if args.top:
        rows = rows[:args.top]

    print(f"# {root}  合计 {human(total)}")
    for s, d in rows:
        bar = "#" * int(min(40, 40 * s / total)) if total else ""
        print(f"{human(s):>10}  {d}  {bar}")

    if args.files:
        file_sizes.sort(reverse=True)
        print(f"\n# 最大的 {min(args.top, 20) if args.top else 20} 个文件 (合计 {human(total)} 的一部分)")
        for size, path in file_sizes[: (args.top or 20)]:
            print(f"{human(size):>10}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
