# 清理显存（GPU memory）操作手册

## 什么时候需要

- `nvidia-smi` 显存占用很高（例如 80+ GB / 85 GB），但 `GPU-Util` 是 0%。
- `nvidia-smi` 的 Processes 里只有 `Xorg`，或者有一个 **`[Not Found]` / 已经不存在的 PID** 却仍占着几十 GB。
- 训练 / 推理被 OOM killer 或 `SIGTERM` 杀掉以后，显存一直不释放，新的任务启动就 OOM。
- 训练带 CPU offload 时，`grep ^Shmem /proc/meminfo` 也有几百 GB 不回落。

**原因**：PyTorch DataLoader 会 `fork` 出 worker 进程，它们继承了主进程的 CUDA context。主进程死了以后，
这些 worker 还活着（PPID 变成 1，成为孤儿），CUDA context 和显存就一直被它们撑着；驱动这时会把显存
记在一个已死的 PID 上（`[Not Found]`），看起来像"没人用却占着"。

## 一键脚本

```bash
gpu-clean                      # 只看，不杀（默认 dry-run）
gpu-clean --kill               # 杀掉孤儿 worker，等待并复查
gpu-clean --kill --all --force # 才允许杀活着的 GPU 进程（包含别人的作业，慎用）
gpu-clean --wait 120           # 杀完后等待驱动释放的最长秒数（默认 30）
```

脚本位置：`/usr/local/bin/gpu-clean`（Python 标准库，无依赖）。

它会列出所有持有 `/dev/nvidia*` 的进程并分类：

| 分类 | 含义 | `--kill` 是否处理 |
|---|---|---|
| `DEAD` | 驱动报告但 PID 已不存在（悬挂 context） | 不能杀，杀掉持有者后通常自动释放 |
| `protected` | Xorg / nvidia-persistenced / 显示管理器 | 永不处理 |
| `orphan worker` | PPID=1 + `pt_data_worker`/`multiprocessing.spawn`/`resource_tracker` + 显存归属 0 | **自动杀** |
| `service (ppid 1)` | 常驻服务（如别人的 sglang 推理服务） | 不动 |
| `live` | 有活父进程的 GPU 进程 | 不动（需 `--all --force`） |

退出码：`0` 已清理/无需处理；`1` 发现孤儿但未杀（dry run）；`2` 显存被占但没有活进程解释（悬挂 context）。

### 实测示例

```
清理前: 83680 / 85651 MiB (97.7%)，Processes 只显示 Xorg；另有一个死 PID 1619091 持 83.3 GB
处理  : gpu-clean 识别出 4 个孤儿 pt_data_worker（PPID=1、显存归属 0），--kill 后 1 个补了 SIGKILL
清理后: 17 / 85651 MiB；Xorg 与别人的 sglang 都没动；死 PID 的悬挂 context 随 worker 退出被回收
```

## 手动步骤（脚本不可用时）

```bash
# 1. 看驱动认为谁在用显存（可能有 [Not Found]）
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# 2. 看谁真正持有 GPU 设备（比 nvidia-smi 更可靠，能看到继承了 fd 的 worker）
fuser -v /dev/nvidia* 2>&1

# 3. 确认 PID 是否还活着；不存在 = 死 PID / 悬挂 context
ls -d /proc/<PID>

# 4. 找孤儿 worker（PPID=1 的 train.py / pt_data_worker）
ps -eo pid,ppid,etime,cmd | grep -E "train.py|pt_data_worker" | grep -v grep

# 5. 先 TERM，等 3~5 秒，再对残留的 KILL
kill -TERM <PID...>
sleep 5
ps -p <PID...> -o pid= || echo "已退出"
kill -KILL <PID...>   # 仅对仍存活的

# 6. 验证
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
grep ^Shmem: /proc/meminfo          # CPU offload 的 pinned 内存也应回落到几十 MB
```

如果显存仍被占、且**没有任何活进程持有**：等待 30–60 秒（驱动异步回收）；仍不释放才考虑重置 GPU：

```bash
# 需要先停掉所有 GPU 使用者（Xorg 在跑时 reset 会失败）
sudo nvidia-smi --gpu-reset -i 0
```

## 安全红线

1. **不要杀** `Xorg`、`Xwayland`、`nvidia-persistenced` 等系统/显示进程。
2. **不要杀别人的常驻服务**（例如 chenjunye 的 `sglang`）：`PPID=1` 不代表孤儿，守护进程也是 1。
   看 `cmdline`、看显存归属；拿不准就先 dry run。
3. 只清理「**显存归属为 0 + 是 dataloader/spawn worker + PPID=1**」的残留，这是脚本默认的策略。
4. 杀之前确认没有你正在跑的训练：`ps -eo pid,cmd | grep train.py`。

## 常见坑

- `nvidia-smi` 里的 `[Not Found]` PID 是**死进程**，`kill` 它没用；要杀的是还活着、持有 `/dev/nvidia*` 的孤儿 worker。
- 带 CPU offload 的训练（DeepSpeed ZeRO-2）死后，pinned 内存会算在 `Shmem` 里，看起来像"内核内存泄漏"；
  孤儿 worker 清干净后会自动回落。
- 清理后显存要等几秒才下降，`gpu-clean` 会轮询等待；不要刚 TERM 就断定失败。
- 重启训练前先跑一遍 `gpu-clean`，确认 `Shmem` 回到几十 MB、`nvidia-smi` 接近 0 MiB。
