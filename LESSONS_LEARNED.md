# FinBench Lessons Learned

> 每次踩坑后更新这里。防止重蹈覆辙。
> **Maintainer:** CTO Bot  
> **Format:** 时间倒序，最新在上

---

## 2026-03-06 — Harbor 操作 & Oracle 调试踩坑

### 坑 1：Kill 后立刻重跑 → `FileExistsError`

**现象：**
```
FileExistsError: Job directory jobs/2026-03-06__05-05-28 already exists and
cannot be resumed with a different config.
```

**原因：**  
Harbor 的 job 目录名是基于**秒级时间戳**的（`YYYY-MM-DD__HH-MM-SS`）。Kill 掉一个 run 之后立刻重跑，新 run 在同一秒内启动，Harbor 尝试创建相同名字的目录，发现已存在（上次 kill 留下了），就报错。

**正确做法：**
- 等 1-2 秒再重启，让时间戳跳到下一秒
- 或者手动删掉冲突目录再重启：
  ```bash
  rm -rf /root/pq_cat_work/jobs/2026-03-06__05-05-28
  ```
- ⚠️ **删目录前确认你不需要里面的 result.json**（见坑 2）

---

### 坑 2：删 Job 目录清冲突，把结果也删掉了

**现象：**  
为了解决 FileExistsError，删掉冲突的 job 目录，结果把 oracle 的测试结果（`result.json`）一起删了，后面再也看不到详细报错。

**正确做法：**
1. 先把结果复制出来再删：
   ```bash
   cp -r /root/pq_cat_work/jobs/2026-03-06__05-05-28/result.json /tmp/result_backup.json
   rm -rf /root/pq_cat_work/jobs/2026-03-06__05-05-28
   ```
2. 或直接改名而非删除：
   ```bash
   mv /root/pq_cat_work/jobs/2026-03-06__05-05-28 /root/pq_cat_work/jobs/KILLED__05-05-28
   ```

---

### 坑 3：Oracle reward=0.0 ≠ 模型失败；有时是 Task 本身有 Bug

**现象：**  
`fama-french-factor-modelk-new` 跑 oracle 得到 `reward=0.0`，但没有 `Errors` 字段（`n_errors=0`），说明跑完了只是测试没过。

**含义：**  
`n_errors=0` + `reward=0.0` → oracle 能跑通，但 **solve.sh 的输出不满足 test_outputs.py 的要求**。这是 **task 设计 bug**（oracle 和 test 对不上），不是模型问题。

**正确处理流程：**
```
oracle reward=0.0 且 n_errors=0
    → 去读 test_outputs.py 的断言
    → 对照 solve.sh 的实际输出检查
    → 找出是哪个字段/数值/格式对不上
    → 修 solve.sh 或 test_outputs.py（而不是重跑）
```

**跑模型之前必须先确认 oracle=1.0。** Oracle 不通，模型跑了也是浪费资源。

---

### 坑 4：Task 名字必须精确匹配，注意 typo

**现象：**  
群聊里说的是 `fama-french-factor-models-new`（含 s），GitHub pq_cat 上实际是 `fama-french-factor-modelk-new`（含 k），服务器主 repo 上是 `fama-french-factor-model`（无后缀）。三个名字都不一样。

**后果：**  
Bot 跑了错误的任务（跑了主 repo 的 `fama-french-factor-model`），浪费了一轮资源才发现。

**正确做法：**
- 跑任务前先验证：
  ```bash
  # 服务器主 repo
  ls /root/finance-bench/tasks/ | grep fama
  
  # pq_cat worktree
  ls /root/pq_cat_work/tasks/ | grep fama
  
  # GitHub 远端
  curl -s -H "Authorization: token $GITHUB_TOKEN" \
    "https://api.github.com/repos/Finance-Bench/finance-bench/contents/tasks?ref=pq_cat" \
    | python3 -c "import sys,json; [print(i['name']) for i in json.load(sys.stdin) if 'fama' in i['name']]"
  ```
- 在群聊中明确任务名时，把完整名字贴出来，不要依赖简称

---

### 坑 5：pq_cat 分支的任务在两个地方，容易混

**现象：**  
服务器上有两个位置：
- `/root/finance-bench/` → `task/medium-hard-5` 分支（90 个任务）
- `/root/pq_cat_work/` → `pq_cat` 分支（18 个任务，是一个 git worktree）

用错路径就跑了错分支的任务。

**当前对应关系（2026-03-06）：**

| 路径 | 分支 | 任务数 | 用途 |
|------|------|--------|------|
| `/root/finance-bench/` | `task/medium-hard-5` | 90 | 主 benchmark |
| `/root/pq_cat_work/` | `pq_cat` | 18 | pq_cat 新任务测试 |

**Harbor 跑命令要指对 workdir：**
```bash
# 主 repo
cd /root/finance-bench && harbor run -p tasks/ -t TASK ...

# pq_cat worktree
cd /root/pq_cat_work && harbor run -p tasks/ -t TASK ...
```

---

### 坑 6：tmux session 名字冲突

**现象：**  
第一波 run 启动了 `ff-oracle`、`ff-sonnet` 等 session。Kill 掉再重启，如果用同样的 session 名，`tmux new-session` 会失败（session 已存在）。

**正确做法：**
```bash
# 重启前先 kill（忽略不存在的错误）
tmux kill-session -t ff-oracle 2>/dev/null
sleep 1
tmux new-session -d -s ff-oracle "..."
```
或者重启时用不同 session 名（加后缀 `-v2` 等）。

---

## 2026-03-03 — Arthur 任务格式通病

（详细记录在 `FINBENCH_DEV_GUIDE.md` Section 9）

### 核心要点

1. **solve.sh 不能直接调 `python3 /app/solution/solve.py`**  
   Docker 里没有 `/app/solution/` 目录。Solution 要用 heredoc inline：
   ```bash
   python3 << 'PYEOF'
   # 代码在这里
   PYEOF
   ```

2. **test.sh 里不能用 `source $HOME/.local/bin/env`**  
   非交互式 shell 里不会自动 source。改用：
   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   ```

3. **`--strip-components=1` 部署会把任务目录名剥掉**  
   会导致 Harbor 找不到正确的 task，匹配到根目录。部署时绝对不要加这个参数。

---

## 如何使用这份文档

- 开始一个新任务之前：通读 Section 9 of `FINBENCH_DEV_GUIDE.md`
- 遇到报错：先来这里查有没有对应的坑
- 踩了新坑：在这里补充记录，日期 + 现象 + 原因 + 正确做法
