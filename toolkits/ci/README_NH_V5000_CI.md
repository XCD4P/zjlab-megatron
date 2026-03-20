# 南湖 V5000 自动化 CI（模块化编排版）

> 目标：把“提交任务 + 轮询状态 + 抓取结果”拆分成独立脚本，避免所有逻辑堆在 `.gitlab-ci.yml`。

## 目录结构

```text
zjlab-megatron/
├── .gitlab-ci.yml
├── ci/
│   ├── common.py
│   ├── submit_nh_job.py
│   ├── poll_nh_job.py
│   ├── collect_nh_result.py
│   └── requirements.txt
├── tests/
│   └── configs/
│       └── nh_jobs.example.json
└── ...
```

## 三段式流程

1. `submit_nh_job.py`
   - 鉴权
   - **本次 pipeline 只解析/创建一次算法库**（共享给所有测试任务）
   - 为每个 case 创建训练作业
   - 产出 `nh_ci_artifacts/submit.json`

2. `poll_nh_job.py`
   - 读取 `submit.json`
   - 按 `NH_POLL_SECONDS` 周期轮询作业状态
   - 全部进入终态后输出 `nh_ci_artifacts/poll.json`

3. `collect_nh_result.py`
   - 读取 `poll.json`
   - 拉取每个作业日志和详情到 `nh_ci_artifacts/logs/`
   - 输出 `nh_ci_artifacts/summary.json`
   - 只要有失败作业则脚本返回非零，CI 标红

## 配置文件（tests/configs）

默认使用：`tests/configs/nh_jobs.json`。

可从示例复制：

```bash
cp tests/configs/nh_jobs.example.json tests/configs/nh_jobs.json
```

`algorithm` 支持两种模式：

- 复用已有算法：`existing_algorithm_id` 填写已有算法 ID（推荐）
- 需要时新建：`create_payload` 写新建算法 body

`cases[]` 中每个 case 对应一个训练作业，都会关联到上面同一个算法库。

`case.job_payload` 里建议至少包含：

- `algorithmImageUrl`（必填，算法镜像地址）
- `jobType`（建议 `AI_TRAIN`）
- `resource.projectUuid/subMissionName/computeSpecUuid/computeSpecName/workerNum`
- `startCmd`

算法代码来源二选一（不能同时填写）：

- `gitRepoInfo`
- `algoOssVolume`（含 `uuid/bucket`，`subPath` 可选）

## GitLab 变量

必填：

- `NH_APP_KEY`
- `NH_APP_SECRET`
- `NH_USER_ID`（例如 `002268`）
- `NH_V5000_API_BASE`（例如 `http://10.200.110.160:38080`）
- `NH_ENABLE_V5000_CI=1`

建议：

- `NH_GIT_TOKEN`（私有仓库拉取）
- `NH_ALGORITHM_ID`（优先级最高，直接强制复用已有算法）
- `NH_POLL_SECONDS` / `NH_TIMEOUT_SECONDS`

## 运行优先级（算法 ID）

脚本会按以下顺序决定算法：

1. `NH_ALGORITHM_ID`（环境变量）
2. `algorithm.existing_algorithm_id`（配置文件）
3. `algorithm.create_payload`（创建新算法）

这保证了“同一次代码更新，只创建一次算法，全部训练任务共用”。
