# 数据契约与接口规范（gondola_pad_rec）

## 1. 核心数据契约

### 1.1 抱索器与衬垫候选记录（`GripCandidateRecord`）

| 字段名 | 类型 | 说明与约束 |
| --- | --- | --- |
| `grip_id` | `str` | 脱挂抱索器唯一编号（如 `G-014`） |
| `station_id` | `str` | 索道站段编号（如 `ST-NORTH-02`） |
| `liner_lot` | `str` | 防滑橡胶/聚氨酯衬垫批次编号（如 `PU82-L04`） |
| `rule_gen` | `str` | 绑定的安全匹配规则代次（如 `RG-2026.04`） |
| `observed_ts` | `int` | 标准化后的 UTC 秒级时间戳 |
| `features` | `tuple[float, ...]` | 8 维工况与衬垫特征，顺序固定为 `ropeway_spec.json` 定义 |
| `cabin_load_kg` | `float` | 吊厢有效载荷（kg），空吊厢为 `0.0` |
| `is_padding` | `bool` | 是否为固定批次宽度填充槽位 |
| `is_empty_cabin` | `bool` | 是否为空载/检修吊厢 |
| `target_grip_margin` | `float` | 巡检标定摩擦安全余量标签（0.0 ~ 1.0） |
| `offset_odometer_m` | `float` | 累计运行里程偏置（可高达 `1e9 + delta`） |

固定 8 维特征顺序：
1. `slope_deg`（索道段坡度，度）
2. `icing_humidity_pct`（结冰相对湿度，%）
3. `cable_diameter_mm`（承载钢丝绳直径，mm）
4. `clamp_force_kn`（抱索器夹紧力，kN）
5. `cabin_load_kg`（吊厢载荷，kg）
6. `crosswind_mps`（横向风速，m/s）
7. `sheave_temp_c`（索轮表面温度，°C）
8. `liner_shore_a`（衬垫肖氏硬度 A）

### 1.2 巡检时间窗边界规则
- 所有时间窗采用半开区间 `[window_start_ts, window_end_ts)`。
- 输入支持整数 Unix 秒时间戳或带时区偏移的 ISO-8601 字符串，统一换算为 UTC 整数秒后判定。
- `observed_ts < window_start_ts` 或 `observed_ts >= window_end_ts` 的记录被归入窗口外并计数剔除。

### 1.3 特征缩放与哨兵隔离规范
- 缺失哨兵集合：`None`、`NaN`、`±Inf` 以及配置文件声明的哨兵值（默认 `-999.0`, `-9999.0`, `999999.0`）。
- 哨兵位置在 `valid_mask` 中标记为 `False`，输出特征值置 `0.0`，不参与梯度或统计累积。
- 零方差防护：当规则代次 `std <= dynamic_floor` 时，标准化输出严格返回 `0.0`。
- 极端量级稳健映射：当 `|x|` 超过 `extreme_threshold` 或低至 `1e-120` 级别时，采用符号保序的对数压缩与防下溢缩放映射，确保不产生 `OverflowError`、`Inf` 或 `NaN`。

### 1.4 离群站段隔离与雪季长尾保留规范
- 物理越界（例如钢丝绳直径超出 `[28.0, 68.0]` mm、夹紧力超出 `[12.0, 65.0]` kN 或存在传感器倒挂矛盾）的分片记录判定为异常。
- 若样本同时满足高坡度（`>= 32°`）、强横风（`>= 18 m/s`）、低温（`<= -10°C`）与高结冰湿度（`>= 75%`）且夹紧力与钢丝绳规格保持物理自洽，则标记 `long_tail_preserved=True` 并保留完整信任权重 `1.0`。
- 若单索道站分片异常占比超限或残差偏离超过阈值，按策略将该站分片降权至 `0.25` 或隔离至 `0.0`。

## 2. 数值对齐与精度要求

| 校验项 | 容差/约束 |
| --- | --- |
| 单条 / 微批 / 合批 / 乱序 / 分片切分五态均值与方差差 | `<= 1e-11` |
| 大偏移（`1e9 + delta`）二阶方差相对误差 | `<= 1e-10` |
| 填充空吊厢前后精排权重与分数差 | `<= 1e-12` |
| 微批拆分与合批更新后权重最大绝对差 | `<= 1e-11` |
| 并列得分候选衬垫排序 | 严格按 `(-rounded_score, liner_lot, grip_id)` 确定性打破 |
| 规则换版残留检查 | 换版后旧代次梯度缓冲与动量严格归零 |

## 3. HTTP API 规范

### `GET /healthz`
返回 `200 OK`：
```json
{"status": "ok", "service": "gondola_pad_rec", "active_rule_gen": "RG-2026.04", "revision": 1}
```

### `GET /routes`
返回 `200 OK`，包含全部支持路由列表与方法说明。

### `POST /ropeway/liners/rank`
请求体：
```json
{
  "batch_id": "BATCH-20261210-01",
  "idempotency_key": "IDEM-001",
  "rule_gen": "RG-2026.04",
  "expected_revision": 0,
  "window_start_ts": 1765300000,
  "window_end_ts": 1765303600,
  "microbatch_size": 4,
  "apply_update": true,
  "records": [ ... ]
}
```
响应体返回 `ranked_liners`、`reduction_summary`、`sentinel_report`、`checkpoint` 与 `idempotent_replay` 标志；乐观锁冲突返回 `409 Conflict`。

**幂等号守卫**：`idempotency_key`（缺省取 `batch_id`）与 `batch_id` 均为去重身份。请求的业务内容（规则代次、时间窗、微批宽度、`apply_update`、`pad_to_width` 与全部 records 的规范指纹）在首次入账时持久化。
- 同一身份号 + 完全相同的请求：不重复入账、不推进 revision，直接返回首次回执的完整响应体（含原 `checkpoint.revision`）。
- 同一身份号或同一 `batch_id` 但业务指纹不同（“同号换数据”）：在事务内拒收，返回 `409 {"error":"idempotency_conflict"}`，不写入任何检查点或回执。
- 每次 rank 请求的完整可重放信封（原始 records 与处理选项）存入 `batch_request_payloads`，供撤回后的确定性重建。

### `GET /ropeway/ledger`
返回已注册规则代次列表、当前检查点快照、历史批次与分片提交记录，以及 `retraction_requests` 复核工单列表。

### `GET /ropeway/board`
返回当前**生效榜版本**：激活规则代次、`effective_revision`、发布时间、当前权重、`step_count`、全部持久化撤回墓碑 `excluded_shards` 与待复核工单数量。

### `POST /ropeway/board/query`
请求体与 `/ropeway/liners/rank` 相同，但只按当前生效检查点权重做只读排序，返回 `ranked_liners` 与 `effective_revision`，**不**入账、不推进权重；复核期间班组可用它持续查榜。

### `POST /ropeway/shards/retract`
请求体：`{"shard_id": "ST-NORTH-02#BATCH-01", "reason": "late_sensor_recheck"}`。

这是**已确认撤回**入口，语义为墓碑驱动的全量重建，而非回滚到某个历史检查点：
1. 校验分片存在且未撤回（未知 → `404`，重复撤回 → `409`）；
2. 将该 `(batch_id, station_id)` 加入持久化墓碑集（`shard_commits.retracted=1`，SQLite WAL 落盘）；
3. 从规则代次 revision 0 基线开始，按提交顺序重放该代次全部已持久化批次，逐批剔除所有已墓碑分片的 records，执行与首次入账完全相同的接入→哨兵→缩放→归约→梯度累积→逻辑步；
4. 在**单个事务**内写入新的单调 `revision` 重建检查点（`batch_id=RETRACT:<shard_id>`）并提交；流水线在同一把操作锁内把内存引擎切换到该检查点。

因此撤回生效后，权重与推荐榜与“该误报分片从未上报”的反事实世界严格一致（同批正常站与所有后续批次的贡献全部保留）；接连撤回时墓碑集累积，每次都基于全部留存历史重建，已撤数据不会经旧检查点复活。响应 `200` 含 `retracted`、`restored_checkpoint`（新重建快照）、`effective.effective_revision/timing` 与 `rebuild.excluded_shards/replayed_batches`。

**新榜生效时点**：重建检查点事务提交、且流水线引擎切换完成的临界区结束时立即生效（同步、原子、无异步发布窗口）；在此之前 `/healthz`、`GET /ropeway/board` 与 `/ropeway/board/query` 仍返回旧生效版本。

### 两阶段复核工作流（复核期查榜 / 确认后换榜）
- `POST /ropeway/shards/retract/requests`（别名 `.../retract/request`，或在 `/ropeway/shards/retract` 上带 `"review": true` / `"action": "request"`）：创建 `pending` 复核工单（`retraction_requests` 表持久化）。**不**置墓碑、**不**改权重、**不**换榜；返回 `request_id` 与当前 `effective_revision`，班组在复核期间继续查询旧榜。同一分片重复申请返回同一 pending 工单。
- `POST /ropeway/shards/retract/confirm`：体为 `{"request_id": "RR-..."}` 或 `{"shard_id": "..."}`；校验工单为 `pending`（未知 → `404`，已决定 → `409`），随后执行上述同一重建发布流程，并在同一事务把工单置为 `confirmed`。确认完成后受影响推荐立即不再出现于新榜。
- `POST /ropeway/shards/retract/cancel`：体为 `{"request_id": "RR-...", "note": "..."}`；工单置 `cancelled`，分片保持已提交、榜单不变。
- `GET /ropeway/shards/retract/requests?status=pending|confirmed|cancelled` 与 `GET /ropeway/retractions`：列出复核工单。
- 直接调用 `POST /ropeway/shards/retract` 撤回某分片时，若该分片存在 pending 工单，会在同一事务内自动确认该工单。

中断恢复（以同一 SQLite 文件重启进程）或规则代次切换/切回后，流水线启动与换版时都会按“持久化批次 + 墓碑集”重放对账：若最新检查点与重建结果漂移超过 `1e-12`，追加 `RECOVERY-REBUILD:<gen>` 修复检查点；已撤记录在任何恢复/换版路径下都不能重新入榜。

### `POST /ropeway/rules`
请求体：`{"rule_gen": "RG-2026.05", "feature_dim": 8, "initial_weights": [...], "activate": true}`。
注册新安全规则代次，若 `activate=true` 则切换激活代次并清空历史累积梯度；缩放 profile 同步持久化，切回历史代次时按其墓碑集重建权重。

## 4. 二期契约预留说明

1. `GripCandidateRecord` 预留 `extra_tags` 扩展映射字段，供二期接入双钳口左右磨损差与弹性体温度标定批次号，不影响当前 8 维核心特征顺序。
2. `POST /ropeway/liners/rank` 保留可选 `replay_mode` 扩展字段，供二期接入跨索道离线日志分段回放。
