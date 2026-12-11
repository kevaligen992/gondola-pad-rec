> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# gondola_pad_rec — 山地缆车脱挂抱索器防滑衬垫匹配微批分片聚合与数值对齐

面向山地脱挂式抱索器索道巡检与维护场景的纯 Python 3.11 标准库推荐与数值对齐引擎。系统接收各索道站段上传的抱索器工况遥测与橡胶/聚氨酯防滑衬垫候选批次，在微批切分、乱序到达、分片并行归约与规则换版条件下，输出数值一致的衬垫摩擦适配权重与确定性候选排序。

## 本机快速验证与 CLI 探测

本项目零第三方依赖，仅使用 Python 3.11 标准库，可在本机直接运行全部单测与诊断子命令：

```bash
# 运行完整单元测试套件（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 如本机已安装 pytest，也可直接执行
PYTHONPATH=src pytest -q

# 运行端到端山地索道衬垫匹配示例
PYTHONPATH=src python3 -m gondola_pad_rec demo

# 运行 O(N) 吞吐、P95 延迟与 tracemalloc 内存峰值基准
PYTHONPATH=src python3 -m gondola_pad_rec bench --grips 600 --batch-size 16

# 运行故障回放（传感器失效分片隔离、空吊厢掩码、换版清零与五态一致性核验）
PYTHONPATH=src python3 -m gondola_pad_rec fault-replay

# 启动本机 HTTP 诊断与排序服务
PYTHONPATH=src python3 -m gondola_pad_rec serve --host 127.0.0.1 --port 18558 --db /tmp/gondola_pad_ledger.sqlite3
```

## 核心子包与处理链路

源码位于 `src/gondola_pad_rec/`，按严格有向无环依赖划分为 7 个职责独立的业务子包：

1. `grip_manifest`：索道段脱挂抱索器工况与衬垫候选批次接入、半开巡检时间窗边界裁剪、空吊厢与填充槽位掩码标记、规范键微批切分。
2. `friction_scale`：按安全规则代次版本化的坡度/结冰湿度/钢丝绳直径/抱索夹紧力特征缩放，隔离缺失哨兵、防零方差除零并稳健映射极端量级输入。
3. `slope_sentinel`：识别结冰卡阻与张力传感器失效分片并降权隔离，同时保留高坡度、强横风、低温结冰等真实雪季长尾索道工况。
4. `cable_reduce`：多索道站分片确定性归约，采用规范排序、双分量补偿精确累加与锚点平移二阶矩归约，保证单条、微批、合批、乱序与不均分片五态数值严格一致。
5. `liner_scorer`：规则代次锁定的衬垫精排模型，提供稳定化得分计算、微批梯度累积与边界统一裁剪步进、换版强制清零隔离及确定性并列打破。
6. `lift_ledger`：基于 SQLite WAL 的检查点账本，提供规则版本登记、批次摘要幂等去重与同号异数据拒收、乐观锁版本冲突拦截、请求信封持久化、分片撤回墓碑与全量重建、两阶段复核工单及重启恢复对账。
7. `clamp_replay`：批前/批后排序一致性对账、五态等价对拍验证器以及线性复杂度吞吐、P95 时延与内存峰值基准。

## HTTP 接口一览

服务监听默认容器端口 `8080`（宿主机映射 `18558`），提供以下 JSON 接口：

- `GET /healthz`：服务探活与账本状态检查
- `GET /routes`：列出当前注册的全部业务路由
- `POST /ropeway/liners/rank`：提交索道工况与候选衬垫微批，返回排序结果、归约摘要与账本回执；同号换数据返回 `409 idempotency_conflict`，原样重试返回原回执且不重复入账
- `GET /ropeway/ledger`：查询当前规则版本、最新精排权重检查点、已提交批次、分片墓碑与复核工单
- `GET /ropeway/board`：查询当前生效榜版本（revision、权重、已撤分片与待复核工单）
- `POST /ropeway/board/query`：按当前生效权重只读查榜，不提交、不推进权重（复核期间班组仍可查榜）
- `POST /ropeway/shards/retract`：确认撤回指定异常索道站分片；以持久化墓碑 + 全量确定性重建发布新榜，同批正常站与后续批次贡献保留，接连撤回不复活已撤数据
- `POST /ropeway/shards/retract/requests` / `confirm` / `cancel`：两阶段复核工作流（pending 期间旧榜继续服务，confirm 后重建换榜）；`GET /ropeway/shards/retract/requests` 与 `GET /ropeway/retractions` 列工单
- `POST /ropeway/rules`：注册或切换安全匹配规则代次并触发权重基线初始化

撤回重建与恢复语义、新榜生效时点及数据契约详见 [docs/SPEC.md](docs/SPEC.md) 第 3 节与 [docs/DESIGN.md](docs/DESIGN.md) 3.3。

## 可选容器化部署

如需通过容器运行 HTTP 服务（单容器纯 Python 3.11 镜像，无外部数据库依赖），可在项目根目录执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18558/healthz
docker compose down
```
