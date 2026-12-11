> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 木工数控刀具刃型木种适配微批分片聚合与重排等价（`router_bit_reduce`）

基于纯 Python 3.11 标准库实现的数控木工刀具刃型木种适配排序引擎。系统通过 24 位定点十进制分片归约、平移中心矩特征缩放、微批梯度累积、逆纹崩茬风险门控与 SQLite WAL 乐观锁快照，保障候选批在逐条、微批、整批、乱序与多分片五种执行模式下产出严格等价的刃型适配排序与参数更新。

## 本地纯 Python 运行与测试

项目零第三方依赖，仅使用 Python 3.11 标准库，可直接在本地运行全量单元测试与命令行诊断：

```bash
# 运行全部 8 个测试文件（预计 < 0.6s）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接执行
pytest -q

# 运行端到端诊断演示（输出 JSON 摘要）
PYTHONPATH=src python3 -m router_bit_reduce.cli demo --items 48

# 运行流式吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m router_bit_reduce.cli bench --items 400 --batches 8

# 运行五态重排等价、乐观锁冲突、迟到撤回与版本回滚回归验证
PYTHONPATH=src python3 -m router_bit_reduce.cli fault-replay --items 48

# 启动本地纯标准库 HTTP 服务
PYTHONPATH=src python3 -m router_bit_reduce.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与七个独立领域模块

代码位于 `src/router_bit_reduce/`，模块间保持严格有向无环依赖，仅通过各子包 `models.py`、`service.py` 公开门面交互：

- `timber_spec_ingest`：实木板材密度与数控刃型候选接入、因果水位截断（拦截未来时间戳）、钝刀/空刀位/非有限值零贡献掩码及规范排序。
- `flute_feed_norm`：高基线主轴转速与单齿切屑负载平移中心化缩放、可合并分片矩统计、零方差与空木种桶安全保护。
- `cutter_rank_reduce`：基于 24 位定点十进制上下文的多木种刃型特征分片归约、五态精确等价重排与迟到刀型精准撤回。
- `chipload_grad_step`：切屑负载排序权重微批梯度累积、L2 范数限幅、步进衰减调度与规则换版陈旧梯度隔离清空。
- `tearout_risk_gate`：逆纹崩茬与烧焦风险监测、极端分值平移防上下溢归一化权重、**按机台（`shard_id`）维度隔离离群刀型**（磨损主轴只退出本机推荐，健康机台仍可选同款，且被隔离数据不再参与其余刀型评分）、换刀决策（`switch_cutter` / `stop_and_inspect` / `keep_running`，附理由）与有界滚动漂移告警。
- `tooling_snap_wal`：SQLite WAL 规则与快照库（`tooling_rules`、`cutter_commits`、`chipload_snapshots`），支持 `BEGIN IMMEDIATE` 乐观锁、幂等重放与版本回滚。
- `cutter_parity_probe`：确定性合成工单生成、五态等价对拍验证器与 `tracemalloc` O(N) 内存基准。

详细设计与第二阶段演进扩展点（动态混合微批打包对齐、双版本影子回滚隔离、自适应离群分片降权）见 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## HTTP API 端点

服务提供以下标准库 JSON 接口：

- `GET /healthz`：服务存活与当前活跃规则版本探针
- `GET /routes`：查询全部已注册 HTTP 路由
- `POST /api/v1/tooling/matches`：提交刀具候选批并执行幂等对齐、重排、风险隔离与快照落盘；响应含 `approved_rankings`（剔除涉险机台贡献后的有效评分）、`machine_rankings`（逐机台推荐单）、`quarantined_audits`（带 `shard_id` 的机台级隔离审计）、`cutter_change_decisions`（是否换刀及理由）与 `effective_ranking_digest`
- `GET /api/v1/tooling/state`：查询当前活跃规则、权重向量、排序榜单与快照摘要
- `GET /api/v1/tooling/audit`：查询 WAL 提交记录、快照审计、离群隔离与漂移状态
- `POST /api/v1/tooling/rollback`：执行版本回滚、新规则发布或迟到批撤回

## 容器化部署（可选）

如需使用容器独立运行 HTTP 服务（宿主机端口映射 `18471 -> 8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18471/healthz
```
