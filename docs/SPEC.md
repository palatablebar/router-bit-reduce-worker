# 接口与模块规格说明

## 1. 七大领域子包规格

| 子包名称 | 门面文件 | 核心职责 |
| :--- | :--- | :--- |
| `timber_spec_ingest` | `models.py`, `service.py` | 实木密度与刃型候选批解析、因果水位截断、钝刀/空刀位/哨兵掩码、规范排序与摘要 |
| `flute_feed_norm` | `models.py`, `service.py` | 高基线主轴转速与单齿切屑负载平移中心化缩放、可合并分片矩统计、零方差与空桶保护 |
| `cutter_rank_reduce` | `models.py`, `service.py` | 24 位定点十进制多木种刃型分片归约、五态精确等价排序、迟到刀型逆向撤回与序列化 |
| `chipload_grad_step` | `models.py`, `service.py` | 微批与整批精确等价梯度累积、L2 范数限幅、步进衰减调度、换版陈旧梯度隔离清空 |
| `tearout_risk_gate` | `models.py`, `service.py` | 逆纹崩茬与烧焦风险监测、极端分值平移防上下溢归一化权重、按机台维度隔离离群刀型（`shard_id` 级审计）、逐机台推荐单与换刀决策、滚动漂移告警 |
| `tooling_snap_wal` | `models.py`, `service.py` | SQLite WAL 持久化（`tooling_rules` / `cutter_commits` / `chipload_snapshots`）、乐观锁、幂等重放与回滚 |
| `cutter_parity_probe` | `models.py`, `service.py` | 确定性合成工单生成、五态等价与撤回对拍验证器、`tracemalloc` O(N) 吞吐与内存基准 |

## 2. SQLite WAL 表结构

- **`tooling_rules`**：主键 `version`，记录 `rule_name`、`watermark_ts`、`target_chipload_mm`、`max_grad_norm`、`tearout_limit`、`lr_base`、`is_active`、`created_at`。仅允许单个活跃版本。
- **`cutter_commits`**：主键 `commit_key`，记录 `rule_version`、`status`（`COMMITTED` / `RETRACTED`）、`record_count`、`active_count`、`digest`、`payload_json`、`retract_reason`、`created_at`。同一 `commit_key` 相同摘要重放返回 `replayed=true`，摘要冲突抛出 `CommitConflictError`。
- **`chipload_snapshots`**：自增主键 `snapshot_id`，唯一约束 `(rule_version, seq_no)`，保存 `weights_json`、`accum_json`、`audit_json`、`digest`。写入前在 `BEGIN IMMEDIATE` 事务中校验 `expected_seq`，不匹配抛出 `VersionConflictError`。

## 3. HTTP API 契约

服务基于标准库 `http.server.ThreadingHTTPServer` 实现，统一使用 JSON 负载：

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/healthz` | 健康探针，返回 `status`、`active_rule_version`、`watermark_ts` |
| `GET` | `/routes` | 返回全部已注册路由目录 |
| `POST` | `/api/v1/tooling/matches` | 提交 `commit_key` 与 `records` 候选批，执行对齐、排序、风险门控与快照落盘；响应含 `approved_rankings`、`machine_rankings`、`quarantined_audits`（带 `shard_id`）、`cutter_change_decisions`、`effective_ranking_digest` |
| `GET` | `/api/v1/tooling/state` | 查询当前活跃规则版本、权重向量、累加计数、排序榜单及最新快照摘要 |
| `GET` | `/api/v1/tooling/audit` | 查询 WAL 提交/快照审计列表、离群隔离记录、漂移指标与陈旧梯度清空次数 |
| `POST` | `/api/v1/tooling/rollback` | 支持版本回滚（`target_version`）、规则发布（`action=publish`）与迟到批撤回（`action=retract`） |

### 错误状态码约定

- `400 Bad Request`：JSON 非法、缺失必填字段或参数越界。
- `404 Not Found`：未知路由、目标规则版本或撤回键不存在。
- `409 Conflict`：乐观锁版本/序列冲突（`version_conflict`）或幂等提交键摘要冲突（`commit_conflict`）。

## 4. CLI 子命令规格

- `python3 -m router_bit_reduce.cli demo [--items 48] [--db-path :memory:]`：运行全链路对齐、幂等重放与五态对拍，输出结构化 JSON 诊断。
- `python3 -m router_bit_reduce.cli bench [--items 400] [--batches 8]`：执行流式吞吐、P95 延迟与 `tracemalloc` 峰值内存基准。
- `python3 -m router_bit_reduce.cli fault-replay [--items 48]`（别名 `fuzz`）：执行五态等价、高基线偏移、极端分值、迟到撤回、并发乐观锁冲突与版本回滚回归验证。
- `python3 -m router_bit_reduce.cli serve [--host 127.0.0.1] [--port 8000] [--db-path :memory:]`：启动 HTTP API 服务。

## 5. 机台级风险隔离与换刀决策契约

- **机台分片桶**：`ShardAccumulatorState.shard_buckets` 以 `木种::刀型::机台` 为键镜像同一组定点 Decimal 累加和，随 `reduce_shard` / `merge_shards` / `retract_shard` 结合律维护并序列化进 WAL 快照，但不计入 `state_digest`，既有摘要与五态等价契约保持不变。
- **机台级隔离**：`TearoutRiskGateService.evaluate_state` 先在 `(木种, 刀型, 机台)` 均值上判定崩茬/烧焦风险，仅将涉险机台的贡献经 `isolate_shard_buckets` 精确 Decimal 减法移出有效状态；被隔离刀型退出该机推荐单，其余刀型评分与健康机台同款推荐不受影响。
- **换刀决策**：每条隔离审计产出 `cutter_change_decisions`——存在本机可用已批准替代刀型时 `switch_cutter`（不停机、不伤料），无替代时 `stop_and_inspect`（宁可误交期也不伤料），低于隔离阈值的预警级风险 `keep_running`（不急停，继续监控），均附数值化理由。
- **处置一致性**：`verify_five_state_parity` 除排序与梯度外，对隔离集合、换刀决策、逐机台推荐单与有效排序摘要做逐模式精确对拍，覆盖钝刀、极端转速与转速不变（零方差）批次。

## 6. 第二阶段演进契约预留

- **混合微批动态打包接口**：后续可在 `IngestBatchPolicy` 新增 `packing_bucket_mm` 字段，并在 `FluteFeedNormService` 中按分箱合并统计，保持现有五态等价校验契约不变。
- **影子版本对比快照**：后续可在 `chipload_snapshots` 增加可选 `shadow_rule_version` 扩展表，实现灰度版本与主版本并行对拍及无损回滚。
- **分片置信权重降权策略**：后续可在 `TearoutGateConfig` 增加按 `shard_id` 维度的动态降权表，对持续产生高崩茬告警的机床分片自动平滑降权。
