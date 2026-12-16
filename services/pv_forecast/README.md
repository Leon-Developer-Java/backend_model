# 光伏功率预测

由 `PV-Agent接入包.zip` 移植。“功率预测”写入一级产品索引，“异常报告”写入二级产品索引。目录、气象查询、回测、异常检测和训练由任务记录保存。运行时通过现有模型服务和 AgentScope 接入，直接读取原包九站 CSV，原包的 MySQL 备份与用户会话不参与部署。

## 部署资产

下表路径相对接入包根目录和 `backend_model`。在其他机器上部署时按原子目录结构复制。项目 Git 忽略检查点文件，需从接入包单独提供。

| 接入包内路径 | 部署路径 | 内容 |
|---|---|---|
| `data/站点功率CSV/` | `model_packages/pv_forecast/stations/` | 9 站历史功率，可用环境变量 `PV_STATION_ROOT` 指向同格式目录 |
| `backend/models/lstm/` | `model_packages/pv_forecast/checkpoints/` | 1 至 4 号站的 4 份随包权重 |
| `backend/data/era5/` | `model_packages/pv_forecast/era5/` | 部分站点和时段的 ERA5 缓存 |

运行依赖见模型服务的 `requirements.txt`。站点 ERA5 资料缺失时调用 CDS，凭据使用当前模型服务账户的 `.cdsapirc`。可写目录默认 `data/pv_forecast/`，通过 `PV_STATE_ROOT` 可覆盖。该目录保存 ERA5 增量缓存和按用户隔离的模型。重新训练使用个人副本，运行时优先选择该用户的副本。

## 时间与结果

站点 CSV 没有时区字段，按贵州当地时间 UTC+8 解释；ERA5 时段使用 UTC。实测资料截止日期因站而异，请先查 `stations`。例：`power_predict` 传入 `{"station_id":"1"}`，原包末时次为 2024-10-31 18:00，输出 2024-11-01 09:00 至 18:00 的 37 点曲线。模型预处理沿用接入包的缺时补零和白昼掩膜。若下一个白昼末端超出模型单次 24 小时输出，使用已预测序列继续推演，并在 `recursive_hours` 中标注递推时长。
