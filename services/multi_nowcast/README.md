# 多模型雷达历史回放

研究包中的观测窗口、模型选择、风险规则和天气证据计算由模型服务执行。AgentScope 管理对话、确认与结果，一级产品引用 forecast.npz 和逐帧统计。时间采用相对帧序号。cases、review、weather 是查询，forecast、advance 产生预测产品。

## 部署

和风天气需要在 backend_model 的环境中设置 NOWCAST_QWEATHER_HOST（专属 qweatherapi.com 域名）和 NOWCAST_QWEATHER_API_KEY。天气服务与雷达模型独立。回放可按以下任一方式配置。

- 本地 GPU。参考 model_packages/multi_nowcast/settings.example.json 创建本机配置，填写独立解释器、原研究代码、权重和测试集绝对路径。将 MULTI_NOWCAST_SETTINGS 指向此 JSON。单卡 3090 通常设置 gpu 为 0。由服务在指定模型环境中执行 infer.py。
- 现有 Linux GPU Worker。将 model_packages/multi_nowcast 目录部署至模型机，填写同目录的 settings.json，确认账户可写 jobs 子目录。模型服务设置 NOWCAST_SSH_HOST=user@host 和 NOWCAST_WORKER_PATH=/绝对路径/dispatch.py。需提前核验主机指纹并配置非交互 SSH。启用远端配置时优先使用远端。在原 Worker 提交与轮询协议上通过同一 SSH 账户读取 jobs 目录下对应的 forecast.npz。

RadarCIKM 需要 MS_DIMNet 源码、ckpt-26640.pt（EMA）及 cikm.h5。NJU-CPOL 需要 Work2 双偏振工程、B_best 第 25 轮权重及 nju_cpol_seq20_ordered_event_split.h5。这些资产由研究组单独提供，使用与各模型匹配的 Python 环境。配置文件只允许部署人员维护。首次推理可用原项目 verify_initial.py 对 CIKM-001、NJU-216-000 逐值复核。

回放风险参数沿用 NOWCAST_DBZ_THRESHOLD、NOWCAST_AREA_FRACTION、NOWCAST_RISK_FRAMES，默认值依次为 40、0.01、2。调整后重新起报。所有动作通过统一服务的 ACTIONS 和 execute 进入。
