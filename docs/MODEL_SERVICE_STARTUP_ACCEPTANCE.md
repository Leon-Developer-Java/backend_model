# 8006 启动遗漏修复验收 — 2026-10-15

原根启动脚本和生命周期服务清单未包含 backend_model，根 README 也要求手动启动；本机公共环境缺少模型依赖，原 CUDA requirements 无法直接用于 macOS ARM。不是端口占用或 WRF 任务引起。

默认启动、停止及端口归属检查现包含模型服务；新增 --only-model 只补启动 8006。独立 backend_model/.venv 安装 requirements-macos.txt，原 CUDA 文件不变。启动前检查依赖，日志追加保存。模型健康接口增加只读活动计数；有运行或排队任务、未知健康或身份冲突时拒绝停止，不强杀。

验证：11 项模型生命周期回归及 7 项既有 WRF 维护回归通过；11 项模型任务及短临运行回归通过，共 29 项。包括真实 Bash 启动编排、单服务分支、旧日志保留、未知状态拒绝及 PID 复用保护。Bash 语法、pip check 和模型仓库 diff --check 通过。未运行依赖真实 ERA5 样本的完整模型测试。

通过持久 Terminal 执行 ./start.sh --only-model，8006 实际启动成功；九项监听归属及就绪均核验。AgentScope 8012 返回 status=ok，redis/auth/data/upload/model/wrf/business_adapter 均 ok；认证模型目录读取两项。重复 --only-model 被端口保护拒绝，没有重复启动。

原 WRF 三张任务/尝试/恢复表逐项相同，任务日志哈希相同，原服务日志字节前缀保留，模型数据/输出资产未变；没有提交推理或 WRF 计算。验收期间另观察到 WRF 和 AgentScope API 在 19:38:08 被另一个父进程重载，本次 Terminal 仅启动模型；不将这两项身份变化描述为本次脚本保持不变。其余六项原服务身份一致，最新九项服务健康均通过。

模型当前使用 CPU；短临 checkpoint ckpt-37440-model-state.pt 仍缺失，健康报告 missing_assets。本次只证明服务及 AgentScope 依赖恢复，不证明模型推理或科学结果。

证据：根 .run/wrf-refactor/model-startup-20261015/ 中 before.json、wrf-before.json、health-after.json、preservation-proof.json、duplicate-start.txt 及 environment-install.log。保留所有基线，不清理业务任务、参数或日志。
