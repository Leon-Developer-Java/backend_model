> 2026-10-16 恢复完成：仓库从退役前归档恢复，macOS使用独立 .venv 和 requirements-macos.txt；由根 start/stop 管理，--only-model只补启动8006。有活动或排队模型任务拒绝停止；模型权重缺失不等于推理就绪。 实际加载及验证见工作区 `docs/MODEL_RESTORATION_20261016.md`。

# 专用模型后端

## 2026-11-17 历史记录保护修复与加载边界

服务启动及定时预报均不再清理历史任务、原始输入和结果；请求失败后已经接收的输入也保留。原 `cleanup_model_artifacts`、`cleanup_expired_results` 删除入口直接拒绝执行，不能用保留天数、重启或内部调用代替用户授权。GFS 原定时预报配置及数值计算规则保持；本轮没有发起真实计算。

路径解析与维护门禁共用 `runtime_paths.py`：相对路径必须以已核验的模型服务工作目录解释，不能使用维护终端或工作区根目录；空路径、目录缺失、未知任务和身份冲突均不能被当成“没有历史数据”。健康接口兼容增加 `retention_cleanup=user-confirmed-only` 和不包含原始路径的 `runtime_path_fingerprint`。`scripts/model_maintenance_probe.py` 只读核验受管进程、端口归属、实时路径指纹、任务活动及文件清单，检查结束再次复核进程身份。仍运行旧代码的进程没有此证明时门禁拒绝；不能强行绕过。

清理必须先用 `scripts/model_cleanup_plan.py --service-cwd <已核验的绝对服务工作目录> --output <新清单文件>` 生成只读清单，列明精确目录、任务绑定、文件数量、字节数和 SHA-256，再交用户确认。14/30天只用于推荐清单，不能授权自动删除。活跃/未知任务、缺少记录的结果、跨任务引用、符号链接及共享硬链接均保留并报告。工具没有执行或删除参数；用户确认后另行安排受控清理，执行前重新核验原清单和使用情况并保存必要备份。维护备份、异常记录和验收证据不属于清理候选。

初次隔离回归模型68通过、展示16通过、上传8通过；另1项既有真实73小时GFS样本测试未启用。提交验证另补CI隔离保护回归，`Model Safety CI` 对每次推送运行完整 `tests/`。完整说明见 [历史保护与验收边界](docs/MODEL_RETENTION_SAFETY.md)。测试依赖安装后使用 `python -B -m pytest -q -p no:cacheprovider tests`；不得把真实环境文件、任务和结果作为夹具。

本次本地实例没有重启8006，原进程仍是旧逻辑，提交和CI通过不能替代维护加载。11月17日维护丢失的一条覆冰任务原记录及结果尚未恢复；原始失败证据与备份保留在工作区私有维护目录，维护数据保留验收仍未通过。后续实际加载仍须单独获得维护授权，不得强制重启。

`backend_model` 是 weatherProject 中承载气象专用模型推理的独立 FastAPI 服务，默认端口为 `8006`。它负责模型目录、输入校验、模型加载、异步任务、结果持久化和前端可访问的输出资源。

当前已接入 MotiPre 降水短临预报和吉林省 24 小时覆冰预测。后续接入其他模型时，应复用这里的服务边界和任务协议，不要把训练工程直接复制进后端。

## 当前状态

已经实现：

- FastAPI 服务、CORS 和基于角色的接口鉴权；
- 单进程异步任务队列、状态持久化和取消请求；
- 模型懒加载与单 GPU 串行推理；
- MotiPre 默认 5 帧历史输入的业务预报，以及可选的 25 帧离线评估流程；
- 覆冰预测的 GFS 自动下载、定时预生成，以及 GFS/完整 ERA5 NetCDF 上传入口；结果按吉林省网格生成连续覆冰场；
- 真实值、预测值、指标、数组和地图图层输出；
- 任务查询、结果查询和静态资源访问接口；
- 不依赖生产权重的单元测试。

模型按 `model_id` 选择各自的输入校验和运行服务。新增模型仍需在 `main.py` 注册并明确其输入、输出与任务实现；单独添加 `manifest.json` 不会自动完成接入。

## 提交 GitHub 时保留什么

建议提交：

```text
backend_model/
├─ .env.example
├─ .gitignore
├─ README.md
├─ auth.py
├─ main.py
├─ task_manager.py
├─ requirements.txt
├─ requirements-dev.txt
├─ run_fixed_nowcast.py
├─ model_packages/
├─ model_runtime/
├─ services/
└─ tests/
```

不要提交：

- `.env`、真实密钥和用户凭据；
- `data/` 中的上传文件、任务状态和业务样例；
- `outputs/` 中的预测结果、图片、数组和指标；
- `__pycache__/`、`tests/.tmp/`、日志和覆盖率文件；
- 普通 Git 无法承载的大模型权重。

当前 MotiPre 生产权重约 `565.52 MiB`，超过 GitHub 普通单文件 `100 MiB` 限制。它在本机仍是运行必需资产，但已由 `.gitignore` 排除。团队应通过对象存储、Release 资产、部署制品或明确配置的 Git LFS 交付权重。

不要因为权重未提交，就在代码中写入某台机器的绝对路径。统一通过环境变量或部署脚本提供权重位置。

## 目录职责

```text
backend_model/
├─ main.py                         # HTTP API、模型目录、上传和任务提交
├─ auth.py                         # JWT 校验和角色权限
├─ task_manager.py                 # 队列、状态持久化、取消和服务调用
├─ model_runtime/                  # 多入口可复用的读取、推理和指标逻辑
├─ model_packages/
│  └─ {model_id}/                  # 可部署的网络定义、参数和权重目录
├─ services/
│  └─ {model_id}/                  # 业务输入编排、推理适配和结果写出
├─ tests/                          # 快速单元测试
├─ data/                           # 运行时生成，不提交
└─ outputs/                        # 运行时生成，不提交
```

职责划分原则：

- `model_packages/` 只放推理真正需要的网络定义与配置；
- `services/` 把业务文件转换为模型张量，并把输出转换为统一结果；
- `model_runtime/` 只放确实被多个入口复用的能力；
- `main.py` 处理 HTTP，不编写模型数学逻辑；
- `task_manager.py` 管理任务状态，不理解具体气象变量；
- 训练脚本、优化器、训练集和实验日志留在研究仓库。

## 快速启动

### 1. 环境

当前阶段使用统一的 Conda 环境 `weather_model`，核心 API、覆冰预测和雷达短临一次性安装、一起运行。环境固定为 Python 3.10 和项目已验证的 Torch 2.3.1 + CUDA 11.8。

首次配置：

```powershell
conda create -n weather_model python=3.10 pip -y
conda activate weather_model
cd backend_model
python -m pip install --upgrade pip
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

测试依赖：

```powershell
python -m pip install -r requirements-dev.txt
```

`requirements.txt` 已包含核心、覆冰、雷达和 CUDA 11.8 版 PyTorch 的完整依赖。当前先保持单环境方案，后续模型增多或出现版本冲突时再拆分。

### macOS 本地工作区环境

根启动脚本使用独立 Python 3.11 环境，避免污染 WRF 和公共 Conda 环境：

```bash
cd backend_model
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-macos.txt
cd ..
./start.sh --only-model
```

`requirements-macos.txt` 保留原依赖版本，使用 macOS 可安装的 PyTorch 包；CUDA 环境继续使用原 `requirements.txt`。版本来源见 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)。默认整组 `start.sh` / `stop.sh` 已包含 8006；启动只检查环境，不自动安装依赖。停止会检查实际排队和运行任务，未知状态拒绝停止，并保留日志。

API 在线不代表所有模型权重已配置。健康接口的 `nowcast.status=missing_assets` 仍明确报告缺失权重；不要把 AgentScope 依赖健康恢复当作推理验收。此次实际验收见 [启动修复记录](docs/MODEL_SERVICE_STARTUP_ACCEPTANCE.md)。

### 2. 配置

```powershell
Copy-Item .env.example .env
```

主要环境变量：

| 变量 | 作用 | 默认值 |
|---|---|---|
| `JWT_SECRET` | 与 `backend_auth` 共用的 JWT 密钥 | 必填，无默认值，至少32字节 |
| `CORS_ORIGINS` | 允许访问服务的前端来源 | 本地前端端口 |
| `NOWCAST_CHECKPOINT` | MotiPre 权重路径 | `model_packages/.../checkpoints/...pt` |
| `NOWCAST_PARAMS` | MotiPre 参数文件 | `model_packages/.../motipre_params.json` |
| `MODEL_DEVICE` | `auto`、`cuda` 或 `cpu` | `auto` |
| `MODEL_PRECISION` | `fp32` 或 `fp16` | `fp32` |
| `MODEL_OUTPUT_DIR` | 模型结果目录 | `outputs/runs` |
| `MODEL_TASK_DATA_DIR` | 上传文件和任务状态目录 | `data/model_runs` |
| `MODEL_MAX_FILE_BYTES` | 单文件上传上限 | 100 MiB |
| `MODEL_MAX_TOTAL_BYTES` | 单任务上传总上限 | 1 GiB |
| `NOWCAST_NETCDF_ENGINE` | NetCDF 读取引擎 | `netcdf4` |
| `NOWCAST_FALLBACK_VARIABLE` | 可选备用雷达变量 | 关闭 |
| `NOWCAST_MIN_VISIBLE_DBZ` | 雷达 WebP 的最低可见值 | `5.0` |
| `ICING_BOUNDARY_FILE` | 吉林省行政边界 GeoJSON | `services/icing_prediction/assets/jilin_boundary.geojson` |
| `ICING_WIRE_DIAMETER_M` | 覆冰公式线径（米） | `0.026` |
| `ICING_STEP_SECONDS` | 覆冰逐时积分步长（秒） | `3600` |
| `ICING_THICK_FACTOR` | 覆冰厚度修正系数 | `1.0` |
| `ICING_INITIAL_THICKNESS_MM` | 无历史状态时的冷启动冰厚 | `0` |
| `ICING_STATE_DIR` | 自动预报二维冰厚状态目录 | `outputs/icing_state` |
| `ICING_STATE_BACKFILL_HOURS` | 状态缺失时回算的历史 GFS 时长 | `72` |
| `ICING_CLOUD_WATER_CORRECTION` | 云水物理分支校准系数 | `0.01` |
| `ICING_MELT_*` | 正温、风和降雨消融系数 | 见 `.env.example` |
| `GFS_FORECAST_HOURS` | 每次 GFS 预报时长 | `24` |
| `GFS_SCHEDULE_ENABLED` | 是否启用自动 GFS 覆冰任务 | `true` |
| `GFS_SCHEDULE_INTERVAL_HOURS` | 自动更新间隔（可选 6、12、24） | `6` |
| `GFS_SCHEDULE_MINUTE_LOCAL` | 每个北京时间周期的触发分钟 | `30` |
| `GFS_ICE_NORTH/WEST/SOUTH/EAST` | GFS 子区域范围 | 吉林省及周边缓冲区 |

新增模型的环境变量应使用独立前缀，例如 `WIND_*`、`TYPHOON_*`，不要继续堆叠到 `NOWCAST_*` 下。

### 覆冰预测输入与结果

`icing_prediction` 默认通过 NOAA NOMADS 下载最新可用的 GFS 0.25° 区域预报，并计算未来 24 小时。默认在北京时间 `00:30、06:30、12:30、18:30` 自动建任务，每个 GFS 周期只创建一次；前端也可随时通过 `POST /api/model-runs/icing-gfs` 创建按需任务。下载的字段包括 2m 气温/露点、10m 风、累积降水，以及可用时的 850–1000 hPa 云水。

厚度是逐时**净冰厚**：`上一时次厚度 + 本时次增长 − 本时次实际消融`，下限为 `0 mm`。自动任务会从新 GFS 周期的 f000 时刻读取同网格、同有效时刻的上一业务状态；首次部署或状态断档时会回算最近 `72` 小时的历史 GFS，回算无法完成才以 `0 mm` 冷启动，并在结果中标注。它不是“每小时新增量之和”。地图只显示仍有可见冰厚的点位；即使当前时次无新增覆冰、但尚未完全消融，也会继续显示。点位颜色按任务统一色标从低到高编码厚度，悬停可查看当前净冰厚、冰型、增长量和消融量。

原有上传入口仍保留用于兼容和情景分析：NetCDF 必须包含至少 2 个连续逐小时时次及 `t`、`d2m`、`u10`、`clwc`、`ciwc`，并带 `time`、`lat`、`lon` 坐标，适合播放多日 ERA5 冻融回放。手动 GFS 可以上传一个合并文件，或至少两个连续时次；首个时次仅作气象边界，后续从 `0 mm` 开始演算，且不会读取或覆盖自动业务状态。

吉林省边界文件来自 geoBoundaries `gbOpen` 中国 ADM1 数据（boundary ID `CHN-ADM1-43563684`，CC BY 4.0；下载日期 2026-07-13）。

### 3. 启动

手动启动：

```powershell
conda activate weather_model
cd backend_model
python -m uvicorn main:app --host 127.0.0.1 --port 8006
```

检查：

```text
GET http://127.0.0.1:8006/api/health
GET http://127.0.0.1:8006/docs
```

GPU 模型服务保持单个 Uvicorn worker。多个 worker 会各自加载一份权重，容易耗尽显存。

## 当前 API

```http
GET  /api/health
GET  /api/models
GET  /api/models/{model_id}
POST /api/model-runs
POST /api/model-runs/icing-gfs
GET  /api/model-runs
GET  /api/model-runs/{run_id}
GET  /api/model-runs/{run_id}/result
POST /api/model-runs/{run_id}/cancel
```

除健康检查外，模型目录、任务和输出资源要求 Bearer Token，且当前要求 `role >= 2`。

`POST /api/model-runs` 使用 multipart 表单。通用字段为 `model_id`、`run_mode`、`files`，雷达序列还可以传 `start_timestamp`。未传 `run_mode` 时默认为 `forecast`；模型支持的模式和每种模式的文件数由 `GET /api/models` 返回的 `run_modes` 声明。

任务状态：

- `queued`：等待执行；
- `running`：正在读取数据或推理；
- `cancelling`：已请求取消，等待当前推理返回；
- `succeeded`：成功，可以读取结果；
- `failed`：失败，查看 `error`；
- `cancelled`：已取消。

服务重启时，遗留的 `queued` 或 `running` 任务会标记为失败，避免前端永久轮询。

## 当前降水短临参考实现

业务模型 ID：

```text
precipitation_nowcasting
```

运行模式：

- `forecast`（默认）：连续 5 个历史 NetCDF，直接生成未来 20 帧，不需要未来真实值；
- `evaluation`：连续 25 个 NetCDF，前 5 帧推理，后 20 帧作为真实值并计算指标；
- 相邻时间间隔 360 秒；
- 默认变量为 `observation.prdt_crf_raw_log`；
- 输入缩放到 `128×128`，裁剪至 `0–70 dBZ`，再除以 70。

业务预报输出目录：

```text
outputs/runs/{run_name}/
├─ meta.json
├─ input_arrays.npz
├─ prediction_arrays.npz
└─ prediction/
```

业务预报的每个 `frames[]` 条目包含 `valid_time`、`lead_minutes`、`prediction_url` 和面向页面展示的 `summary`。其中 `summary` 提供回波强度、网格覆盖、变化趋势和关注提示，不依赖真实值。

为了让前端按“地图、图表、文字结论、数据来源”稳定展示，当前结果还包含：

- `field_info`：中文名称、原始字段名、单位和简要解释；
- `time_range`：输入和预报的起止时间；
- `spatial_range`：经纬度范围和业务区域说明；
- `quality`：时间连续、空间一致、变量一致等输入质量检查；
- `provenance`：数据来源、提交时间、开始时间、完成时间和推理耗时；
- `chart_series`：前端趋势图直接使用的中文序列；
- `presentation`：地图图层名称、图表标题和结论来源。

`GET /api/model-runs/{run_id}/result` 会使用任务记录补齐 `provenance` 中的运行时间。模型 service 只需要写入数据来源和模型自身能够确定的元数据。

评估模式输出目录：

```text
outputs/runs/{run_name}/
├─ meta.json
├─ metrics.json
├─ lead_metrics.csv
├─ input_arrays.npz
├─ truth_arrays.npz
├─ prediction_arrays.npz
├─ persistence_arrays.npz
├─ truth/
└─ prediction/
```

WebP 只负责地图显示。默认将低于 `5 dBZ` 的值设为透明，避免模型的极小正值显示成大面积青色；原始预测数组和指标不受显示门槛影响。

固定窗口命令可用于部署前 GPU 回归：

```powershell
python run_fixed_nowcast.py `
  --data-dir <25帧数据目录> `
  --start 20250601131200 `
  --device cuda `
  --precision fp32
```

## 接入其他模型

### 第一步：明确业务契约

编码前先确定：

- 稳定的英文 `model_id`；
- 输入文件类型、数量、变量、维度、单位和时间连续性；
- 输出类型、形状、单位、空间范围和时间轴；
- 是否需要真实值、指标和地图图层；
- CPU/GPU、精度、显存和并发限制；
- 权重版本与校验值；
- 结果保留和清理策略。

不要用临时实验名作为 `model_id`，也不要让 API 根据上传文件名猜模型。

### 第二步：建立模型包

```text
model_packages/{model_id}/
├─ __init__.py
├─ model.py                 # 或少量必要网络文件
├─ params.json              # 非敏感推理参数
└─ checkpoints/             # 本地或部署时注入，Git 默认忽略
```

模型包应满足：

- 可在没有训练仓库的环境中导入；
- 不在模块导入时立即占用 GPU；
- 不下载网络资源；
- 不读取用户上传的 `.pt`、`.pkl` 等可执行权重；
- 权重由可信部署配置提供；
- `load_state_dict` 尽量使用 `strict=True`；
- 对输入和输出 shape 做显式校验。

推荐在 `__init__.py` 暴露一个小型工厂：

```python
from .model import MyModel


def get_model(**params):
    return MyModel(**params)
```

### 第三步：建立服务适配器

```text
services/{model_id}/
├─ __init__.py
├─ manifest.json
├─ service.py
└─ result_writer.py         # 仅在输出较复杂时需要
```

`service.py` 负责：

1. 读取并校验业务输入；
2. 转换为模型张量；
3. 懒加载模型；
4. 控制设备、精度和并发；
5. 执行推理；
6. 把输出转换成标准结果；
7. 写入任务独占结果目录。

当前任务管理器调用的是：

```python
run_dir, result = service.run_fixed_evaluation(
    data_dir=input_dir,
    start_timestamp=start_timestamp,
    run_name=run_id,
)
```

如果新模型可以复用这个调用形状，可以在适配器内部解释参数；如果输入完全不同，应同时把 `ModelTaskManager` 的任务参数改成通用 `task_spec`，不要继续给不相关字段赋假值。

服务实例建议采用懒加载：

```python
class MyModelService:
    model_id = "my_model"

    def __init__(self, settings):
        self.settings = settings
        self._model = None
        self._inference_lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            self._model = load_trusted_model(self.settings)
        return self._model
```

不要在 HTTP 路由中直接 `torch.load`，不要为每个请求重复加载权重。

### 第四步：编写 manifest

示例：

```json
{
  "id": "my_model",
  "name": "模型中文名称",
  "architecture": "network_name",
  "version": "v1",
  "environment": "model_env",
  "input": {
    "format": "NetCDF",
    "file_count": 1,
    "variables": ["variable_name"]
  },
  "output": {
    "type": "geospatial_grid",
    "unit": "unit",
    "supports_evaluation": false
  }
}
```

manifest 是声明和前端展示依据，不代替服务端校验。服务必须再次检查文件数量、扩展名、变量、shape、时间和单位。

### 第五步：注册模型和任务分发

当前需要修改 [main.py](./main.py) 中的以下位置：

1. `MODEL_REGISTRY`：添加目录信息；
2. 服务实例：创建新模型的 service；
3. `create_model_run`：按 `model_id` 选择输入校验；
4. 任务管理器：按 `model_id` 分发到正确 service；
5. `result_payload`：补齐该模型需要公开的相对资源 URL。

推荐把单服务：

```python
task_manager = ModelTaskManager(nowcast_service, task_data_dir)
```

逐步重构为服务表：

```python
MODEL_SERVICES = {
    "precipitation_nowcasting": nowcast_service,
    "my_model": my_model_service,
}
```

任务 worker 根据持久化的 `model_id` 查找服务。未知模型必须返回 404 或明确失败，不能回退到另一个模型。

### 第六步：遵守结果协议

所有任务至少生成一个 `meta.json`，建议包含：

```json
{
  "status": "succeeded",
  "model_id": "my_model",
  "architecture": "network_name",
  "model_version": "v1",
  "run_mode": "forecast",
  "input_files": [],
  "output_type": "geospatial_grid",
  "unit": "unit",
  "shape": [1, 128, 128],
  "statistics": {},
  "assets": []
}
```

需要地图时，再增加：

- `extent`：`[west, south, east, north]`；
- `frames`：每帧的时间、预报时效和相对资源路径；
- 无坐标轴、无标题、无内嵌色条的透明图层；
- 明确图像南北方向和缺测透明规则。

面向业务页面时，建议同时提供 `field_info`、`time_range`、`spatial_range`、`quality` 和 `provenance`。可绘制时间序列的模型应提供 `chart_series`，避免前端解析带单位的展示字符串。

资源路径先写成结果目录内的相对路径，由 API 转换为 `/outputs/...` URL。禁止让结果指向结果根目录以外的文件。

### 第七步：测试

至少提供：

- 配置与资产路径校验；
- 合法输入的 shape 和时间轴测试；
- 文件缺失、重复、格式错误和变量缺失测试；
- 模型输出帧数、shape、dtype 和有限值测试；
- 结果目录与 `meta.json` 测试；
- 模拟模型或 CPU 的快速任务测试；
- 一次真实权重、真实环境的端到端 GPU 回归。

快速测试：

```powershell
conda run -n weather_model python -m unittest discover -s tests -v
```

单元测试不能依赖 565 MiB 权重或整套业务数据。真实模型回归应使用单独命令或 CI 中受控的 GPU 作业。

## 安全要求

- 权重只从可信服务端路径加载；
- 上传文件名必须去除路径并限制扩展名；
- 限制单文件和总上传大小；
- 输出必须限制在配置的结果根目录；
- 不把异常堆栈、绝对敏感路径或密钥返回前端；
- 不让用户通过表单指定任意本地路径、Python 模块或权重文件；
- 新 API 路径必须加入角色权限规则。

## 常见问题

### 返回 `{"detail":"Bad Request"}`

这通常发生在请求尚未进入模型任务前，例如 multipart 上传体不完整、上传连接中断或请求格式不合法。先检查：

- `backend_model` 是否监听 `127.0.0.1:8006`；
- 请求是否为 `multipart/form-data`；
- 字段名是否与接口一致；
- 文件数量和总大小是否满足当前模型协议；
- 浏览器 Network 面板和后端终端中的 HTTP 状态与日志。

如果 `data/model_runs/` 中没有生成新的任务目录，错误发生在任务提交之前，不是模型推理失败。

### 启动后显存立即耗尽

确认只启动一个 Uvicorn worker，并检查是否有重复的模型服务进程。不同模型同时常驻时，应评估总显存或改为按需卸载、独立服务。

### 结果上下颠倒

确认数组纬度方向、图片行零所代表的方向以及前端纹理是否再次翻转。每个模型必须在结果写出器中明确坐标方向。

### GitHub 拒绝大文件

普通 GitHub 仓库不能直接接收当前 565.52 MiB 权重。确认权重路径已被 `.gitignore` 命中，并改用制品下载或 Git LFS。仅删除本地权重并不能解决代码中的部署配置问题。

## 接入完成检查清单

- [ ] `model_id` 稳定且与目录、manifest、注册表一致；
- [ ] 输入格式、数量、变量、单位、shape 和时间规则已校验；
- [ ] 网络定义不依赖训练仓库；
- [ ] 权重由可信配置提供且不进入普通 Git；
- [ ] 模型懒加载，同一进程不重复加载；
- [ ] GPU 并发受到控制；
- [ ] 任务按 `model_id` 分发到正确服务；
- [ ] 结果只写入独占目录并包含 `meta.json`；
- [ ] 地图范围、方向、单位和缺测规则明确；
- [ ] API 权限和错误信息完整；
- [ ] 快速单元测试通过；
- [ ] 真实环境端到端回归通过；
- [ ] 提交前确认没有 `.env`、数据、输出、缓存和大权重。

## 2026-11-17 认证更新与隔离验收

JWT_SECRET 必须显式配置为至少32字节，并与认证服务一致；未配置或过短即拒绝启动。不要将私有.env或密钥提交Git。现行上传覆冰合同允许至少2个连续逐小时时次，结果为单栅格、网格JSON及数值NetCDF；本轮仅更新对应过期测试并新增认证回归，业务实现保持远端版本。隔离33项通过，73小时真实GFS样本opt-in未执行，不作真实天气科学验收；尚未切换运行服务。
