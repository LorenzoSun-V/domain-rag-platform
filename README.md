# defectgen：工业缺陷图生成

工业缺陷图像合成工具与网页平台，支持基于真实缺陷块贴图融合（方案 A）和基于文本提示词生成（方案 B），同时提供命令行与多用户网页界面。

- **方案 A（贴图融合）**：从底库里挑真实缺陷，贴到干净底图上，FLUX Fill 只重画轮廓外 3～4 px 的接缝。标签就是贴上去的多边形。
- **方案 B（提示词生成）**：按英文提示词让 FLUX Fill 在指定区域画缺陷，再分割出缺陷作为标签。结果需要人工复核。

## 环境

conda 环境 `drag`（Python 3.10，torch 2.7.0+cu126，diffusers 0.33.1），依赖见 `requirements.txt`。可通过环境变量 `DEFECTGEN_FLUX_FILL` 或配置文件中的 `model_dir` 指定本地 `FLUX.1-Fill-dev` 模型权重目录。离线加载：

```bash
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<卡号>
```

## 命令行

```bash
py=~/miniconda3/envs/drag/bin/python

# 1. 扫描底库，生成缓存（抠缺陷块、算放置特征、缩略图）
$py -m defectgen scan --root /path/to/dataset/yolo --format yolo --subdir train --cache <缓存目录>

# 2. 建任务、算计划并生成；对同一个 --job 再跑一次就是断点续跑
$py -m defectgen run --job <任务目录> --method A --category Dirty --backgrounds <底图目录> \
    --library xc=<缓存目录> --repeats 2 --per-image 3 --device cuda:0
$py -m defectgen run --job <任务目录> --method B --category Line --backgrounds <底图目录> \
    --library xc=<缓存目录> --prompt "a thin dark curved fiber, 120 px long, 45 degrees"

# 3. 导出训练增量包（YOLO 需要类别表；方案 B 在命令行里没有复核，用 --b-unreviewed 导出全部）
$py -m defectgen export --job <任务目录> --format yolo --classes <classes.txt 或 data.yaml> --out <导出根目录>

# 校验一批上传的缺陷，可选导入上传底库
$py -m defectgen check-upload --upload <解压目录> --format labelme --category Dirty --alias 脏污=Dirty
```

`run` 的其他参数：`--scale 0.8 1.5`、`--rotation any|right`（方案 A），`--range length=80,160`、多个 `--prompt`、`--scene ""`、`--resolution`（方案 B），`--plan-only` 只算计划，`--strategy cpu|gpu` 选显存方案（默认 cpu）。

两种方案都支持固定或随机的单图缺陷数。`--per-image 3` 固定为 3 个，`--per-image 1 3` 从 1、3 中随机选一个，`--per-image 1 2 3` 也可能选到 2。同一张底图的多次生成分别抽取。指定 `--seed` 可以复现数量和位置计划。

## 网页平台

### 任务中心

- 任务名称可留空，默认使用缺陷类别、生成方案和时间。支持同名任务，提交任务的浏览器和管理员可以在详情页点名称旁的铅笔改名。
- 网页默认按名称自然排序，例如“样本 2”排在“样本 10”之前。也可以按提交时间排序或选择“队列优先”。排序不改变模型服务的领取顺序。
- 按 `/` 聚焦搜索框，可搜索任务名称、类别和提交人。点击状态卡片筛选，勾选“只看我的”查看当前浏览器会话提交的任务。筛选、排序和分页记录在页面地址中。
- 在缺陷底库中选好类别后，可以直接用该底库新建任务。复制任务会预填参数，原任务底图需要重新上传。
- 新建任务时，点击参考底库旁的「浏览」可在当前页查看缺陷和原图。点击「选用并返回」勾选底库，或用「返回任务」、Esc、浏览器后退逐层退出。已上传的合成底图也可以点开查看。
- 当前标签页自动保存表单草稿，刷新或返回同一个新建任务地址时会恢复。提交成功后清除草稿。「重置参数」保留已上传的底图。底图仍按浏览器会话存放在服务器，同一浏览器的多个标签页共享上传列表。
- 从服务器读取合成底图时，目录及子目录中的图片文件与当前会话已有的合规底图合计最多 200 张。平台会在复制前按文件扩展名计数，超出上限时整批不复制。可以改选图片更少的子目录，或先移除部分底图。
- 在「生成参数 → 单图缺陷数」选择「逐张随机」，从 1～5 中勾选至少两个数量。每张输出图独立等概率抽取。确认页显示本次计划的数量分布、预计耗时和参考缺陷复用量。确认提交后沿用本次抽取的结果，复制任务时重新抽取。实际放不下全部缺陷或生成失败时，以结果页的标注数量和提示为准。

### 多类别混合

在「新建任务 → 生成方案」选择 A 或 B，再选择「类别组合」。两种方案都默认单一类别，切换方案会保留分别填写的混合配置。

- **固定组合**适合每张图必须包含指定类别的训练集。选中 Dirty 和 Break，分别填 2 和 1，每张成功图就有两个 Dirty 和一个 Break。各类数量都是正整数，每张合计最多 5 个。
- **按权重随机**适合让类别分布有变化。权重填 3 和 1 时，每个缺陷抽到 Dirty 的概率为 75%，抽到 Break 的概率为 25%。单张图可能重复抽到同一类。单图总数可以固定，也可以在「生成参数」勾选 1 和 3 等数量逐张随机。确认页会列出本批实际抽取的各类计划数，确认后沿用这次抽取结果。

**方案 A** 每类选择一个或多个底库，分别设置最长边范围和边缘融合提示词。多个类别可以共用一个底库。各类独立统计候选和复用次数，共用缩放、旋转、步数和放置间距。

**方案 B** 可直接选择已有类别或添加自定义类别，无需底库。每类分别填写英文提示词，多行在该类内轮换。例如每张放 1 个 Dirty 和 1 个 Line，可用 `a tiny round black particle with a rough granular surface` 和 `a thin dark curved fiber, 120 px long, 45 degrees`。类别名用于标注，模型根据英文提示词和场景描述绘制。若默认描述过于通用，按实际样本补充颜色、形状和纹理。

- 展开每个类别下的「长度、宽度、角度与场景描述」设置独立范围和场景。只填一端代表固定值。设了范围后，请移除提示词中的对应数值或方向词，例如设长度范围后删除 `tiny` 或 `120 px long`。
- 「参考底库」按类选填。最长边仅用于筛选参考缺陷，参考缺陷可补充位置及未指定的几何属性。没有适用的参考时按照提示词、范围和默认值生成。
- 两种方案的混合图都要求完整组合。若区域放不下，或方案 B 重试后仍未分割出某个缺陷，该图标为失败。方案 B 的尺寸或方向检查不通过时仍可查看结果。需逐个核对类别和轮廓，只有标为「保留」的图片才会进入训练包。

在结果对比中，左、右图轮廓颜色对应侧栏的类别。YOLO 导出保留所选类别表的原编号，缺少的类别按任务顺序追加。新建独立数据集时可选「仅本任务的类别」，并入已有训练集时应选择与该训练集一致的类别表。LabelMe 按每个多边形写入类别名。文件名中的 `mixed` 仅表示混合任务。

升级到混合任务版需要重启网页和模型服务，已提交的单类别任务仍可读取和继续生成。服务初始化会自动为旧版 SQLite 的 `jobs` 表增加可空的 `name` 字段，历史任务读取时生成显示名。混合设置保存在已有配置和生成计划中，无需迁移数据库。网页使用 `/api/jobs?compact=true` 获取不含生成配置的任务列表，原 `/api/jobs` 仍默认返回最近 200 条。前端无需构建，图标使用随项目分发的 Lucide 子集（许可见 `webapp/static/lucide.LICENSE`）。

### 运行环境

`webapp/` 是网页服务和模型服务。网页服务不依赖 `torch`，支持类别与底库管理、新增缺陷导入、底图上传、任务提交与队列调度、结果复核与批量操作、训练增量包导出（YOLO 分割和 LabelMe JSON）、GPU 选卡启停及磁盘空间清理。方案 B 提示词框下逐行显示几何解析和 T5 token 数（超过上限标红），取值范围和提示词冲突时说明原因，剔除原因写入任务的 `manifest.jsonl`。无 GPU 环境也可使用 `--fake` 假模型服务跑通完整流程。

「新增缺陷」可以上传本地文件，也可以填服务器上的绝对路径（任何用户都能用）：服务器目录原地校验，只把通过的复制进上传底库，原目录不会改动。服务以部署账号运行，读不到时页面会给出开读权限的 `setfacl` / `chmod` 命令。导入范围选「所有标签」时，每个标签各自作为类别导入，新类别按默认配置建立；YOLO 这时必须带 `classes.txt` 或 `data.yaml`。新建任务的「合成底图」同样可以填服务器路径，目录（含子目录）里的图片会复制进来，再按上传的规则检查。「登记服务器目录」是另一回事：管理员把 `read_roots` 下的目录原地登记成服务器底库，不复制文件。

依赖（装进 `drag` 环境；版本和 `requirements.txt` 一致，是还支持 Python 3.10 的最新版本）：

```bash
~/miniconda3/envs/drag/bin/pip install fastapi==0.162.5 uvicorn==0.54.0 python-multipart==0.0.32 httpx==0.29.0 tokenizers==0.20.3
```

`tokenizers` 用来在网页服务里数 T5 token（读模型目录下的 `tokenizer_2/tokenizer.json`，不需要 torch）；`drag` 环境装 transformers 时已经带了同一版本。读不到分词器时页面只是不显示 token 数，其他功能照常。

配置写在一个 JSON 文件里（参考 `deploy/config.example.json`），也可以用环境变量 `DEFECTGEN_DATA_ROOT`、`DEFECTGEN_DB`、`DEFECTGEN_EXPORT_ROOT`、`DEFECTGEN_READ_ROOTS` 覆盖：

- `data_root` 放在大容量数据盘；`db_path` 必须在本机磁盘上，不能放 NFS。
- 管理员密码放环境变量 `DEFECTGEN_ADMIN_PASSWORD`，或权限 600 的 `admin_password_file`，不进仓库。
- `model_dir` 是 FLUX.1-Fill-dev 的目录，直接读共享目录、不复制；模型服务固定以离线模式（`HF_HUB_OFFLINE=1`）加载。
- 上传的大文件先写到进程的临时目录：启动网页服务前把 `TMPDIR` 设到数据盘上的目录，避免占满系统盘。

示例配置将平台文件放在统一的数据目录下：`data/` 保存任务、底图、上传底库、索引和日志，`exports/` 保存训练增量包，`tmp/` 用于上传暂存。部署时要先创建这些目录，并为服务账号授予写权限。点击「保存到服务器」时，留空子目录会在 `export_root` 下新建包，也可以指定其下已有的相对子目录。导出根目录由服务端的 `export_root` 或 `DEFECTGEN_EXPORT_ROOT` 设置。

已有实例切换数据盘时，先等队列、导出与扫描空闲，停止模型和网页服务，备份 SQLite，再复制并校验文件。迁移数据库副本时同步更新上传底库路径、导入目录、未提交底图、任务配置中的索引路径及历史导出路径。更换配置和 `TMPDIR` 后重启网页与模型，在确认历史任务可查看、底库原图可读、导出可写之前保留旧副本。

```bash
export DEFECTGEN_CONFIG=/path/to/config.json
$py -m webapp.app                       # 网页服务，端口 28765
```

模型服务由管理页启动：在"显卡"列表里点"在这张卡启动"，网页服务用所选卡的 UUID 设置 `CUDA_VISIBLE_DEVICES` 并拉起 `python -m webapp.worker`，日志写到 `<data_root>/logs/worker.log`。没有 GPU 的开发机在配置里写 `"worker_args": ["--fake"]`，管理页启动的就是假模型服务；也可以手动在另一个终端运行 `$py -m webapp.worker --fake`。

用 systemd 部署时参考 `deploy/defectgen-web.service`，其中 `KillMode=process` 不能省：重启网页服务时模型服务要继续生成，不能被一起杀掉。

假模型服务的计划是真的（`defectgen.tasks.make_plan`），图片、标签、预览和来源清单也走 `runner.render_item`，只是方案 A 直接贴缺陷块、方案 B 在计划的区域里画一个暗色矩形，并故意让部分方案 B 结果"自动检查不符"或画不出来，方便看复核和失败的显示。

## 代码结构

| 模块 | 内容 | 依赖 torch |
| --- | --- | --- |
| `categories.py` | 类别名校验、默认配置、提示词模板 | 否 |
| `geometry.py` | 提示词检查、几何解析（网页实时预览也用它） | 否 |
| `tokens.py` | T5 token 上限和计数（方案 A 128，方案 B 256） | 否 |
| `annotations.py` | YOLO / LabelMe 标注的读取和校验规则 | 否 |
| `library.py` | 底库扫描与缓存 | 否 |
| `validate.py` | 上传校验与导入 | 否 |
| `backgrounds.py` | 底图检查：格式、每边 256～8000 px、单个文件不超过 300 MB、每个任务最多 200 张 | 否 |
| `patches.py` | 缩放、旋转、融合窗口、接缝带 | 否 |
| `placement.py` | 挑缺陷、定位置、多缺陷间距、复用 | 否 |
| `planning.py` | 生成计划（可序列化）、计划用到的缺陷块 | 否 |
| `labels.py` | 内部标签、YOLO / LabelMe 导出格式、类别表 | 否 |
| `export.py` | 训练增量包 | 否 |
| `manifest.py` | 任务的 manifest.jsonl 读写 | 否 |
| `tasks.py` | 任务参数检查、预计 GPU 时间、生成计划（命令行、网页、模型服务共用） | 否 |
| `pipeline.py` | 加载 FLUX Fill、编码提示词 | 是 |
| `render.py`、`segment.py` | 生成一张图；方案 B 的分割和尺寸检查 | 是（只在生成时） |
| `runner.py` | 逐张生成、断点续跑、显存不足处理 | 是 |

## 测试

```bash
cd <仓库根目录>
~/miniconda3/envs/drag/bin/python -m unittest discover -s tests -t .
```

单元测试不需要 GPU，也不读模型权重。

GitHub Actions（`.github/workflows/tests.yml`）在推送到 main 和每个合并请求时跑同样的单元测试：Python 3.10，只装 `requirements-ci.txt` 里的 CPU 依赖，不装 torch。所以哪个模块一导入就要 torch，CI 会直接失败。
