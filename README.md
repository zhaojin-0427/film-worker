# 电影复刻执行端

[Windows x64 v0.2.6](https://github.com/zhaojin-0427/film-worker/releases/tag/v0.2.6) · [通用稳定版](https://github.com/zhaojin-0427/film-worker/releases/latest)

执行端支持本地批量生产和管理服务两种工作方式。配置页运行在本机回环地址。本地批量直接生成交付包，无需建模 Token。服务节点领取首制、返修及出片工单，沿用管理服务的审批和交付协议。

## Windows 无人值守批量制作

1. 配置 Blender 5.2、已登录的 Codex CLI 和[动作模型目录](docs/motion.md)。安装包带推理库，两个 ONNX 权重按许可自备。项目不上传模型或自动下载权重。制作和审片会将工单参考画面和动作数据提供给所选 Codex 网关。
2. 在本机工作台选择视频或输入目录、交付目录和性能预设。Windows 制作统一使用 `gpt-6.3-astra`、`xhigh`，网关路由前缀可自定义。生产角色为白模制作员和独立审核员，见 [roles.json](film_worker/roles.json)。双角色审核默认关闭，关闭时白模制作员自检后定稿。开启时，独立审核员可要求至多两次自动返修。校验失败会留档，不会暂停队列等待点击。
3. 默认只为定稿执行一次正式渲染。白模和上下对比片共用这批渲染帧，双角色审核开启后如成片被打回，可能需要再次渲染。每单完成后，目录含 `delivery.zip`、`receipt.json` 和 `files`。原片、两路带同期声的视频、可编辑工程、技术报告、姿态轨迹和问题帧随包交付。每个 L3 角色用 1 根根骨和 10 根身体骨驱动。交付前重新打开工程，逐帧比对原场景对象变换，并分别试转骨骼。该校验仅证明绑定没有改变已制作的动画，不能证明被遮挡的动作与实拍完全相同。

已激活源码虚拟环境时可从 PowerShell 直接启动。命令行与工作台共享指定的数据目录及配置。

```powershell
python -X utf8 -m film_worker --data 'D:\Film Worker\数据' batch 'D:\待制作' --output 'D:\交付' --models 'D:\Film Worker\models' --retries 1
```

输入目录只取第一层视频。无法扫描的目录或文件按路径单列失败原因，其余可读视频继续制作。恢复访问后，在工作台点“重试未交付”可重新扫描失败路径并续跑未完成的工单。`batch/latest.json` 记录批次状态，命令行退出码 0 表示全部成功或已复用，1 表示有未交付项。

重新提交同批次会校验交付包摘要、索引和全部文件，完整结果自动复用。v0.2.6 更新了首稿动作拟合和工单标识，旧交付仍可单独验收，首次用新版生产会建立新工单。之后迁移动作模型目录时，权重和其余制作条件一致即可复用。“审片清晰度”只影响服务工单的审核图，本机批量对比片使用固定编码设置。损坏的交付目录保留原样，重新出片时可指定新目录。原始数据和中间结果保存在本机数据目录，请按容量安排归档。

Windows 本机批量使用只读图像输入和结构化镜头表，执行端负责编译和渲染，不依赖模型在远程终端中启动 PowerShell。自动模式按实际试渲选择 OptiX、CUDA、HIP、oneAPI 或 CPU。多工单按卡分配渲染槽位。自动预设在逻辑核数和可用内存充足时，允许另一单的编译、复检或绑定工作与 GPU 渲染并行。内存紧张时重新共用渲染槽。单 NVIDIA 卡优先尝试 NVENC，编码失败或时码、尺寸、码率未通过时保留渲染帧并使用 libx264 重新编码。

工作台的“单片空间参考”只作估算。抽帧前按每条视频的帧数、画幅和输出设置预留空间，续跑时计入已有素材和时间线。工作目录与交付目录分盘时，两块盘分别检查剩余空间。交付前按实际包大小再检查复制和解压所需空间。复制或解压中断时，重试或重启后可继续交付已生成的完整包，沿用当前磁盘预留设置，发布前仍需核对包和文件内容。

Windows 对不超过 112 帧的短片一次提供全部源帧，同时制作布局和动作。长片先建立全片镜头表，再按连续源帧细化动作。每段最多 112 帧，段前、段后各提供最多两帧同镜头画面作衔接参考，只允许修改本段轨道。

分段细化人物画面坐标时，调整身高占比或深度会沿用该镜头同一人物的定位点。要从脸部切回脚底，请在改稿中显式写 `anchor: 0`。切镜或改用世界坐标 `at` 后重新标定。原始镜头表与道具仍按原规则解析。

### 多人首稿动作拟合

长片概览优先展示双腕交会、抬手、倒置和落地附近的原片帧。首稿编译时用同一条原片轨迹核对人物身份和相机投影，先处理近景定位、地面和已声明的持物关系，再调整空闲手臂和抬起的腿。对于站位固定、递物后起身的近景，编译器根据持续上升的头肩调整出画动作。切镜、多人重叠导致身份不清或缺乏连续证据时，保留镜头表动作。每个角色仍为 11 骨，拟合由本地编译器完成，无需额外的模型请求或正式渲染。

`meta/contacts.json` 中的 `motion_fit` 记录配对覆盖和调整帧，`handoffs` 记录交接或持续持物时手与道具表面的距离。可结合[拟合条件与局限](docs/motion.md#从二维检测到可编辑工程)和原片对比片检查效果。

### 只读自检与续跑

编译器逐帧检查并修正角色接触、支撑和持物。修正后仍有穿模或脱手风险时，执行端在原有一轮全片自检中提示制作员重点核对可能入画和无法判断是否入画的帧。制作员分段对照同一条低清对比片，自检期间不改稿、不重渲。

- 画外问题、画面中无法确认的接触和轻微偏差只留记录。只有确认画面存在严重偏差，且给出具体帧段和可见依据时，才将自检结论写入工单目录的 `quality-blocked.json`，隔离该单。队列继续处理其他工单。
- 一旦某段确认存在严重偏差，停止派发该单剩余分段。已在处理的分段正常结束并保留结果。工作台标明已核对帧数与总帧数，只有全片核对通过的工单才进入正式渲染。
- 只有答复格式错误时，才对出错的分段补发一次。自检答复越权要求改稿、缺少本次记录或补发后仍无效时，该单暂不交付，可续跑，不记为质量隔离。续跑会复用校验通过的预览，以及参考画面、模型配置和请求内容均一致的有效分段。
- 启用独立审核员后，返修稿需核对变化和受影响的相邻帧。交付前仍需重开工程复检，核验骨架、配色和音视频时序。

### 渲染复用与工作台统计

本地预览和正式渲染会在受支持的刚体场景中复用相邻静帧。相机、人物、道具等动画通道值须完全相同。切镜、运动模糊、形态键、随机种子随帧变化等情况逐帧渲染。近似的原片帧不能据此跳过渲染。输出保留每个源帧的编号、时长和显示时间戳。

工作台按工单显示统计，交付包内可查 `meta/production-stats.json`。复用完整交付时，显示原制作记录。

- 同一版工程和自检资料只计一轮，续跑和格式补发不增加轮数。工作台分别显示自检轮数和分段请求次数，后者已包含格式补发。视觉请求总数包括自检请求。Token 只累计 CLI 实际返回的用量，缺失用量按次数单列。
- 重点核对的接触风险按当前工程的源帧去重，已包含无法判断是否入画的帧。仅有画外风险的帧单列。具体帧号、修正和复检结果见 [`meta/contacts.json` 的说明](docs/motion.md#接触风险与自检记录)。
- 预览和正式渲染分别统计实渲与复用帧数。缺少统计的帧单列，仍须校验实际图像。各阶段用时累计重试，未涵盖全部调度、等待和打包时间。

交付包中 `meta/rig.json` 记录逐骨驱动测试和全片变换误差，`meta/actor-geometry.json` 用于核对绑定前的人物名单。`meta/motion/alignment.json` 单独记录投影偏差和可测帧数，详见[动作对齐检查](docs/motion.md)。安装包中可用 `python scripts/verify_delivery.py 交付目录 --source 原片路径` 核对时间线、视频、音轨和骨架报告。

### 人物配色核验

首制与重新编译的旧镜头表按[正式色值表](film_worker/assets/正式规范/要求/b81ed96358dc90de1e6f944aff6667df.png)设置 L3 材质。红、蓝、绿、黄四个角色的基础色分别为 `#D63A3A`、`#2962D9`、`#2E9E57`、`#D49917`。人物保留 L3 的表面和朝向标记。编译器统一使用中性光、sRGB 和 Standard 视图，曝光为 0。每次准备渲染时检查实际生效的材质与人物快照。光照、阴影和视频压缩会改变像素亮度。配色升级会让首制重新生成，已冻结版本不自动改色。

本机批量交付的 `meta/palette.json` 记录基础色、镜头和取样位置，以及 PNG、白模视频、对比视频下半部分的 RGB 实测值。重开交付工程后，每约半秒及每镜首、中、末帧，向身体部件中心发射相机射线，跳过被挡住、出画或命中朝向标记的位置。每处取 3 × 3 像素的各通道中位数。主角色等有色人物允许 18° 的色相差，饱和度至少保留基础色的 70%。其他灰色人物检查饱和度是否低于 25%。最高通道低于 35 的暗部不参与统计。按角色分别统计每镜和全片，至少覆盖 3 帧且有 9 个可测点时要求过半符合。样本不足记为 `insufficient`。明确偏色的工单停止交付，其余工单继续执行。该抽查用于发现持续偏色，无法保证每个像素都准确。

服务节点的普通工单通过技术校验后自动提交。管理服务的 `human_required`、手动 OSS 交付及审批清单仍按原协议处理。冻结工程保持原 SHA-256，Codex 出片的可编辑骨架另存为 `model_3d/rigged.blend`。

## 安装和连接

1. 将与机器架构匹配的 ZIP 解压到本机。Apple Silicon 选择 `macos-arm64`，Windows 选择 `windows-x86_64`。离线包包含 CPython、uv、锁定的 Python 媒体库、FFmpeg 9.0.2、FFprobe 和目标系统组件。首次打开自动校验并安装到本机数据目录，再次打开沿用已有依赖。单独下载的开发源码可用本机 uv 安装。
2. macOS 打开 `启动执行端.command`，Windows 打开 `启动执行端.cmd`。如需独立数据盘，给启动程序传入 `--data <目录>`。配置页只在本机回环地址监听。
3. 准备 Blender 和已登录的 Codex CLI。离线安装会同时配置媒体工具，已有配置可在“工具路径”覆盖。macOS 可自动发现 Applications 里的 Blender 与 ChatGPT 所带 CLI。Windows 可复用当前账号安装的 Codex 桌面应用所带 CLI，也会查找常见的 npm Codex 目录。可在面板指定原生 `codex.exe` 和 `blender.exe` 的绝对路径。[Codex 官方原生包布局](https://github.com/openai/codex/blob/main/codex-cli/scripts/build_npm_package.py)
4. 保存公网服务 URL 和管理员发放的建模 Token。节点标识用于兼容需要它的服务。模型、服务商或推理强度可在本机面板设置，留空使用本机 Codex 的配置。点击“启动节点”注册并领取任务。调整配置前先暂停领单，待在途工单交回后停止节点。

开发目录运行 `uv run --locked python -m film_worker launch` 打开带更新功能的面板，或运行 `uv run --locked python -m film_worker run` 启动后台执行。建模 Token 保存在 macOS 钥匙串或 Windows 凭据管理器，也可由部署环境注入 `FILM_WORKER_TOKEN`。模型服务凭证沿用本机 Codex 登录。

审核服务使用私有 CA 时，将管理员提供的 PEM 放入节点数据目录的 `certificates/<主机名>-<端口>.pem`。Windows 默认数据目录为 `%LOCALAPPDATA%\Film Worker`，HTTPS 默认端口为 `443`。渲染后端和 CPU 线程数在本机节点配置中设置，GPU 渲染使用本机显卡驱动。

机器接口见 `contract.openapi.yaml`。执行端通过 Bearer、注册会话及工作租约拉取工单。联调模拟服务时可在子命令前加 `--test-http`，生产接口使用 HTTPS。新工单无需制作档案或规则包，旧档案字段仅用于历史协议兼容。

## 包内工作流

- 执行端内置当前工作台的制作 Skill、SOP、镜头表、固定配色、L3 人体白模及编译和渲染脚本。首制核对原片与候选切点，编译可编辑工程，并编码整片自检视频。
- 返修读取基版和服务端下发的返修单，提供带编号的圈选图。工程检查发现可修项时自动交给 Codex 一次，复检通过后以 1080P 限制全量渲染。集中存储模式上传本轮工程、逐帧图、无损白模帧、镜头信息和报告。
- 出片核验人工审批和工件摘要。`1080p` 使用已通过的无损帧编码，`4k` 从批准的工程按原生画幅渲染。需要支持 `4k` 出片时，领单前将节点的「首制输出宽度」设为 `3840`。交付沿用原片显示时码和同期声。
- macOS 包内含 Blender 5.2.3 后台配置。Blender 编译、预览、检查和渲染统一通过启动器。Codex 进程也继承这份临时配置，适用于实际定位到的 Metal 启动探测崩溃。

支持服务端启用的同机审片。首制、返修和出片固定由同一个执行端实例处理，首制和返修上传上下对比 JPG 与小型清单。Blender 工程和无损白模 PNG 按审核版本保存在节点数据目录，出片时按冻结审批校验后使用。旧服务和已在途的集中存储作业继续使用原协议。[服务端接入说明](docs/服务端同机审片接入.md)

标有 PQ 或 HLG 的原片通过随包 FFmpeg 的色调映射生成 BT.709 抽帧和缩略图。归档包中的原始视频保持上传文件的字节和色彩信息。[FFmpeg 色调映射选项](https://ffmpeg.org/ffmpeg-filters.html#scale)

制作、工程检查和渲染使用同一个 Blender 后台启动器。支持控制台崩溃报告的 Blender 会把诊断写入工单日志。执行端在出片环节按原始时码回配和检查同期声。

## 登录启动

在本机面板点击“启用登录启动”。当前系统账号下次登录后，执行端在后台加载已保存的节点配置，并把启动诊断写入数据目录的 `logs/startup.log`。再次双击原启动文件可打开已有面板，同一数据目录共用一个进程。点击“关闭登录启动”可取消下次登录的自动启动。macOS 使用当前账号的 LaunchAgent，Windows 使用当前账号的计划任务。[macOS LaunchAgent](https://developer.apple.com/library/archive/documentation/MacOSX/Conceptual/BPSystemStartup/Chapters/CreatingLaunchdJobs.html) · [Windows 计划任务](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/schtasks-create)

## GitHub Releases 版本管理

[官方仓库](https://github.com/zhaojin-0427/film-worker)使用签名的 `v主版本.次版本.修订号` 标签和正式 Release。工作台的“版本更新”默认跟随 `latest`，旧设置 `stable` 同样读取最新正式版。也可填写 `v0.2.0` 这样的版本锁定升级目标。草稿、预发布版和普通分支提交均不会触发升级。自定义镜像和本地 Git 仓库仍按配置的签名 Git 标签更新。

首次迁移至本仓库的 0.2.0 版，请从 [Releases](https://github.com/zhaojin-0427/film-worker/releases) 下载匹配平台的完整安装包，核对同名 `.sha256`，解压后从新版启动并沿用原数据目录。新版使用独立的发布签名公钥，指纹为 `SHA256:+Nq2xvdCFdSe85SZItV/XIT7/PAPYurZA3RKSOSahNk`。旧公钥不能验证新签名。保留旧安装目录至首次迁移完成。如原公钥文件已删除且希望恢复官方默认值，可在面板清空“可信公钥文件”并保存。自行配置的镜像和公钥请按实际来源管理。

官方更新需要带有 `ssh-keygen -Y verify` 的 OpenSSH 客户端和随包 uv。Windows 无需另装 Git。程序先验签 `film-worker-update.json`，再核对 `film-worker-update.zip` 的 SHA-256、提交、版本、平台和依赖锁文件。依赖相同时复用安装包中校验过的 wheels。依赖变化时需要可用的网络或本机 uv 缓存。安装目录是启动入口和首次回退目标，应保留完整。

新版在独立目录完成运行库、SQLite、编解码和像素签名自检。本地批次执行期间暂缓安装，服务节点在切换前暂停领单并等待当前工单交回。新版启动验证失败时自动恢复上一版，面板也提供回退功能。已使用的发布序号会保留，锁定旧标签不会自动降级。自动检查的本地时间窗口支持跨午夜，例如 23:00 至次日 05:00，起止时间留空时全天按周期检查。

### 维护者发布流程

1. 同步 `pyproject.toml` 和 `uv.lock` 的版本，执行 `python scripts/release_manifest.py <版本> <递增序号> --target windows-x86_64 --target macos-arm64`。将清单与源码一并提交。每个正式版本使用新标签和新序号。
2. 用已登记的 SSH 发布密钥签署带注释的版本标签，执行 `python scripts/build_update.py <标签> --key <本机发布私钥路径>`。私钥仅保存在发布端。将 `dist/release` 内更新 ZIP、JSON 和 `.json.sig` 三件文件附到对应的 Release 草稿。
3. 按下文制作并实机验证两个完整安装包。公开文件名使用 `film-worker-<标签>-<平台>.zip`，为每个包生成同名 `.zip.sha256`。也可在上传更新三件套后运行 `release-assets.yml`，从已验证的 Actions 任务附加整包。
4. 发布前在标签对应的提交上运行 `python scripts/verify_release.py <标签> <完整提交号> <七个发布文件所在目录>`。确认两平台整包与签名更新包一致后，发布正式版并将其设为 Latest。

## OSS 交付

单个工单最多处理 2,400 个原片显示帧。执行端在抽帧前校验，继续处理已缓存工单时也会核对帧数。

OSS 工单从领单返回的地址下载原片，核对文件长度和 SHA-256。地址到期时通过审核平台刷新。审核平台为设备指定自动或手动交付。自动交付在「节点配置 → OSS 自动交付」保存平台发放的 RAM AccessKey ID 和 Secret，凭据保存在当前用户的系统凭据库。

审核平台下发 `objects_v1` 时，首版原样上传全帧对比 JPG。返修提交全部打回帧和签名变化的其他帧，未变化的其他帧沿用基版。增量审核 ZIP 也按此范围打包。出片上传经核验的 `delivery.zip`，支持分片续传。执行端使用平台分配的对象目录，提交对象版本、大小和摘要，并在收到成功回执后显示「已送审」或「已交付」。手动交付时，从「近期记录」复制本地审片 ZIP 或成片 ZIP 路径，把文件交给审核管理员。

## 制作安装包

先提交源码。在 Mac 上按目标运行 `uv run --locked python scripts/build_media_tools.py --target macos-arm64` 或 `--target windows-x86_64`，然后运行 `uv run --locked python scripts/build_portable.py --target <目标> --tools dist/media-tools/<目标>`。压缩包和 SHA-256 文件生成于 `dist/`。构建器用 `uv.lock` 校验各平台的 wheels。可通过 `--tools` 随包携带有权分发的 Codex、Blender 或 FFmpeg，工具目录须含 `components.json`，列出各工具版本、来源和许可证。首次启动安装到数据目录后，两种操作系统都能复用已有工具缓存。随包媒体工具使用 FFmpeg 9.0.2 与 zlib 1.4 的锁定源码，源码和许可证一并保存在包内。[FFmpeg 源码](https://ffmpeg.org/releases/) · [zlib](https://zlib.net/) · [Windows 交叉工具链](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117) · [uv 锁定依赖与同步](https://docs.astral.sh/uv/concepts/projects/sync/)

## 验证

运行 `uv run --locked python -m unittest discover -s tests -v` 可验证分块回传、断点续传、归档路径、复审尺寸和本地状态。媒体验收需将环境变量 `FILM_WORKER_TEST_MEDIA` 设为 `1`，它用测试脚本生成 Blender 场景，并通过真实 Blender、FFmpeg 和 FFprobe 跑首制、返修、出片三步。该用例不会调用在线模型。

模拟服务测试包括双槽位隔离、单单停止、续租重启和同版本重领。重领时核对冻结输入、运行版本和每个输出文件的 SHA-256，再通过新租约上传。文件损坏会重新生成。资格确认和分块回传都使用当前租约。

要验证完整的本机 HTTP 联调，将 `FILM_WORKER_TEST_SIMULATION` 设为 `1`，并准备四个制作工具。执行 `uv run --locked python -m unittest discover -s tests -p test_media_simulation.py -v`。测试用固定的 Blender 场景脚本代替在线模型，分别用恒定和可变帧率样片跑领单、下载、1080p 首制、原标注员返修、冻结复审批次、4K 编码和交付包回传，并从成片逐帧读取时间戳和核对总时长。可变帧率用例让同机另一个空数据目录的节点从服务端下载基版和圈选意见，接手返修并核对相邻帧变化。模拟完成回执丢失时，重试只归档一次。

要用已登录的 Codex 实跑首制和返修，再设置 `FILM_WORKER_TEST_REAL_CODEX=1`，用 `FILM_TEST_CODEX_MODEL`、`FILM_TEST_CODEX_PROVIDER` 和 `FILM_TEST_REASONING_EFFORT` 填写本机可用设置。给上面的测试命令追加 `-k real_codex`。该用例使用合成样片和模拟管理端，核对首制、返修的实际模型记录与最终交付回执。

在目标系统的源码目录运行 `uv run --locked python scripts/verify_portable.py <安装包路径>` 可检查安装包摘要、离线安装、重复启动复用、随包媒体工具和本机面板。追加 `--simulate` 时用刚安装的执行端和随包 FFmpeg 运行上述两条模拟流程及 HDR 抽帧检查。测试自动发现 Blender 和 Codex，也可用 `FILM_TEST_BLENDER` 和 `FILM_TEST_CODEX` 指定可执行文件。GitHub Actions 配置会在原生 Apple Silicon Mac 和 Windows x64 上分别验证离线安装，Windows 验收还会下载并校验固定版本的 Blender 和 Codex，运行模拟和 HDR 抽帧检查。[运行器架构](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) · [Blender 5.2.3 下载摘要](https://download.blender.org/release/Blender5.2/blender-5.2.3.sha256) · [Codex 0.169.1](https://github.com/openai/codex/releases/tag/rust-v0.169.1)


## 附件里的验收要求

验收 PDF 原件、白模配色、交付命名和输出示例随安装包分发。 [制作与验收资料](film_worker/assets/正式规范/README.md)

《验收标准.pdf》和《错误类型分类汇总.docx》是本项目的制作规则来源。执行端把十类问题写入首制、返修的对照检查。本地批量由制作员自动复核原片与白模，另做接触、骨架、颜色和时序检查。管理服务的人工审批要求由服务端决定。技术检查读取原片、白模和对比三套实际文件，在 `meta/video-technical.jsonl` 记录统一 sample ID、对应文件路径、编解码、画幅、时长、帧率、音轨和黑帧结果。模型制作说明保存在单独的镜头 JSONL。出片核验包含片尾最后一秒。

已确认的内部试制使用 `codex_trial`。若服务端将工单制作方式设置为 `human_required`，节点只接收该工单的出片阶段，要求已通过版本带有人工作品来源及冻结的人工通过清单。正式批次的片长和画幅按附件技术表检查。人工作品入库与来源审核由服务端负责。
