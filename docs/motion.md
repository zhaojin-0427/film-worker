# 本地动作分析

动作分析读取本地视频，按源帧顺序输出 COCO-17 二维人体关节、镜头内人物轨迹和复核证据。运行时只读本地模型，不联网下载模型或上传视频。输出提供制作参考，L3 骨架比例、三维朝向、视角、接触和遮挡仍需结合原片判断。

## 运行环境

Windows x64 安装包已包含 Python 3.12、PyAV、Pillow 和 CPU 推理依赖。Mac 源码环境需另装 `requirements-motion.txt`。下面的 PowerShell 命令适用于项目根目录和已激活的执行端虚拟环境。

```powershell
$env:FILM_WORKER_MOTION_MODELS = 'D:\FilmWorker\models'
python -m film_worker.motion 'D:\Samples\clip.mp4' 'D:\Jobs\001\motion'
```

在单独的测试环境中还需安装主项目声明的 `av==19.0.2` 和 `Pillow==13.0.0`。`--models DIR` 优先于环境变量。`--cuts 1 98` 表示按原片第 1、98 帧开始新镜头，未提供时使用缩略图差异检测突变。生产流程可以直接传入镜头表的源帧号。

## 模型与许可

使用经过授权的 [OpenMMLab 模型库](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) ONNX 权重。本项目不打包权重或训练数据。[MMPose 项目](https://github.com/open-mmlab/mmpose/blob/main/LICENSE)采用 Apache-2.0 许可。[Human-Art 数据集](https://github.com/IDEA-Research/HumanArt)有单独的非商用使用条款。公开代码许可不能证明对所有权重和训练数据拥有商用或再分发授权，商业部署请按实际取得的模型许可核对适用范围。

将下表两个官方压缩包分别解压到同一模型目录，保留内部路径即可。也可以只取各自的 `end2end.onnx`，按表中短名放在目录根部。引擎在创建 ONNX 会话前验证实际读取的字节。

| 文件 | 官方来源 | ONNX SHA-256 |
| --- | --- | --- |
| `yolox-m.onnx` | [YOLOX-m 640×640](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip) | `3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23` |
| `rtmpose-m.onnx` | [RTMPose-m 256×192](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip) | `5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c` |

本地核对过的两个 ZIP 的 SHA-256 按上表顺序分别为 `a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde` 和 `f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741`。可用 PowerShell 的 `Get-FileHash -Algorithm SHA256` 核对。

## 接入

```python
from film_worker.motion import analyze_motion

report = analyze_motion(source, output, models=model_directory, cuts=[1, 98], progress=on_frame)
```

`source` 和 `output` 接受字符串或 `Path`。`models`、`cuts`、`progress` 均可省略。回调 `on_frame(n)` 接收从 1 开始的源帧号。建议每个工单独立使用一个输出目录。`report.json` 最后发布，读取时只使用该报告列出的文件。命令行退出码 `0` 表示已分析，状态 `ok` 或 `review`。无可靠人体时仍输出逐帧记录并要求复核。模型缺失、哈希不符、推理库不可用或推理失败时写入 `degraded`、具体 `reason` 和空轨迹，命令行退出码为 `2`。原片无法解码、时间戳异常或超出执行端 2,400 帧上限时抛出异常。

## 读取证据

1. `report.json` 包含原片和轨迹的 SHA-256、运行库及模型版本、`cuts`、`detected_frames`、`joint_counts`、`track_count`、`issues` 和 `review_frames`。`track_count` 统计轨迹片段。同一人切镜或长时间被遮挡后可能分配新 ID。按 `checks` 解读异常类型，`start` 和 `end` 均包含在帧段内。
2. `tracks.jsonl` 每个源帧一行。`frame` 从 1 开始，`pts` 为相对首帧的整数时钟刻度，`time_s` 等于 `pts` 乘报告的 `time_base`。`shot` 为镜头序号。`people[].box` 采用显示画面的左、上、右、下像素坐标。`joints` 使用角色本人的左右，原点在画面左上方。查看 `confidence` 及 `source` 后再取 `x`、`y`。低分或画外点的坐标为 `null`，`raw_confidence` 保留模型分数。
3. `evidence/F00001.jpg` 上半为原图缩略图，下半为标记图。绿色 `pose` 是直接观测，黄色 `flow` 是双向光流补点，紫色 `ik` 是肘膝约束修正。`lifted` 表示下半图提亮。没有可靠人体时橙色 `texture` 表示画面纹理运动，`scene_flow` 的每组数字记录上一帧和当前帧的 `[x0,y0,x1,y1]`，可用于狮头等遮挡物的运动参考，不能据此认定人物身份。报告最多抽取 96 张图，未覆盖的帧段按 `focus` 和前后源帧回看原片。

## 可信范围

- YOLOX 人体框门限为 0.30，每帧保留分数最高的 12 个候选框。RTMPose 取 SimCC 两轴峰值的较小值并限制到 0 至 1，作为未校准的置信分。关节门限为 0.42，至少三个躯干或四肢关节通过才保留该人。强遮挡或道具可能造成误检和漏检。
- 帧间按短时运动预测、框重叠、尺度和共同可见关节距离，全局一对一匹配 ID，允许拒配。超过 0.32 秒未关联或发生切镜时停止沿用。标为 `ambiguous` 的临时 ID 不进入运动预测，也不参与跨歧义的光流补点。仅在同一轨迹前后都存在置信度至少 0.50 的直接观测时尝试补点，最多缺 3 帧且两端间隔不超过 0.18 秒。双向 LK 光流的误差必须逐帧满足阈值。补点保留 `anchors` 和 `flow_error_px`，置信度最高 0.40。`box_source=interpolated` 表示缺失帧的框由两端插值。
- 用邻近可靠帧肢段投影长度的中位数和两段 IK 约束弱观测的肘膝。保留 `before_ik`，约束后置信度最高 0.38。遇到无可达解、弯曲方向不明或偏移过大的情况时保留原观测。二维投影长度会随视角变化，不能直接用作 L3 的实际骨长。
- `camera_shift` 是通过边缘纹理估计的镜头平移。估计不可靠时为 `null`。COCO-17 只提供脚踝，`foot_state` 根据镜头平移补偿、邻域高度和水平滑动给出支撑、抬脚或滑动候选。`joint_jump` 是相邻帧位置突变，`airborne` 是双踝和髋部抬升候选。运镜、遮挡、透视和步态都可能影响判断。

## 动作对齐检查

制作端在 Blender 试渲及定稿前将肩、肘、髋、膝的关节轴心按当前相机投影至原片。`alignment.json` 记录白模投影与原片检测坐标的差，单位是原片显示像素，正值向右或向下。L3 没有独立的手腕和脚踝关节，编译时可用原始模型内的腕踝参考点拟合，这两类点不计入 `alignment.json`。

只统计直接检测置信度达到 0.60 的关节。单人至少需要两个关节。多人关联至少需要三个关节，其中须包含肩和髋，且投影尺度接近、匹配双向唯一、镜内连续至少两帧。持续出现身份冲突的轨迹不计入该镜头的误差。光流补点和 IK 推断也不计入误差。

`assessed_frames` 为可测帧数，`multi_pair_frames` 为同时测到至少两人的帧数，`assessed_people` 按人次计数。`skipped` 和 `skipped_people` 分别列出跳过的帧与人次。`risk_frames` 和 `risk_reasons` 标记需重点核对的配对风险。`median_px` 和 `p90_px` 分别表示所有计入关节的距离中位数和第 90 百分位数。没有可测帧时二者为 `null`。覆盖率和投影误差无法证明人物身份、三维深度或动作一定正确。

## 从二维检测到可编辑工程

在 Windows 本地生产中，执行端按切镜建立原片轨迹，依据置信度、跟踪和光流结果向制作员提供图像证据。制作员用镜头表给出相机、人物、道具和关节关键帧。编译器使用固定的 L3 肢段比例，将三维姿态投影回对应源帧，在低清原片对比中复核偏差。颜色、几何接触和视频时间线各有独立检查。

固定配色且不含自编 `scene_details.py` 的本机镜头表使用以下流程。拟合和接触求解在同一次编译内完成，沿用一轮只读自检。

1. **核对输入**。`draft-context.json` 中的 `motion_fit` 绑定动作报告和逐帧轨迹摘要。编译前核对源视频、画幅、切点、时间基、帧号和每帧 PTS。输入变化会使原草稿和预览失效。没有人物轨迹时按原镜头表编译。
2. **确定人物**。用脸部、肩、髋和躯干方向在镜头内双向匹配。至少两帧连续可靠才能建立对应。切镜、遮挡、身份冲突和左右标签反转都会限制调整。腕部靠近只能提示交互，不能推断谁在拿东西。
3. **近景定位**。当脚踝都在画外，且头肩观测连续支持同一定位时，允许对使用 `uv` 脸部或腰部定位的角色调整根位置。保留相机、布景、世界坐标 `at` 和已有握点。若贴地使近景交接双方重新相交，可在同一轨迹内尝试沿视线水平调整纵深，最多 20 厘米，横向最多 5 厘米。受锁脚、可达距离或碰撞限制的调整不写入。
4. **持物与自由肢体**。先按声明保持握持，参考实拍手腕和手肘选择能接触道具的手臂方向。再按原模型的 `DEF-hand` 和 `DEF-foot` 位置，拟合空闲手腕、抬起或倒置的脚踝。单段最多转动 32 度，保留原骨长和弯曲方向。缺失、光流和推算的腕踝都不会单独驱动骨架。通常只采用连续、置信度至少 0.60 的直接观测。相邻强点之间允许一帧接近的 0.55 以上直接观测。持续持物时，另一手靠近小道具且手肘、双腕都有证据时可使用 0.50 以上的腕点。双腕先于肩部入画时须同时有两个强腕点和画外肩部投影。

`meta/contacts.json` 的 `motion_fit` 中，`paired_frames` 按源帧去重，`paired_person_frames` 按角色和帧计数。`actors` 记录 `framing`、`depth` 和左右腕踝各自调整的帧，`corrected_numbers` 为这些帧的并集。持物修正另见 `actors[].support.handoff_frames`。覆盖率和修正帧数只说明算法处理过哪些位置，不能代表还原准确率。单机位实拍无法直接测出遮挡后的动作或唯一的三维深度。

- 每镜逐帧测量非相邻部件的重叠，优先用连续的肢体旋转修正。检查支撑脚滑移、独立鞋间相交、鞋底穿地和明确标注的实心障碍物。发生跨人物相交时，对可独立移动的角色尝试连续水平位移，优先沿相机视线，每人最多 5 厘米，避开锁脚和挂接约束。修正后重新检测所有相关角色。人体自相交的严重阈值约为标准身高下的 1 厘米，随角色比例调整。支撑面和鞋底检测也会记录细小偏差。
- `support` 声明见[镜头表](../film_worker/skills/movie-shot-workflow/references/镜头表.md)。自动地面识别限单个可识别的平坦表面，无可靠地面时记录 `unavailable`。空心头套等需按实际实体部分声明，不能把整个包围盒视作实心。双手持续握持、握点明确且短时同时脱离时尝试双臂 IK。有意松手可设 `grip_ik=false`。握点中心距离与实际表面间隙不同。
- `handoffs` 给出独立小道具每段由谁、哪只手持有，允许短时共同持物。编译器保持骨长，按需要沿相机视线调整道具深度，尝试碰撞约束下的手臂 IK。交接前后最多五帧用作同镜头内的手臂过渡。`contacts.json` 的 `handoffs` 按帧记录前臂末端到实体表面的间距，单位为米。声明区间内修正后仍超过 3 厘米的帧记为脱手风险。未声明的持物关系仍靠画面对照判断。
- 若 `support.held` 指定一人一手在整镜持续持有独立小道具，人物匹配且相关物体均可编辑，编译器也会按整镜测量这只手，在报告中标记 `persistent: true`。已有握点在容差内时保留。适用范围限各边不超过 0.4 米的单件基础实体，排除挂接、多人共用、双手共握和 `grip_ik=false` 等情况。手与道具的表面间距和关节投影误差是两种独立测量，仍需在原片对比中核对遮挡关系。
- 双手同时持有同一件小道具时，按两条手臂的最终位置检查碰撞。若被另一条空闲手臂阻挡，仅对前后两帧内参与同一道具交接的空闲手臂尝试最多 12 度的局部旋转。上臂及前臂均须可编辑，并且该手当前没有持物。工程重开后再核对距离和碰撞。
- 仅在原片摘要、切点、帧数、模型摘要、算法版本和轨迹证据校验一致时复用本机动作缓存。相机投影和接触复测随当前工程重新计算。Windows 起稿优先提供可靠的动作转折与互动关节。

## 接触风险与自检记录

交付包内 `meta/contacts.json` 的 `summary` 按源帧去重。`before_frames` 和 `after_frames` 含轻微接触，`corrected_frames` 也含连续性修正涉及的相邻帧。`actors` 指镜头中的角色实例，切镜后同一人可拥有多套骨架。`unresolved` 列出修正后仍有严重相交或脱手风险的帧段，供自检定位。

`visibility` 根据当帧相机和物体包围盒判断这些风险能否入画。它无法判断画面中的实际遮挡。

| 字段 | 读法 |
| --- | --- |
| `visible_frames` | 风险可能入画，要对照原片和白模确认。 |
| `unknown_frames` | 无法判断是否入画，仍须重点核对。 |
| `risk_frames` | 以上两组源帧合并去重，对应工作台上重点核对的接触风险帧数。 |
| `offscreen_frames` | 该帧的所有残余风险都能排除入画，只作记录。 |

制作员在一轮只读自检中分段对照原片，重点查看接触风险、投影误差较大或身份存疑的连续画面。画外、看不清或仅有轻微偏差时只记录。只有对比画面能确认严重偏差，并给出帧段、原片依据、白模差异和修正建议时，自检才隔离该单并停止派发剩余分段。已派发的分段仍会收尾。成功交付要求自检覆盖全片。

工单的 `production-stats.json` 中，`self_review_checked_frames` 包含已有有效结论的源帧和复用的已核对帧，`self_review_total_frames` 是全片总帧数。两者记录本次覆盖范围，续跑不累加。接触报告始终统计整片，即使自检提前结束也不改变报告中的风险帧数。

`verified` 表示重开工程后已逐帧复测。有残余风险时还要核对 `visual_review` 与当前工程、对比片及 `meta/制作记录.md` 是否匹配。缺少有效记录时暂停该单交付，可[续跑补齐](../README.md#只读自检与续跑)。交付仍需核对骨架、原片和工程摘要。

## 测试

```powershell
python -m unittest discover -s tests -p 'test_motion.py' -v
$env:FILM_WORKER_TEST_MOTION_VIDEO = 'D:\Samples\people.mp4'
python -m unittest discover -s tests -p 'test_motion.py' -v
```

普通测试无需联网或模型。安装可选依赖后会运行真实光流测试。提供有可见人物的本地视频并配置模型目录后，额外运行从视频解码、实际推理到证据输出的完整测试。
