# DJI 红外热点检测

Windows 本地项目，处理与本批 DJI M4TD 相同配色、5:4 画幅的伪彩色红外视频。默认使用 V6。V7 保留为双路检测实验版，V8 在其上增加时序选择。

**温度数字是模型对参考视频标签的估算，不能用于设备超温报警或代替标定测温。** 黑白调色板、不同配色和不同设备尚未验证。当前模式最多标出一个主框和两个辅助框。

## REST API 服务

服务固定使用单屏 `final`。命令行默认仍为 V6。详见[接口文档](docs/rest-api.md)。

在 Windows 项目根目录使用 Python 3.12 和 uv，确保 PATH 包含带 libx264 的 FFmpeg 和 ffprobe，并已安装微软雅黑粗体。设置 `HOTSPOT_TOKEN` 为独立的高强度 ASCII 令牌，`HOTSPOT_CERT` 和 `HOTSPOT_KEY` 分别指向受信任的 PEM 证书链与私钥。凭证由运行环境注入，不放入仓库。以下示例仅监听本机。

~~~powershell
uv sync --frozen
uv run --frozen uvicorn api:app --host 127.0.0.1 --port 8443 --workers 1 --no-access-log --ssl-certfile $env:HOTSPOT_CERT --ssl-keyfile $env:HOTSPOT_KEY
~~~

每个数据目录只能运行一个实例，避免并行消费或重启恢复干扰其他实例。默认使用 `artifacts/api`，也可把 `HOTSPOT_DATA` 设为独立可写目录。服务自动清理其中的任务文件。接收前至少需要 6 GiB 可用空间。仅在本机探活 `GET /healthz`。若前置网关，限制上传体积及超时时间，关闭请求缓冲，不转发探活路径。

另开 PowerShell 7 终端，配置相同令牌，将站点地址设为证书覆盖的主机名。下面的示例保留两项默认显示。如需隐藏青框或温度，在表单中分别添加 `show_aux_boxes='false'` 或 `show_temperature='false'`。

~~~powershell
$site = 'https://localhost:8443'
$headers = @{ Authorization = "Bearer $env:HOTSPOT_TOKEN" }
$form = @{ file = Get-Item -LiteralPath '.\input.mp4' }
$job = Invoke-RestMethod -Method Post -Uri "$site/api/v1/jobs" -Headers $headers -Form $form -TimeoutSec 300
$location = "$site/api/v1/jobs/$($job.id)"
Write-Output $location
$deadline = (Get-Date).AddMinutes(65)
while ($job.status -in @('queued', 'running')) {
    if ((Get-Date) -ge $deadline) { throw "已停止等待，可稍后查询 $location" }
    Start-Sleep -Seconds 3
    $job = Invoke-RestMethod -Uri $location -Headers $headers -TimeoutSec 15
}
if ($job.status -eq 'failed') { throw $job.error.message }
Invoke-WebRequest -Uri "$site$($job.result_url)" -Headers $headers -OutFile ".\hotspots-$($job.id).mp4"
~~~

运行 `uv run --frozen python -m unittest discover -s tests` 可用临时目录和合成短片测试任务生命周期、上传校验、结果下载和画面开关。测试不需要生产令牌或原始数据。


## 当前推荐入口

~~~powershell
uv run --frozen python main.py $src artifacts/stable.mp4 --mode final
uv run --frozen python main.py $src artifacts/side.mp4 --mode before-after
~~~

将 $src 设置为 5:4 的原始伪彩色视频。单屏和双屏显示每个红框、青框对应的模型估算温度，非实测。每条连续轨迹独立平滑，消失后重置。青框也使用原主框回归模型，其测温精度未经标定。默认无参数仍运行兼容版 V6。双屏左侧使用上次交付的 PreviousDetector，右侧使用本次 Detector。原片无任何改写。

红框沿用冻结跟踪器。青框保留原有对比度检测并检查小范围红色集中度、局部纹理与背景对比，同时检查较大尺度响应。新辅助选择不加载 local.xml.gz。所有片段共用同一套规则。Detector.extra 为待确认候选。视频输出在合并后调用 display_filter.confirmed，要求同一编号连续至少四帧，相邻位置最大轴差不超过 30 像素。使用前后三帧确认并保留符合条件的轨迹首尾。视频流缓存三帧，30 fps 时约 100 毫秒。短于四帧的真实瞬时热点也会被过滤。单张 JPEG 直接检查响应，不应用时间过滤。

### 复现最终评测

~~~powershell
uv run --frozen python validate_display.py $dir artifacts/eval
uv run --frozen python stability.py artifacts/eval
uv run --frozen python validate_groups.py $dir artifacts/eval
uv run --frozen python crosscheck.py $dir artifacts/eval
uv run --frozen python chart_signal.py $dir artifacts/eval
uv run --frozen python compare9.py $dir artifacts/eval artifacts/batch.mp4 --final
# 基于已归档的 release 和 stable 坐标生成带估温对比
uv run --frozen python temperature.py $dir artifacts/temperature
uv run --frozen python compare9.py $dir artifacts/stable artifacts/temperature.mp4 --final --temperatures artifacts/temperature
~~~

使用下文的 $dir 原始目录。批量模式重新解码六段原片，复用 artifacts/v9final 中已核验的冻结主框和原始辅助轨迹。上次交付的对照表在 artifacts/release。主框的位置及切换事件逐帧核对，另对每段开头 7 帧进行一体化推理比对。stability.csv 统计单帧编号、前后帧在 30 像素内均无其他辅助框的位置孤立点、持续 2 至 3 帧的编号段。coverage.csv 使用原主框。cross.csv 为更严格的分组复核，0009、0011 和 0012、0013 两组互换，重新拟合主框照片权重和旧辅助模型。direction 为 0 表示整图，其他值为左右平移。每个窗口单独统计，任一框覆盖窗口均值最强中心即为命中。多个视图共享照片，规则开发也看过这些图，不能作为新场地的独立测试。

## 快速使用

需要 Python 3.12、uv、PATH 中的 FFmpeg（libx264）和 Windows 微软雅黑粗体。进入项目目录后运行下列 PowerShell 命令。原始文件路径可自行替换。

~~~powershell
Set-Location E:\workspace\python\dji-thermal-hotspot
uv sync --frozen
$dir = 'D:\华夏电力\美亚元驰项目-3代机库-FLY-TO-2026-11-26 08_43_39 (UTC+08)\Remote-Control'
$src = Join-Path $dir 'DJI_20261126085550_0004_T.mp4'
uv run --frozen python main.py $src artifacts/0004-v6.mp4
uv run --frozen python main.py $src artifacts/0004-v7.mp4 --mode v7
uv run --frozen python main.py $src artifacts/0004-compare.mp4 --mode compare
uv run --frozen python main.py $src artifacts/0004-v8.mp4 --mode v8
uv run --frozen python main.py $src artifacts/0004-three.mp4 --mode compare3
~~~

导出 H.264 无声预览，单侧画面 900×720，上方另加 40 像素说明栏。输出路径已存在时拒绝覆盖。输入中的 DJI 数据轨和字幕不写入预览，保留原片以便分析。

## final 模式的 GPU 加速

默认使用 CPU。命令行保留原有 V6 默认值，GPU 加速仅适用于单屏 `--mode final`。使用上面的 `$src` 和 `$dir`，安装支持 OpenCL 的显卡驱动后运行以下命令。CPU 模式无需安装 GPU 依赖。

~~~powershell
uv run --frozen python main.py $src artifacts/0004-final-cpu.mp4 --mode final
uv run --frozen --extra gpu python main.py $src artifacts/0004-final-gpu.mp4 --mode final --gpu
~~~

API 继续支持原来的 Uvicorn 启动命令。需启用 GPU 时，先按上文设置 `HOTSPOT_TOKEN`、`HOTSPOT_CERT`、`HOTSPOT_KEY`，再用下列命令启动单进程服务。省略 `--gpu` 即使用 CPU。所有任务沿用服务启动时的选择，上传参数不变。

~~~powershell
uv run --frozen --extra gpu python api.py --gpu --host 127.0.0.1 --port 8443
~~~

使用 OpenCL 枚举到的第一块 GPU 计算主框特征融合和辅助框响应图，跟踪、温度估算、绘制及 libx264 编码仍在 CPU 上执行。缺少可选依赖或 GPU 初始化失败时回退到 CPU，命令行输出警告，API 在任务完成日志中记录设备。处理中途发生设备错误时任务失败，不切换跟踪状态。

按顺序执行以下两条命令，先生成 CPU 基线，再比较 0002 至 0006 和 0008 的 GPU 结果。每段都从头解码并输出临时 MP4，保留每帧记录和耗时。检测计时覆盖 `Detector.update`，完整处理计时覆盖 `render`。逐帧比较主框位置和温度、跟踪事件、辅助候选及编号、最终显示的辅助框及温度。帧数或结果不同、GPU 回退均以非零状态退出。

~~~powershell
uv run --frozen python benchmark_gpu.py $dir artifacts/gpu-check
uv run --frozen --extra gpu python benchmark_gpu.py $dir artifacts/gpu-check --gpu
~~~

## 模型和边界

- hotspot.py 中的 Tracker 每段视频独立初始化。update 接收 OpenCV BGR 帧，返回 900×720 画面中的中心 X、Y 和连续估算值。无热点返回 None。
- V6 按局部红色强度定位，沿用 V2 的邻域跟踪。温度分支用 0007 参考标签回归，按与样本库的距离融合 V4 绝对特征和 V5 相对特征。参数在 models/weights6.npz。
- V7 增加由四张 JPEG 原始红外矩阵拟合的信号分支 models/dual7.npy。它只影响定位得分，不直接换算摄氏度。两版在目标切换和短时丢失后都可能延续之前的温度平滑状态。
- 0007 的 djmd 解析未发现可用标定。四张超分辨率 JPEG 的 APP3 采样可以用 DJI SDK 读取原始信号，未能直接读取摄氏度。verify_photos.py 中按位转换只对这四张原图做过 SDK 校验。

## 验证

~~~powershell
uv run --frozen python -m unittest discover -s tests -v
uv run --frozen python verify_photos.py $dir
uv run --frozen python verify.py $dir --clip 0004
uv run --frozen python verify.py $dir
~~~

单元测试只用合成帧和归档。照片脚本在内存中重建全量参数并分组验证 0009、0011 与 0012、0013，不修改权重。视频回放将 0002 至 0006 的检测坐标逐帧与冻结结果核对，估算值允许 0.00051 的 CSV 舍入误差。回放不重算历史光流。

## 冻结结果

| 片号 | 帧数 | 中心距 ≤ 28 px | V6 跳变 | V7 跳变 |
|---|---:|---:|---:|---:|
| 0002 | 1177 | 868 | 16 | 15 |
| 0003 | 1039 | 903 | 11 | 10 |
| 0004 | 571 | 425 | 25 | 44 |
| 0005 | 646 | 479 | 28 | 24 |
| 0006 | 1497 | 1372 | 13 | 15 |
| 合计 | 4930 | 4047 | 93 | 108 |

跳变定义为相邻帧单侧中心移动超过 70 px。历史光流共同有效的 4908 对帧中，运动校正后 V6 有 89 次、V7 有 102 次跳变。0004 片内 3.23 秒附近可观察到 V7 上下层切换。两版一致性不等于定位准确率。

四张 JPEG 留组测试中，V7 核心 5×5 信号提高，15×15 信号略降。融合比例曾在这批图上比较，仍需外部验证。0007 视频内 4 至 7 折结果见 baseline/V6-逐帧验证.csv，分段验证只衡量复现原版标签的能力。

## 归档

baseline/ 保存 V6、V7 原始交付压缩包和研究数据表。models/ 为推理参数，uv.lock 为依赖锁定文件。artifacts/ 是本机预览目录，含历史五段双屏对比、0008 对比和屋顶配准图，不纳入版本库。原片、官方 SDK 及虚拟环境不随源码分发。

## V8 多热点选择

每帧输出一个主热点。selection.py 在 450×360 上用目标周围 25 个点的双向 LK 光流中位数预测位置，可靠点不足 8 个时使用原位置。在预测位置附近 ±14 像素内搜索，距离每增加 1 像素扣除全局峰值的 1.5%，降低相邻峰互抢的概率。以下比例均用扣分前的 V7 融合分数计算。

- 本地选择与全局峰相距不超过 14 像素，或达到峰值的 80%，继续跟踪。
- 否则，若本地分数仍达到峰值的 45%，连续观察远处最强候选。按主目标运动量预测候选位置，误差不超过 15 像素算同一候选。连续 3 帧确认后切换。候选交替时，持续弱势第 6 帧重选。
- 预测出界或远处峰占优且本地低于 45% 时立即重选。切换或无检出时清空温度平滑历史。没有增加温度补偿或训练参数。

这些阈值对所有片段相同。相距很近的目标可能被当成同一个，运动不一致时也可能误判候选身份。该方法只跟踪主目标和一个挑战者，不维护所有设备的长期 ID。

### 复现五段三屏对比

~~~powershell
New-Item -ItemType Directory -Force artifacts
uv run --frozen python regression.py $dir artifacts/V678.csv
uv run --frozen python summarize.py artifacts/V678.csv artifacts/V678-summary.csv
uv run --frozen python compare.py $dir artifacts/V678.csv artifacts/V678.mp4
~~~

regression.py 仅用于原批次 0002 至 0006，读取冻结的 V6/V7 逐帧表并重新运行 V8。逐帧表中的中心距仍指 V6 与 V7。三屏按原始 30 fps 拼接，显示坐标缩放至各 640×512。统计在 900×720 坐标下按片段独立计算。回跳指跳变后 10 帧内回到跳变前位置 28 像素内。光流校正在 900×720 上另算，只统计三版共同有效帧对。校正与跟踪都用 LK 光流，不能当作独立的目标身份真值。

### 本批结果

完整分段统计见 baseline/V678-summary.csv。五段 4930 帧全部检出。按 V6、V7、V8 顺序，大幅跳变为 93、108、48 次，10 帧内回跳为 25、27、1 次。三版共同有效的 4888 对帧中，校正后跳变为 89、102、43 次。

V8 共确认切换 32 次、丢失重选 12 次、等待超时重选 6 次。切换是算法事件，跳变是几何位移，两者不等价。选中位置的融合分数平均为本帧最高分的 93.06%，476 帧低于 80%，最长连续 7 帧。等待确认会延迟响应，得分并不表示温度比例。

- 0004 第 97 至 103 帧，V7 跳变 4 次，V8 为 0 次。
- 0003 的 V8 跳变为 11 次，V7 为 10 次。V8 第 1002 帧确认切换，从 (450,46) 到 (454,116)，第 1008 帧移动到 (448,70)，计一次回跳，其间没有第二次切换事件。
- 四张 JPEG 的 V8 单帧初始定位及温度估算均与 V7 一致，5×5 和 15×15 信号均值通过冻结表复核。这批图参与过 V7 拟合，仅用于回归检查。未验证绝对测温精度或目标身份准确率。

## 0008 与四张 JPEG 的冻结验证

[查看验证报告、原始信号对照图和复现命令](baseline/audit8/README.md)。冻结校验值见 baseline/v8-lock.json。跟踪历史与单帧排序均可能导致最强区域漏选，本次未修改 V8。

## V9 小热点候选

红框沿用冻结的 V8 主目标，青框由 tracker9.py 补充，最多两个。V9 不输出候选温度。辅助分支仅使用伪彩色帧，不读取照片原始信号、片号、时间或位置。它计算 5、9、13 像素核心相对于三倍邻域的颜色对比，并结合 15 像素范围的红色强度。候选中心相距至少 30 像素（640×512 网格，按最大轴差计算）。每帧用局部光流预测，附近仍有响应才延续。连续四帧确认后显示。静态照片使用新的 Tracker9 实例和 update(frame, still=True)。update 返回 V8 主框结果，extra 列出辅助中心和轨迹编号，坐标为 900×720。

~~~powershell
uv run --frozen python main.py $src artifacts/0004-v9.mp4 --mode v9
uv run --frozen python main.py $src artifacts/0004-v89.mp4 --mode compare89
$dest = 'artifacts/v9-replay'
uv run --frozen python verify9.py $dir $dest
uv run --frozen python photos9.py $dir $dest
uv run --frozen python summary9.py $dest
uv run --frozen python compare9.py $dir $dest artifacts/v89-all.mp4
~~~

verify9.py 使用 artifacts/V678.csv 和 baseline/audit8/0008.csv，前者可用 regression.py 重建。compare9.py 可加 --nvenc。主框已逐帧与六段 V8 归档比对，最终辅助分支用完全一致的主框坐标重放。双屏成片左右共享经过验证的主框。六段共 5663 帧，主框跳变 54 次，10 帧内回跳 1 次。辅助轨迹 143 条，其中 4 条只显示 1 帧。每帧平均增加 1.85 个框。0008 中 V8 主框未覆盖逐帧融合最高点的 248 帧里，辅助框补上 168 帧。融合最高点不代表实测最高温。

照片命中标准沿用 V8 验证。比较对象包括单主框 V8、保留同一主框并按 V8 融合分数逐帧补足与 V9 相同框数的对照、V9 全部框。5×5 整图命中依次为 0、2、3 张，0011 的小热点仍漏选。15×15 整图命中为 1、4、4 张。656 个平移视图上，5×5 命中为 92、532、536，15×15 为 24、593、544。V9 主要受益于扩大覆盖范围，15×15 在 0013 的平移视图中落后同框数对照。原始信号只用于评价。四图参与过 V7 拟合和本次算法选择，重复平移不构成独立测试。视频没有逐帧辐射真值或误报标注，无法据此认定真实温度或误报率。

## 上次交付的实验记录（历史）

保留已有默认命令及冻结主框。使用下列命令导出优化后单屏或原版 V9 与优化后双屏对照。两种模式都只标位置。

~~~powershell
uv run --frozen python main.py $src artifacts/result.mp4 --mode final
uv run --frozen python main.py $src artifacts/before-after.mp4 --mode before-after
~~~

detector.Detector 仅输入伪彩色帧。主框保持原跟踪轨迹。辅助分支对局部颜色、纹理做随机森林回归，目标是 5×5 原始信号峰相对照片中位数的差值。模型存放在 models/local.xml.gz。保留首个持续候选，两路对首选区域达成一致才重选第二个候选。方向高度单一的边缘不作为紧凑热点提示，细长的真实热源也可能因此被过滤。没有使用地理位置、设备名称、帧号或摄氏温标。训练脚本 train_local.py 使用四张原始照片，平时推理无需运行。

### 复现本次验证

~~~powershell
uv run --frozen python replay.py $dir artifacts/signals
uv run --frozen python merge_tracks.py $dir artifacts/signals artifacts/check
uv run --frozen python check_signal.py $dir artifacts/check
uv run --frozen python report_signal.py artifacts/check
uv run --frozen python summary9.py artifacts/check
uv run --frozen python noise_check.py $dir artifacts/check
uv run --frozen python chart_signal.py $dir artifacts/check
uv run --frozen python compare9.py $dir artifacts/check artifacts/comparison.mp4 --final
~~~

六段视频用 artifacts/v9final 中已核对的原版轨迹，重新解码计算信号分支，独立复用主框及原版候选。merge_tracks.py 再读取原片做方向检查和合并。整合入口另外在六段开头各 12 帧核对。照片控制回放沿用 baseline/audit8/pan.csv 中的主框与 artifacts/v9final/photos.csv 中的原版框，坐标经过信号网格取整。整图证据图直接运行整合入口。优化后输出保存在 artifacts/release。

信号分支的留组验证将 0009 与 0011、0012 与 0013 各归为一组，仅用另一组训练新分支。已有 V8 主框用过四张照片，因此留组结果只衡量新分支。656 个重叠平移视图不能作为 656 个独立样本。框内未覆盖前 1% 信号是辅助检查指标，不能判定设备误报。noise.csv 单独测试辅助分支，四项各 12 帧，主框输入为空，按出现的辅助框总数计数。
