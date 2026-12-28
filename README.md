# DJI 红外热点检测

Windows 本地项目，处理与本批 DJI M4TD 相同配色、5:4 画幅的伪彩色红外视频。默认使用 V6。V7 保留为双路检测实验版。

**温度数字是模型对参考视频标签的估算，不能用于设备超温报警或代替标定测温。** 黑白调色板、不同配色和不同设备尚未验证。算法一次只标一个热点。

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
~~~

导出 H.264 无声预览，单侧画面 900×720，上方另加 40 像素说明栏。输出路径已存在时拒绝覆盖。输入中的 DJI 数据轨和字幕不写入预览，保留原片以便分析。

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

本版未实现 V8。后续优先检查密集设备之间的频繁切换，再验证温度状态是否需要随目标重置。
