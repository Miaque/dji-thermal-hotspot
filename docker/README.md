# DJI 红外热点服务构建与部署手册

构建服务器负责生成镜像和部署包。部署服务器只接收发布产物，运行 Docker Compose。两台机器不需要共享目录。CPU 与 NVIDIA GPU 使用同一个镜像，启动时选择运行模式。

| 位置 | 需要准备 | 完成标志 |
|---|---|---|
| 构建服务器 | Linux x86-64、Docker、Git、tar、完整项目源码。可访问基础镜像、Debian 软件源和 Python 包源 | 镜像构建成功，生成带版本的部署包 |
| 部署服务器 | Linux x86-64、Docker Engine、Compose v2、tar。数据卷所在磁盘至少留出 6 GiB 可用空间，另预留镜像和交付文件空间 | 容器为 `healthy`，实际任务成功，结果可下载 |
| GPU 部署附加条件 | 支持 OpenCL 的 NVIDIA 驱动、已为 Docker 配置 NVIDIA Container Toolkit | 任务完成日志中的 `device=` 显示实际 GPU 型号 |

部署机无需安装 Python、FFmpeg 或复制源码和模型。构建机无需 GPU。以下命令使用 Bash。各小节的变量在同一台机器的同一终端内沿用。

**访问范围**　服务使用 HTTP，无需证书和令牌。默认仅在部署机 `127.0.0.1:8080` 发布。任何能连接端口的客户端都可以提交视频，知道任务编号即可查询和下载。跨机调用时只绑定受控内网地址，并限制访问来源。

## 1. 构建服务器

### 1.1 选择镜像名称

在仓库根目录执行。先用 `git log -1 --oneline` 确认要发布的提交。构建只使用已提交的文件，暂存区、未暂存的修改和未跟踪文件都不会进入镜像或部署包。需要发布的改动请先提交。

选择以下一种分发方式，后续步骤保持一致。

**A. 离线传包**，适用于部署机不能访问镜像仓库的情况。

```bash
repo=dji-thermal-hotspot
```

**B. 私有仓库**，将示例地址和项目名替换为实际值。

```bash
docker login registry.example.com
repo=registry.example.com/team/dji-thermal-hotspot
```

### 1.2 构建镜像与打包配置

构建开始时固定一次完整提交号。镜像标签使用该提交的短哈希，镜像标签字段 `org.opencontainers.image.revision` 记录完整提交号。构建命令末尾的 `-` 表示从标准输入读取 Git 归档。部署包从同一提交的 `docker/` 目录导出，交付文件保存在仓库同级的版本目录中。

```bash
set -eo pipefail
commit=$(git rev-parse --verify 'HEAD^{commit}')
version=$(git rev-parse --short=12 "$commit")
image="${repo:?请先选择分发方式}:$version"
out="../hotspot-release-$version"

git archive --format=tar "$commit" | docker build --platform linux/amd64 \
  -f docker/Dockerfile --label "org.opencontainers.image.revision=$commit" -t "$image" -
test "$(docker image inspect "$image" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$commit"
docker image inspect "$image" --format '{{.Os}}/{{.Architecture}} {{.Id}}'

mkdir -p "$out"
printf '%s\n' "$image" > "$out/image.txt"
git archive --format=tar.gz --output="$out/hotspot-deploy.tar.gz" \
  "${commit}:docker" compose.yaml compose.gpu.yaml .env.example README.md
printf '交付目录 %s\n镜像 %s\n' "$out" "$image"
```

检查输出架构为 `linux/amd64`。镜像包含 Python 3.12、锁定的项目依赖、模型、OpenCL 内核、中文字体及 FFmpeg。构建时会检查 FFprobe、libx264、Python 导入和中文标题绘制。

### 1.3 交付

只执行与第 1.1 节对应的一组命令。将生成的整个版本目录交给部署人员。

**A. 离线传包**

```bash
docker save -o "$out/hotspot-image.tar" "$image"
(cd "$out" && sha256sum image.txt hotspot-deploy.tar.gz hotspot-image.tar > SHA256SUMS)
```

**B. 私有仓库**

```bash
docker push "$image"
(cd "$out" && sha256sum image.txt hotspot-deploy.tar.gz > SHA256SUMS)
```

| 交付文件 | 用途 |
|---|---|
| `image.txt` | 完整镜像名和版本标签，部署时直接读取 |
| `hotspot-deploy.tar.gz` | CPU 与 GPU Compose 文件、环境变量模板、本手册 |
| `hotspot-image.tar` | 仅离线方式需要，包含实际镜像 |
| `SHA256SUMS` | 用于检查传输是否完整 |

## 2. 部署服务器

### 2.1 校验并解压

进入收到的 `hotspot-release-<版本号>` 目录。每个版本单独保留，方便回滚。若校验失败，停止部署并重新传输对应文件。

```bash
set -e
docker compose version
sha256sum -c SHA256SUMS
image=$(cat image.txt)
mkdir -p hotspot
tar -xzf hotspot-deploy.tar.gz -C hotspot
cd hotspot
if [ ! -f .env ]; then
  sed "s|^HOTSPOT_IMAGE=.*|HOTSPOT_IMAGE=$image|" .env.example > .env
fi
cat .env
```

此后在解压出的 `hotspot/` 目录内操作。按需编辑 `.env`，重复执行上面的命令会保留已有配置。

| 变量 | 设置方式 |
|---|---|
| `HOTSPOT_IMAGE` | 必须与 `../image.txt` 完全一致，包括私有仓库地址和标签 |
| `HOTSPOT_BIND` | 默认 `127.0.0.1`。其他服务器需访问时填写部署机实际内网 IP |
| `HOTSPOT_PORT` | 默认 `8080`。可改为其他空闲宿主机端口，容器内固定使用 8080 |

例如部署机内网 IP 为 `10.0.0.20`，宿主机端口为 `18080`，则受信服务使用 `http://10.0.0.20:18080` 调用。无需修改 Dockerfile 或重建镜像。

### 2.2 准备镜像

先核对 Compose 最终使用的镜像。若不一致，检查 `.env` 和当前终端是否设置了同名环境变量。

```bash
docker compose config --quiet
docker compose config --images
test "$(docker compose config --images)" = "$(cat ../image.txt)"
```

**A. 离线传包**

```bash
docker load -i ../hotspot-image.tar
```

**B. 私有仓库**

```bash
docker login registry.example.com
docker compose pull hotspot
```

两种方式完成后都应能在部署机查到镜像。

```bash
docker image inspect "$(cat ../image.txt)" --format '{{.Os}}/{{.Architecture}} {{.Id}}'
```

### 2.3 选择运行模式并启动

仅执行其中一组。Compose 只使用本机已准备好的镜像，启动时不构建、不拉取。两种模式共用服务名和数据卷，切换前等待正在执行和排队的任务完成。

**CPU 模式（默认）**

```bash
docker compose up -d --pull never
```

**NVIDIA GPU 模式**

```bash
nvidia-smi
docker compose -f compose.yaml -f compose.gpu.yaml config --quiet
docker compose -f compose.yaml -f compose.gpu.yaml up -d --pull never
docker compose -f compose.yaml -f compose.gpu.yaml exec -T hotspot \
  python -c 'from gpu import GPU; print(GPU().device)'
```

最后一条命令应输出显卡型号。容器启动时缺少 GPU 运行环境可能导致 Docker 拒绝启动。服务启动后，如果任务初始化 OpenCL 失败，程序会回退到 CPU。实际执行设备以任务完成日志为准。

## 3. 部署验收

### 3.1 容器状态

```bash
docker compose ps
docker compose logs --tail 100 hotspot
docker compose exec -T hotspot df -h /data
```

等待容器显示 `healthy`。健康检查从容器内部请求 `http://127.0.0.1:8080/healthz`。该接口只允许本机访问，经宿主机端口转发可能返回 404。请使用业务接口验证外部连通性。

### 3.2 提交、查询和下载

在安装了 `curl` 和 `jq` 的受信客户端执行。把 `site` 改为客户端实际可访问的部署地址，准备一段 5:4 的 DJI 伪彩色红外 MP4。建议使用短片，示例最多轮询 100 次。上传成功返回 HTTP 202，请保存任务编号。提交不具备幂等性，响应丢失时不要自动重传。

```bash
set -e
site=http://127.0.0.1:8080
video=./input.mp4
job=$(curl -fsS -F "file=@$video" "$site/api/v1/jobs")
id=$(jq -er '.id' <<< "$job")
printf '任务编号 %s\n' "$id"

for i in {1..100}; do
  job=$(curl -fsS --max-time 15 "$site/api/v1/jobs/$id")
  status=$(jq -er '.status' <<< "$job")
  case "$status" in
    succeeded)
      path=$(jq -er '.result_url' <<< "$job")
      curl -fsS "$site$path" -o "result-$id.mp4"
      test -s "result-$id.mp4"
      printf '下载完成 result-%s.mp4\n' "$id"
      break ;;
    failed) jq '.error' <<< "$job"; break ;;
    queued|running) sleep 3 ;;
    *) printf '未知状态 %s\n' "$status"; break ;;
  esac
done
printf '最后查询状态 %s\n' "$status"
test "$status" = succeeded
```

验收通过需同时满足以下条件。

- 返回 `succeeded`，下载的 MP4 可播放，热点框和温度标注符合样片预期。
- 部署机执行 `docker compose logs --tail 100 hotspot`，找到对应任务编号，核对 `frames=`、`device=` 和 `error=`。GPU 部署应显示实际显卡名，成功任务应显示 `error=None`。
- 若最后状态仍为 `queued` 或 `running`，停止轮询不会取消任务。使用原任务编号继续查询，无需重新上传。

## 4. 升级、回滚和数据

Compose 项目名固定为 `dji-thermal-hotspot`。同一 Docker 主机上的各版本沿用同一命名卷 `hotspot-data`，挂载到容器的 `/data`。其中包含 SQLite、上传文件及处理结果。每个数据卷只运行一个实例，容器用户 UID/GID 为 10001。结果和终态记录保留 24 小时，需长期保存的结果请及时下载。

**升级**

1. 保留旧版本目录、镜像和 `.env`。暂停提交并等待现有任务完成。
2. 在新版本目录执行第 2 节，沿用原来的绑定 IP 和端口，确认镜像名指向新版本。若新版本涉及数据格式变化，先停服备份数据卷。
3. 使用原运行模式启动，再按第 3 节验收。不要在启动新版本后从旧目录执行 `down`，两者使用同一个 Compose 项目。

**回滚**

进入旧版本的 `hotspot/`，检查旧版 `.env` 和镜像是否仍在。必要时重新执行第 2.2 节。确认数据格式兼容后，用旧版本的 CPU 或 GPU 命令重新启动并验收。回滚镜像不会恢复已删除的数据。

**停服**

```bash
docker compose down
```

不要添加 `-v`，否则会删除任务数据卷。运行中强制停服可能使任务标记为 `INTERRUPTED`。

## 5. 常见问题

| 现象 | 先检查什么 |
|---|---|
| 找不到镜像 | 对照 `docker compose config --images`、`../image.txt` 和 `docker image ls`，确认已导入或拉取相同标签 |
| 其他主机无法连接 | 检查 `HOTSPOT_BIND` 是否仍为回环地址、宿主机端口及来源限制，调整后重新执行启动命令 |
| 容器健康但任务使用 CPU | 检查是否叠加 `compose.gpu.yaml`，再运行第 2.3 节的设备检查，核对驱动和 NVIDIA Container Toolkit |
| 上传返回 413 或 422 | 检查文件大小是否超过 1 GiB，画幅是否为 5:4，宽度是否在 320–3840 像素范围内，帧率是否为 1–60 FPS，总帧数是否超过 54000 |
| 返回 503 | 查看响应错误码。检查上传槽位、任务队列和 `/data` 磁盘余量，上传前至少需要 6 GiB 可用空间 |
| 任务失败 | 按任务编号查询 `error.code`，再查看容器日志。单个任务从进入运行状态起最多处理 60 分钟，不含排队时间 |
