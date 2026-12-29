# DJI 红外热点 API 容器部署

面向 Linux x86-64，使用 Docker Engine 和 Compose v2。默认 CPU，GPU 使用同一镜像并覆盖启动参数。容器内以 UID/GID 10001 运行单进程 HTTPS 服务，使用 `final` 检测和 libx264 编码。数据卷所在磁盘至少预留 6 GiB。

## 准备配置

在项目根目录执行以下命令。首次部署生成随机令牌，已有配置时保留原文件。

```sh
cd docker
umask 077
if [ ! -e .env ]; then
  token=$(openssl rand -hex 32) && sed "s/^HOTSPOT_TOKEN=.*/HOTSPOT_TOKEN=$token/" .env.example > .env
  unset token
fi
mkdir -p tls
```

把服务域名对应的 PEM 证书链放在 `tls/cert.pem`，匹配的无口令私钥放在 `tls/key.pem`。使用专用目录，确保容器用户可读。在普通 Linux Docker 主机上可执行以下命令。

```sh
sudo chgrp 10001 tls tls/cert.pem tls/key.pem
chmod 750 tls
chmod 640 tls/cert.pem tls/key.pem
```

`.env` 和 `tls/` 已排除在 Git 与构建上下文之外。服务沿用 Bearer 令牌鉴权。默认只发布到宿主机 `127.0.0.1:8443`。需从内网直连时，在 `.env` 将 `HOTSPOT_BIND` 设置为宿主机内网 IP，通过 `HOTSPOT_PORT` 修改宿主机端口。客户端使用与证书匹配的域名。

## 启动 CPU 服务

下列命令均在 `docker/` 执行。构建上下文为仓库根目录。

```sh
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs --tail 100 hotspot
```

仅构建镜像可运行 `docker build -f Dockerfile -t dji-thermal-hotspot:local ..`，无需令牌或证书。

## 启动 NVIDIA GPU 服务

宿主机需安装支持 OpenCL 的 NVIDIA 驱动，并为 Docker 配置 NVIDIA Container Toolkit。以下命令会替换同项目的 CPU 容器。切换前请等待运行中的任务结束。

```sh
docker compose -f compose.yaml -f compose.gpu.yaml config --quiet
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
docker compose -f compose.yaml -f compose.gpu.yaml exec hotspot python -c 'from gpu import GPU; print(GPU().device)'
```

最后一条命令应输出显卡型号。按[接口示例](../README.md#rest-api-服务)提交视频后，查看任务完成日志中的 `device=`。GPU 初始化失败时服务会回退到 CPU，缺少容器 GPU 运行环境时 Docker 可能直接拒绝启动。切回 CPU 时使用基础配置重新执行 `docker compose up -d`。

## 验收和数据

- `docker compose ps` 应显示 `healthy`。健康检查通过容器内回环地址请求 `/healthz`，使用挂载的证书作为信任锚。该接口限制本机访问，从宿主机经端口转发访问可能返回 404。
- SQLite、上传和结果文件保存在命名卷 `hotspot-data` 的 `/data` 下。每个数据卷只能运行一个实例。任务保留和清理规则见[接口文档](../docs/rest-api.md)。
- 在对应的 Compose 命令中使用 `down` 停止服务并保留数据卷。不要添加 `-v`，否则会删除任务数据。
- 修改令牌或更换证书后，用对应配置执行 `up -d --force-recreate`。不要将含令牌的完整 Compose 渲染结果放入日志。
