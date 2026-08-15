# 混合检测系统部署说明

面向日常使用,不需要懂代码。系统由两部分组成:

| 部分 | 作用 | 怎么跑 |
|---|---|---|
| 检测服务 `service_main` | 采集相机画面 → GPU 预处理 → YOLO 推理 → 发布画面和检测结果,并把结果写入日志 | 终端 1 或系统服务 |
| 查看器 `live_viewer.py` | 显示实时画面、检测框,切换模型、暂停/继续、截图、查看检测记录 | 终端 2(带桌面) |

## 一、快速启动(手动方式,两个终端)

终端 1:

```bash
cd /home/ubuntu/yolo_c++
./build/service_main --source camera:192.168.0.253 \
  --engine models/3631_fp16.engine --names models/3631.names
```

看到 `service listening on /tmp/hvs_service.sock` 即启动成功,按 `Ctrl+C` 停止。

终端 2:

```bash
cd /home/ubuntu/yolo_c++
/home/ubuntu/miniconda3/envs/yolo26/bin/python python-client/live_viewer.py
```

## 二、作为系统服务自动运行(推荐生产)

```bash
sudo cp deploy/hybrid-inspection.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now hybrid-inspection
```

常用命令:

```bash
systemctl status hybrid-inspection   # 查看状态
sudo systemctl restart hybrid-inspection   # 重启
sudo systemctl stop hybrid-inspection      # 停止
journalctl -u hybrid-inspection -f         # 看日志
```

服务崩溃会自动重启(`Restart=always`)。界面仍然用终端 2 打开查看器。

## 三、查看器怎么用

- **检测模型**:顶部下拉框选择,选完自动热切换,不用重启服务;切换失败会弹窗提示并保留原模型。
- **置信度**:拖动滑杆,实时生效。
- **暂停 / 继续**:暂停检测(服务保持运行),再点继续恢复。
- **截图**:保存当前画面(含检测框)到 `out/screenshots/`。
- **检测记录**:打开管理窗口,自动刷新,可按"只看 NG / 模型 / 时间"过滤,双击某行看详情;出现 NG 时还会自动保存截图(至少间隔 5 秒)。

## 四、更换检测模型

1. 把引擎文件放到 `models/` 目录,例如 `models/my_model.engine`;
2. 类别名文件与引擎同名放在同目录: `models/my_model.names`(每行一个类别名,包含 `NG` 字样的类会被识别为不良品);没有 `.names` 时沿用启动参数里的类别文件;
3. 重新打开查看器(或点刷新),下拉框里就能选到新模型。

要求:引擎输入必须是 `1x3x640x640`,输出必须是 `(N,6)` 检测张量(与仓库内 `3631_fp16.engine` 一致),否则切换时会给出明确错误并保留当前模型。

## 五、检测记录与数据

- 每帧检测结果写入 `out/records/detections-YYYYMMDD.jsonl`(按天分文件,追加写入,每行一条 JSON);
- 每条记录含:时间、模型、fps、置信度阈值、是否 NG、目标列表(类别/置信度/坐标/是否 NG);
- 截图保存在 `out/screenshots/`;
- 服务控制命令:`status` / `list_models` / `load_model` / `set_params` / `start` / `stop` / `quit`(Unix socket JSON 协议,与 python-client 对应)。

## 六、常见问题

- **启动时报相机无权限(0x80000203)**:相机被其他程序(MVS 客户端或另一个服务)占用,先关掉占用方。
- **界面显示"未连接"**:确认服务已启动;服务重启后查看器会自动重连。
- **GPU/CUDA 报错**:确认当前用户有 `/dev/nvidia*` 访问权限(systemd 服务默认以 ubuntu 用户运行)。
- **想换相机 IP 或预览分辨率**:修改启动命令参数(`--source`、`--cam-width`、`--cam-height`、`--preview-w`、`--preview-h`),systemd 部署时同步修改 unit 文件。
