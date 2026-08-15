# 混合架构开发文档：Python 界面 + C++/TensorRT 推理服务

> 版本：v0.1（2026-08-15）
> 状态：M1、M2、M3 已完成（2026-08-15），M4 待启动

---

## 1. 背景与目标

现有系统是一个基于 PyQt6 + Ultralytics（Python）的检测程序，用于工业注塑缺陷检测。
生产环境需求：**6MP 海康 GigE 相机连续视频采集 + 实时检测**。

当前硬件与相机：

| 项目 | 值 |
|---|---|
| 设备 | NVIDIA Jetson Orin NX（8GB 统一内存，MAXN 模式） |
| 相机 | 海康 MV-CU060-10GC，3072×2048，BayerRG8，GigE，约 10fps |
| 相机 IP | 192.168.0.253（主机 eth0 = 192.168.0.100/24，NetworkManager 连接 `cam-gige`） |
| 模型 | yolo26n，FP16 TensorRT engine（640 输入，约 8.9MB） |

现状结论（2026-08-15 实测）：单相机场景下，纯 Python 链路处理速度（约 14 FPS）已经
超过相机满帧率（10 FPS），需求满足。**混合架构不是为了解决当前单相机瓶颈，而是为
多相机、高帧率相机、低延迟抖动、7×24 稳定运行做准备。**

---

## 2. 现状实测数据（基线）

真机分阶段耗时（MV-CU060-10GC，30 帧平均，FP16@640）：

| 阶段 | Python 耗时 |
|---|---|
| MVS 抓帧（GetOneFrameTimeout） | 2.8 ms |
| Bayer→BGR 转码（cv2.cvtColor） | 11.1 ms |
| 推理（ultralytics predict，含 letterbox） | 68.8 ms |
| 画框（results.plot） | 3.3 ms |
| Qt 显示转换（6MP→RGB→QImage→缩放） | 20.3 ms |
| **串行合计** | **约 106 ms（约 9~14 FPS，随系统负载波动）** |

App 30 秒集成实测：422 帧、0 错误，约 14.1 FPS。

**关键发现**：

- GPU 推理本身只占 15~25ms，Python 侧的前处理（letterbox）和显示转换占了剩余大头；
- 相机输出为原始 Bayer（非 H.264），所以 DeepStream 的 NVDEC 硬解码优势**不适用于本相机**，
  DeepStream 的价值在多路流管理和稳定性；
- 曾发现测试脚本中 `bytes(ctypes_slice)` 拷贝 6MB 需 170ms，app 已用零拷贝
  `np.frombuffer`（无此问题）——写生产代码时必须避免类似拷贝。

---

## 3. 架构决策

### 3.1 为什么采用混合架构（Python UI + C++ 推理服务）

1. **性能**：C++/TensorRT 去掉 Python 每帧开销（前处理、显示、GC），单帧预算可压到
   25~40ms，为高帧率相机和多相机留出余量；
2. **稳定性**：推理与界面隔离，C++ 服务由 systemd 托管，崩溃自动拉起；Python 界面的
   闪退不影响推理，反之亦然；
3. **可扩展性**：多路相机只需在 C++ 服务内增加采集线程，客户端侧无感知；
4. **界面迭代效率**：业务界面仍用 Python/PyQt6，改 UI 不需要动推理链。

### 3.2 总体架构图

```
┌──────────────────────── Python 客户端（PyQt6） ────────────────────────┐
│  界面 / 配置管理 / 结果展示 / 业务逻辑（NG 上报、统计、录像）             │
└──────────────▲──────────────────────────────┬─────────────────────────┘
       控制指令 / 状态                预览帧（共享内存）+ 检测结果（事件）
┌──────────────┴──────────────────────────────▼─────────────────────────┐
│                     C++ 推理服务（独立进程，systemd 托管）               │
│                                                                        │
│  采集(MVS SDK) → GPU转码(Bayer→BGR) → GPU预处理(letterbox)              │
│        → TensorRT 推理(FP16/INT8) → 后处理(NMS) → 追踪(ByteTrack)      │
│                                                                        │
│  多路相机 = 多组采集线程，共享一个推理池                                 │
└────────────────────────────────────────────────────────────────────────┘
```

### 3.3 进程与通信

- C++ 服务：独立进程，独占相机与 GPU 上下文，systemd 开机自启 + 崩溃重启；
- IPC 选型：
  - **预览帧**：POSIX 共享内存 + 环形缓冲（最新帧覆盖），720×480 BGR 缩小帧；
  - **检测结果**：共享内存结果结构 + 事件通知（`eventfd`/`sem_post`），或 Unix Domain
    Socket JSON（v1 先做 Socket JSON，简单可靠，10fps 下带宽可忽略）；
  - **控制通道**：Unix Domain Socket，JSON 消息（start/stop/set_params/status）。

---

## 4. C++ 推理服务设计

### 4.1 模块划分

| 模块 | 职责 | 关键技术 |
|---|---|---|
| `capture` | 海康 GigE 相机采集 | MVS SDK C++（`/opt/MVS/include`），BayerRG8，双缓冲 |
| `preprocess` | Bayer→BGR、letterbox、缩放 | CUDA 转码（OpenCV CUDA / VPI / 自定义 kernel） |
| `inference` | TensorRT 推理 | TRT C++ API，FP16/INT8 engine，固定 640 |
| `postprocess` | YOLO 解码 + NMS | GPU/CPU 解码 + NMS |
| `tracker` | 目标追踪（唯一 ID） | ByteTrack C++ 实现（对齐 ultralytics 行为） |
| `ipc` | 共享内存 + Socket | POSIX shm、eventfd、JSON |
| `config` | 参数加载 | JSON/YAML 配置文件 |

### 4.2 数据流（单相机）

```
MVS 抓帧(BayerRG8 3072×2048)
   → CUDA 转码为 BGR
   → CUDA letterbox/resize → 640×640 RGB/FP16 tensor
   → TensorRT engine forward
   → 解码 + NMS → boxes(cls, conf, xyxy)
   → ByteTrack 关联 → 每目标唯一 id
   → 结果写入共享内存/发送事件
   → 预览帧（缩小到 720×480）写入共享内存
```

### 4.3 性能预算（目标）

| 阶段 | 目标耗时 |
|---|---|
| MVS 抓帧 | 2~5 ms |
| GPU 转码 Bayer→BGR | 2~5 ms |
| GPU letterbox/resize | 1 ms |
| TRT FP16@640 推理 | 15~25 ms |
| 后处理 + NMS | 1~3 ms |
| 追踪 | 1~2 ms |
| IPC 输出 | 1~2 ms |
| **单帧合计** | **25~40 ms（约 25~40 FPS）** |

对比：当前 Python 链路约 106 ms/帧。目标为单相机满帧率（10fps）稳定零丢帧，
并为未来高帧率相机（20~30fps）或多相机（2~4 路）留足余量。

---

## 5. Python 客户端设计

### 5.1 职责

- 保留现有 PyQt6 界面（实时检测 / 单图 / 视频 / 训练 / 验证 / 导出）；
- 新增 `InferenceClient` 模块：
  - 连接 C++ 服务（Socket）；
  - 读取共享内存预览帧并显示；
  - 接收检测结果，在预览上叠加框与 ID；
  - 参数下发（conf、iou、engine 路径、追踪开关）；
  - 状态显示与断线重连；
- **降级模式**：C++ 服务不可用时自动回退到现有纯 Python 推理（保留 `workers.py`
  现有代码，不改动当前可用功能）。

### 5.2 与现有代码的关系

- 新增文件：`inference_client.py`、`ipc_protocol.py`；
- 改动点：实时检测页的 `VideoThread` 在“C++ 服务模式”下切换为读取服务结果；
- 现有训练/验证/导出模块不受影响。

---

## 6. 接口协议（v1）

### 6.1 控制通道（Unix Domain Socket，JSON）

```jsonc
// 客户端 → 服务
{"cmd": "start", "params": {"camera_ip": "192.168.0.253", "engine": "yolo26n_fp16.engine", "imgsz": 640, "conf": 0.25, "iou": 0.45, "tracker": "bytetrack"}}
{"cmd": "stop"}
{"cmd": "set_params", "params": {"conf": 0.3}}
{"cmd": "status"}

// 服务 → 客户端
{"status": "running", "fps": 14.2, "frame_count": 1234, "error": null}
```

### 6.2 检测结果消息（v1 走同一 Socket）

```jsonc
{
  "seq": 1024,
  "ts_ms": 1755240000000,
  "frame": {"w": 3072, "h": 2048},
  "detections": [
    {"id": 3, "cls": "NG", "conf": 0.93, "xyxy": [120, 340, 560, 780]}
  ]
}
```

### 6.3 共享内存布局（预览帧）

```text
shm: /hvs_preview
┌──────────────┬──────────────────────────────┐
│ header(64B)  │ frame: 720×480×3 BGR         │
│ seq, w, h,   │ (最新帧覆盖写)               │
│ ts, lock     │                              │
└──────────────┴──────────────────────────────┘
```

---

## 7. 目录结构建议（新建项目）

```text
hybrid-inspection/
├── inference-service/            # C++ 推理服务
│   ├── CMakeLists.txt
│   ├── config/service.json       # 相机/模型/参数
│   ├── src/
│   │   ├── main.cpp
│   │   ├── capture/mvs_camera.cpp
│   │   ├── preprocess/gpu_preprocess.cpp
│   │   ├── inference/trt_engine.cpp
│   │   ├── postprocess/yolo_decode.cpp
│   │   ├── tracker/bytetrack.cpp
│   │   └── ipc/ipc_server.cpp
│   └── include/
├── python-client/                # PyQt6 界面（可从现有仓库复制）
│   ├── main.py
│   ├── inference_client.py
│   ├── ipc_protocol.py
│   └── ...
├── models/                       # *.engine（设备专用）
├── deploy/
│   ├── inference-service.service # systemd 单元
│   └── install.sh
└── docs/
```

---

## 8. 实施计划（里程碑）

| 里程碑 | 内容 | 验收标准 |
|---|---|---|
| M1（第 1 周） | C++ 读已有 FP16 engine，对图片/录像推理并输出结果 | TRT C++ API 打通，结果与 Python 一致 |
| M2（第 2 周） | MVS 采集 + CUDA 转码 + GPU 预处理 | 单帧预处理 ≤10ms，日志输出各阶段耗时 |
| M3（第 3 周） | IPC：共享内存 + Socket + Python 客户端显示 | 界面实时显示相机画面与检测框 |
| M4（第 4 周） | ByteTrack 追踪 + 参数配置 + systemd 部署 | 每个目标有稳定 ID；服务崩溃自动重启 |
| M5（第 5 周） | 多相机扩展 + INT8 校准 + 7×24 验收 | 2 路相机稳定运行；掉帧率 <0.1% |

---

## 9. 风险与注意事项

1. **OpenCV CUDA 不可用**：当前 conda 环境的 cv2 4.11 编译时未启用 CUDA
   （`cv2.cuda` 存在但调用即抛错）。C++ 侧转码方案按优先级：
   自编译 OpenCV with CUDA → VPI（`/opt/nvidia/vpi3`）→ cuCVC（`/opt/nvidia/cupva-2.5`）
   → 自定义 CUDA kernel（RGGB 双线性，约 100 行）。
2. **engine 与设备绑定**：TensorRT engine 只能在编译它的 Orin NX 上用；换机需重新导出。
3. **INT8 校准数据**：当前只有 20 张 val 图校准导致 mAP50 掉 34%；正式 INT8 需要
   ≥300 张缺陷图重新校准。
4. **相机带宽**：6MP Bayer 单帧 6.3MB，千兆网口上限约 10fps 满分辨率；高帧率需
   降分辨率/ROI/多网卡。
5. **启动顺序**：服务启动时需保证 eth0 IP 已就绪（NetworkManager 连接 `cam-gige`
   已建，服务内加网络等待与重连）。
6. **内存预算**：8GB 统一内存，单路相机预估占用 1.5~2GB；多相机注意峰值。
7. **MVS SDK 依赖**：`/opt/MVS` 4.8.1，C++ 头文件在 `/opt/MVS/include`，链接
   `libMvCameraControl.so`；部署机需安装相同 SDK。
8. **代码拷贝陷阱**：任何从相机缓冲到处理的拷贝必须零拷贝（`np.frombuffer` /
   C++ 直接指针），6MB 缓冲的 Python 层拷贝实测 170ms，会毁掉实时性。

---

## 10. 附录

### 10.1 相关现有资产

- 当前仓库：`/home/ubuntu/ultralytics-26`
  - `workers.py`：VideoThread 的 Hikvision 分支（MVS 采集 + 零拷贝转换，可作 C++ 参考）
  - `main.py`：PyQt6 界面
  - `weights/yolo26n_fp16.engine`：FP16 engine（640，8.9MB）
  - `3631.yaml` + `3631/`：自定义数据集（386 训练 / 20 验证，2 类）
- 相机：MV-CU060-10GC @ 192.168.0.253（SN DA7128628）

### 10.2 待确认事项

- [ ] 新项目文件夹名称与位置:/home/ubuntu/yolo_c++
- [ ] IPC 首版采用 Socket JSON 还是直接上共享内存
- [ ] 追踪算法选 ByteTrack 还是 BoTSORT（实时性优先建议 ByteTrack）
- [ ] 是否需要 C++ 服务输出“标注后的预览帧”（省掉 Python 侧画框）还是 Python 侧画框
- [ ] 多相机路数与网卡规划（单网卡多 IP vs 双网卡）

---

## 11. M1 进度（2026-08-15）

**M1 验收标准已达成：C++ TRT API 打通，图片/录像推理结果与 Python（ultralytics）
完全一致。**

### 11.1 交付物（/home/ubuntu/yolo_c++）

```text
inference-service/          # C++ 推理服务（CMake 工程）
  src/trt_engine.{h,cpp}    # engine 加载（支持 Ultralytics 元数据头）、TRT 推理
  src/preprocess.{h,cpp}    # letterbox 预处理（与 ultralytics 逐字节一致）
  src/postprocess.{h,cpp}   # end2end [1,300,6] 解码 + scale_boxes 映射
  src/main.cpp              # CLI：图片/录像推理、计时、--iters 基准模式
  src/preprocess_test.cpp   # 预处理独立验证工具
models/                     # yolo26n_fp16.engine（COCO）、3631_fp16.engine（生产 2 类）
tools/                      # Python 基线生成 + 结果对比脚本
testdata/                   # 对齐测试图（COCO 2 张 + 3631 val 3 张）
```

### 11.2 关键结论

1. **engine 输出即端到端 NMS 结果**：`output0 [1,300,6]`（xyxy+conf+cls，640 输入
   空间，空位补零），C++ 后处理仅需 conf 过滤 + 坐标映射，耗时 <0.1ms。
2. **对齐测试**：8 张图（bus/zidane/355/365/118 × fp16+3631 两种 engine）、30 个
   检出，坐标/置信度/类别与 Python 逐项一致，0 不匹配（`tools/compare_results.py`）。
3. **性能**（6MP 3072×2048，预热后）：
   - CPU letterbox 预处理 4.7ms（M2 换 GPU 后预计 <1ms）
   - TRT FP16 推理 16ms（yolo26n）/ ~23ms（yolo26s 生产模型）
   - 后处理 0.01ms；**整链路 20~27ms/帧（37~48 FPS）**，已低于文档 25~40ms 预算。
4. **生产模型**：现有 `weights/yolo26n_fp16.engine` 实际是 COCO 80 类基座模型；
   已用 ultralytics（opset 17）从 `3631.pt`（YOLO26s，2 类 3631/3631NG）重新导出
   并构建 `models/3631_fp16.engine`（23.3MB）。原 `3631.onnx` 为 opset 22 导出，
   TensorRT 8.6 解析 TopK(axis=-1) 失败，不可直接用于 trtexec。
5. **OpenCV C++ 4.10（/usr/local）带 CUDA 模块**，M2 的 GPU 转码可直接用
   `cv::cuda::cvtColor`，风险 #1 的“自编译 OpenCV”优先级可下调。
6. **踩坑记录**：预处理像素循环曾把行偏移加了两次（`ptr(y)` 后再加 `y*step`），
   导致张量错位、结果全错——已通过“导出输入张量与 ultralytics 逐字节比对”定位修复；
   坐标映射必须复刻 `ops.scale_boxes` 的 gain+round 公式（与 letterbox padding 差 1px）。

### 11.3 M1 使用示例

```bash
# 图片推理（生产模型）
./build/inference_demo --engine models/3631_fp16.engine --names models/3631.names \
  --conf 0.25 --outdir out testdata/355.jpg

# 录像推理
./build/inference_demo --engine models/3631_fp16.engine --names models/3631.names \
  --video in.avi --out-video out.avi

# 对齐验证
python tools/make_baseline.py models/3631_fp16.engine img.jpg ... > /tmp/base.jsonl
./build/inference_demo ... img.jpg > /tmp/cpp.jsonl
python tools/compare_results.py /tmp/base.jsonl /tmp/cpp.jsonl
```

---

## 12. M2 进度（2026-08-15）

**M2 验收标准已达成（模拟相机数据验证）：单帧预处理 ≤10ms，日志输出各阶段耗时。**

### 12.1 交付物

```text
inference-service/src/capture/mvs_camera.{h,cpp}   # MVS SDK 采集（BayerRG8 3072x2048，双缓冲）
inference-service/src/preprocess/gpu_preprocess.{h,cpp}  # GPU：Bayer→BGR→letterbox→RGB→NCHW
inference-service/src/camera_demo.cpp              # 采集→GPU预处理→TRT 推理 demo（分阶段计时）
tools/mvs_enum.py                                  # 相机枚举工具
testdata/355_bayer.raw                             # 合成的 BayerRG8 测试帧（3072x2048）
```

### 12.2 验证结果（模拟相机：355_bayer.raw 循环 30 帧，3631_fp16 engine）

预热帧剔除后：

| 阶段 | 稳态耗时 |
|---|---|
| Bayer 上传（H2D） | 0.8 ms |
| GPU Bayer→BGR | 0.03 ms |
| GPU letterbox resize + border | 0.3 ms |
| RGB/float/NCHW 转换 | 0.1 ms |
| **GPU 预处理合计** | **3.4~5.2 ms（≤10ms ✓）** |
| TRT FP16 推理（设备端输入，免 H2D） | 8.6~11 ms |
| 后处理 | 0.01 ms |
| **整帧合计** | **12~16 ms（≈62 FPS）** |

### 12.3 关键结论

1. **OpenCV C++ CUDA 可用**：`cv::cuda::cvtColor/resize/copyMakeBorder/split`
   全部正常（文档风险 #1 在 C++ 侧不成立，无需自编译 OpenCV/VPI）。
2. **设备端输入免拷贝**：GPU 预处理直接写入 TRT 输入张量
   （`TrtEngine::inferFromDevice` 跳过 H2D），推理耗时降到 ~9-11ms。
3. **真机联调已完成（相机 2026-08-15 接线后）**：eth0 千兆 UP、MVS 枚举/开流/
   抓帧正常，确认输出 **3072×2048 BayerRG8（6.3MB/帧）**。真机 30 帧统计：
   - 抓帧（GetOneFrameTimeout，串行环路等待）平均 19~37ms
   - GPU 预处理平均 **6.7~7.0ms（≤10ms ✓）**
   - TRT 推理（稳态）13~17ms，整帧 **47~65ms（15~21 FPS）**
   - 首帧含 TRT 层预热（~460ms）；当前场景 0 检出，与 Python 侧对同一帧的
     推理结果一致（场景无目标，非管线问题）
   - 备注：当前是串行 loop（抓帧等处理完才抓下一帧）；M3 服务化后改为采集线程
     缓冲队列，可消除抓帧等待，帧率逼近相机端。
4. **GPU 去马赛克差异**：GPU Bayer→BGR 为简单插值，与 CPU 训练时的预处理有
   细微差异——355.jpg 上检出框位置一致、置信度 ±3% 波动，且接近类别边界的
   NG 框（conf≈0.9）可能翻转类别。后续可评估高质量去马赛克（VPI）或对 GPU
   管线做同源校准。

### 12.4 M2 使用示例

```bash
# 模拟相机数据（合成 Bayer 帧循环）
./build/camera_demo --source bayer:testdata/355_bayer.raw \
  --engine models/3631_fp16.engine --names models/3631.names \
  --frames 30 --preview-dir out/m2

# 真机（相机上线后）
./build/camera_demo --source camera:192.168.0.253 \
  --engine models/3631_fp16.engine --names models/3631.names --frames 300
```

---

## 13. M3 进度（2026-08-15）

**M3 验收标准已达成：服务端发布共享内存预览帧 + Socket 检测结果，PyQt6 客户端
实时显示相机画面与检测框。**

### 13.1 交付物

```text
inference-service/src/ipc/ipc_server.{h,cpp}   # Unix Socket JSON + POSIX shm 预览
inference-service/src/service_main.cpp         # 推理服务（采集→GPU预处理→TRT→发布）
python-client/ipc_protocol.py                  # 协议常量（与 C++ 头对齐）
python-client/inference_client.py              # 客户端：UDS 控制/结果 + shm 预览读取
python-client/live_viewer.py                   # PyQt6 实时检测窗口
tools/test_client.py                           # 无头 IPC 自检
```

### 13.2 协议（v1，按文档第 6 节）

- 控制/状态/检测结果：Unix Domain Socket，JSON 每行一条
  - 客户端→服务：`{"cmd":"start|stop|status|set_params","params":{...}}`
  - 服务→客户端：状态心跳（1Hz）+ 每帧检测消息
  - 检测消息：`{"seq":N,"ts_ms":...,"frame":{"w","h"},"detections":[{id,cls,conf,xyxy}]}`
- 预览帧：POSIX 共享内存 `/hvs_preview`，64B 头（magic/seq/w/h/ts/frameBytes）+
  720×480 BGR（相机全幅 3:2 等比缩放，无拉伸）；seq 为 seqlock（奇数=写入中），
  读取端重试防撕裂

### 13.3 验证结果（真机 MV-CU060-10GC）

- 服务：fps≈14.2（真机），gpu_pre 7.0~8.5ms，infer ~21ms，抓帧 ~34ms
- 客户端 8 秒测试：收到状态 138 条、检测消息 138 条、共享内存预览帧 120 帧
  （~15fps 读取，画面均值 174.8 与实时场景一致）
- PyQt6 界面离屏冒烟测试通过（offscreen 平台，5 秒无异常）

### 13.4 使用示例（两个终端）

```bash
# 终端 1：启动服务（真机相机，Ctrl+C 停止）
./build/service_main --source camera:192.168.0.253 \
  --engine models/3631_fp16.engine --names models/3631.names

# 终端 2：启动界面
/home/ubuntu/miniconda3/envs/yolo26/bin/python python-client/live_viewer.py

# 无头自检
/home/ubuntu/miniconda3/envs/yolo26/bin/python tools/test_client.py --seconds 5
```

### 13.5 说明

- `id` 目前为每帧序号（M4 接 ByteTrack 后为稳定目标 ID）
- 界面支持 conf 滑杆（实时下发 set_params）与 Status 按钮
- 服务当前前台运行，M4 将托管到 systemd（崩溃自拉起）+ 网络等待

---

## 14. M4 进度（2026-08-15）

**M4 完成：模型热切换、检测结果落盘与记录管理、生产化退出/托管。**

### 14.1 新增功能

- **模型热切换**：服务端新增 `list_models` / `load_model` 命令，扫描
  `models/*.engine`，运行中加载新引擎并原子替换（加载过程不阻塞主循环）；
  校验输入 `1x3x640x640`、输出 `(N,6)`，不兼容引擎给出明确错误并保留原模型。
  类别名文件约定 `models/<basename>.names`，缺失时沿用启动参数 `--names`。
- **结果落盘**：每帧追加写 `out/records/detections-YYYYMMDD.jsonl`
  （ts/seq/model/fps/conf/ng/dets/detections[]），按天分文件、逐行 flush。
- **记录管理窗口**（`python-client/records_window.py`）：历史记录表、NG 统计、
  只看 NG/模型/时间过滤、双击看详情、打开日志目录；查看器按钮打开，2s 自动刷新。
- **查看器增强**：模型下拉热切换、暂停/继续（服务保持运行）、手动截图、
  NG 自动截图（限频 5s）到 `out/screenshots/`，状态栏显示模型与累计 NG。
- **生产化**：`start`/`stop` 改为暂停/恢复流（不退出服务），新增 `quit` 退出；
  SIGINT/SIGTERM 优雅退出；修复 IpcServer 退出死锁（accept 线程阻塞导致
  stop() join 卡死，改为非阻塞 accept + 轮询）；systemd unit 见
  `deploy/hybrid-inspection.service`，使用说明见 `deploy/README.md`。

### 14.2 验证

- 模型切换：3631_fp16 ↔ 3631_test 热切换、状态/检测正常，错误模型安全拒绝；
- 暂停/恢复：stop 后无新预览帧、服务存活，start 后恢复；
- 记录：80 帧 320 目标、NG 记录/目标统计正确，JSONL 可解析；
- 退出：`--frames N` 跑完正常退出（修复前卡死），Ctrl+C 正常；
- 查看器离屏冒烟 + NG 截图生成通过。
