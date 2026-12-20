# DQN Train GPU Restruction — 0.1

Windows 原生 5×5 连四强化学习训练实验项目。黑白棋使用独立 online/target 网络，GPU 同时驻留；TUI 提供训练、Probe、评估和本地 HTTP Agent 控制。

> **本项目当前只针对 AMD ROCm/HIP 后端做了优化。0.1 的验证环境为 Windows HIP SDK / ROCm 工具链 7.13.0、gfx1151。CUDA、DirectML、Vulkan 以及其他 ROCm 版本没有完成本版适配与性能验证；界面出现其他后端名称不代表已支持。**

## 运行范围

- 当前二进制：Windows x64、AMD **gfx1151**（在 Radeon 8060S 上验证）。
- 需要 AMD 驱动、HIP SDK / ROCm 工具链 **7.13.0** 和 Microsoft Visual C++ x64 运行库。随该工具链验证的 `amdhip64_7.dll` 文件版本为 **10.0.3581.0**；DLL 文件版本与 SDK 版本不是同一个编号。
- 本版不是通用 GPU 包；Linux、双 MI50/gfx906、Android 和网页客户端尚未发布。

下载 Release 中的 `DQN_Train_GPU_Restruction-0.1-windows-x64-gfx1151.zip`，解压至可写目录，运行 `Start.cmd`。启动脚本从本机 HIP SDK 准备匹配的运行库，然后打开 TUI；TUI 默认启动 Trainer。也可以先运行 `Start.cmd -NoTrain`，只打开界面。

HIP SDK 可通过环境变量 `HIP_PATH` 指定。启动器也检查 `D:\AMD_ROCm` 及 AMD 默认安装目录。SDK：<https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html>。VC++ 运行库：<https://aka.ms/vs/17/release/vc_redist.x64.exe>。

## 0.1 内容

- 独立黑白网络与按方训练状态。
- 不对称终局步长奖励；黑棋早败额外惩罚已删除。
- 技能门槛驱动课程、Minimax 干扰、冻结/历史快照对手。
- 分色技能回归检测、有限批次复习及冷却；复习结束恢复正常学习率。
- V14 checkpoint 和同代记忆恢复，兼容已有旧格式。
- Probe 拓扑、分色参数更新诊断；GPU Analyze 使用现有版本。
- 内置本地 HTTP：首选端口 17865，冲突时尝试 17866–17874。运行后在 `tui_http_endpoint.json` 查找实际地址和访问令牌；`GET /api/help` 返回使用说明。

默认启用新课程和复习，从空数据开始。课程门槛保持保守值。System 面板和 `course status` 显示课程状态。训练文件保存在程序目录下；不要覆盖现有存档安装新版本。

## 验证边界

15 项机制回归通过，另通过 TUI 界面回归和 HTTP 冒烟。真实 TUI HTTP 启动、GPU 短训、V14 保存退出和恢复到 EP20→40→60 已验证。完整课程长期推进及学习效果尚未验证；0.1 是实验发布。

详见 [机制说明](COMPETENCY_HTTP_UPGRADE.md)、[部署验收](TRAINING_DEPLOYMENT_20261013.md)、[架构说明](ARCHITECTURE.md)。

## 构建

当前项目使用 Visual Studio C++ v145、Windows SDK 和 HIP 工具链。默认开发路径在项目文件中，可覆盖 `DqnRocmRoot` 和 `DqnGpuArch`；当前验证架构为 `gfx1151`。运行 `tests/run_competency_regressions.ps1 -IncludeGpu` 执行隔离构建及回归；该脚本的本机工具路径需按环境调整。

公开仓库首次发布使用源码快照，不附带旧训练数据或本机诊断记录；原始提交见 `SOURCE_PROVENANCE.json`。第三方 ADLX 的许可文件位于其源码目录，HIP/驱动由用户从 AMD 安装。

项目开发由多种模型参与协作。按项目维护者提供的名单，参与模型包括：小米 Mimo V2.5 Pro、V2.6 Pro Flash；DeepSeek V4 Pro Flash、V4.1 Flash；GPT 5.6、Sol 5.6 Luna、6.1 sol、6 Astra luna。名称按维护者提供的称呼记录。

发布整理协作署名：GPT6-Astra（仅指本次发布整理，不代表全部开发贡献）。

## 许可证

本项目的原创代码采用 [MIT + NO CLAUDE 许可证（MITNC-1.0）](LICENSE)。该许可不向 Anthropic 及第 2 条所列的其他主体授予使用权。再分发时须保留版权和许可声明，衍生作品也须遵守第 2 条。

以下内容不在本项目的授权范围内。

- 第三方代码及资源各自适用原有许可，包括 [AMD ADLX SDK](GPU_Analyzer/third_party/adlx/)。
- 视频及其转换、嵌入的数据由原权利人保留权利，包括 `DQN_Main_TUI_No_Terminal/` 下的 `badapple_80x25_mono.bav` 和 `badapple_bav_data.h`。
