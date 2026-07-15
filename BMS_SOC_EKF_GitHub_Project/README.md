# 基于二阶 RC 模型与 EKF 的锂电池 SOC 估算系统

这是一个可以直接运行、测试的 BMS 算法练习项目。项目覆盖：

- OCV-SOC 曲线建模与插值
- HPPC 风格脉冲数据生成与参数辨识
- 二阶 RC（Thevenin）电池模型
- 安时积分与扩展卡尔曼滤波（EKF）SOC 估算
- 动态工况验证与误差统计
- 纯 C 语言嵌入式版本
- Python/C 单元测试
- MATLAB 复现实验脚本

> 默认使用可复现的合成数据，因此克隆后无需额外下载数据即可跑通完整流程。后续可按本文的数据格式替换为真实 HPPC、FUDS、UDDS 或实车采集数据。

## 1. 算法模型

状态向量：

```text
x = [SOC, U1, U2]^T
```

离散状态方程：

```text
SOC(k+1) = SOC(k) - eta * I(k) * dt / (3600 * Cn)
U1(k+1)  = a1 * U1(k) + R1 * (1-a1) * I(k)
U2(k+1)  = a2 * U2(k) + R2 * (1-a2) * I(k)
```

其中 `a1 = exp(-dt/(R1*C1))`，`a2 = exp(-dt/(R2*C2))`，约定放电电流为正。

端电压方程：

```text
Ut = OCV(SOC) - I*R0 - U1 - U2
```

EKF 使用端电压观测修正安时积分累积误差。

## 2. 目录结构

```text
.
├── run_demo.py                  # 一键运行入口
├── src/bms_soc/                 # Python 算法源码
├── tests/                       # Python 单元测试
├── data/                        # 自动生成的 OCV/HPPC/动态工况数据
├── results/                     # 自动生成的图、CSV、JSON 指标
├── c/                           # 纯 C 嵌入式实现、示例和测试
├── matlab/run_demo.m            # MATLAB 复现实验脚本
├── docs/algorithm.md            # 公式与工程说明
└── .github/workflows/ci.yml     # GitHub Actions
```

## 3. Python 一键运行

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_demo.py
pytest -q
```

### Ubuntu / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_demo.py
pytest -q
```

运行完成后，终端会打印参数辨识结果和 SOC 误差指标，`results/` 中会生成：

- `01_soc_estimation.png`
- `02_soc_error.png`
- `03_voltage_reconstruction.png`
- `04_parameter_identification.png`
- `05_parameter_comparison.png`
- `soc_estimation_results.csv`
- `identified_parameters.json`
- `summary.json`

常用参数：

```bash
python run_demo.py --help
python run_demo.py --regenerate-data
python run_demo.py --skip-identification
python run_demo.py --initial-soc 0.65
```

## 4. 编译纯 C 版本

### Linux / macOS / MinGW

```bash
cmake -S c -B c/build -DCMAKE_BUILD_TYPE=Release
cmake --build c/build
ctest --test-dir c/build --output-on-failure
./c/build/bms_ekf_demo
```

### Visual Studio

```powershell
cmake -S c -B c/build
cmake --build c/build --config Release
ctest --test-dir c/build -C Release --output-on-failure
.\c\build\Release\bms_ekf_demo.exe
```

C 版本特点：

- 不依赖动态内存
- 状态和 3×3 协方差均使用定长数组
- OCV-SOC 采用查表线性插值
- 使用 Joseph 形式更新协方差，提高数值稳定性
- 带 SOC 0~1 边界保护与参数合法性检查

## 5. MATLAB 运行

先运行一次 Python 主程序生成数据和辨识参数，然后在 MATLAB 中执行：

```matlab
cd matlab
run_demo
```

脚本会读取 `data/` 和 `results/identified_parameters.json`，独立复现 EKF 估算并绘图。

## 6. 替换为真实实验数据

### OCV-SOC 数据 `data/ocv_soc.csv`

```text
soc,ocv
0.00,3.02
...
1.00,4.18
```

SOC 使用 0~1，电压单位 V。建议数据单调，并覆盖实际工作 SOC 区间。

### HPPC 数据 `data/hppc_data.csv`

必须包含：

```text
time_s,current_a,voltage_v
```

可选包含 `true_soc`，仅用于仿真评价，不参与参数辨识。

### 动态工况 `data/dynamic_cycle.csv`

必须包含：

```text
time_s,current_a,voltage_v
```

若有参考 SOC，可增加 `true_soc`，程序将自动计算 RMSE、MAE 和最大误差；没有参考 SOC 时仍可输出估计结果。

在使用真实数据时，应同步修改 `config/default_config.json` 中的额定容量、采样周期、初始参数、噪声协方差和初始 SOC。

## 7. 上传 GitHub

在项目根目录执行：

```bash
git init
git add .
git commit -m "feat: implement second-order RC battery model and EKF SOC estimator"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

建议仓库名：

```text
bms-soc-ekf-estimator
```

建议后续提交：

```text
feat: add HPPC parameter identification
feat: port EKF estimator to embedded C
 test: add SOC boundary and convergence tests
 docs: add real battery data interface guide
```

## 8. 可继续扩展的方向

1. 温度相关 OCV-SOC 和 RC 参数表
2. 容量衰减与 SOH 联合估计
3. 电流传感器零偏扩维估计
4. 自适应 EKF、UKF、双 EKF 对比
5. SOP 最大充放电功率预测
6. 主动/被动均衡与过压、过温保护逻辑
7. Simulink 自动代码生成与 MCU/HIL 验证

## 9. 免责声明

本项目用于算法学习和作品集展示，不可直接用于量产 BMS。真实车辆或储能系统必须完成传感器诊断、功能安全、异常工况覆盖、标定、HIL、台架和实车验证。

## License

MIT
