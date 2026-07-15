# Simulink 扩展建议

本仓库暂不提交二进制 `.slx` 文件，以避免版本兼容问题。可按下列方式搭建：

1. `From Workspace` 导入 `current`。
2. 使用一个 MATLAB Function block 实现二阶 RC 被控对象。
3. 使用另一个 MATLAB Function block 实现 EKF。
4. 通过 `Scope` 或 `To Workspace` 输出真实 SOC、估计 SOC、电压和误差。
5. 固定步长设为数据采样周期，求解器选择离散无连续状态。

完成后可将模型保存为 `simulink/bms_soc_ekf.slx`，并在 README 中补充模型截图和自动代码生成结果。
