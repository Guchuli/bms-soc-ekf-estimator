%% Second-order RC battery model + EKF SOC estimation
% Run Python `python run_demo.py` once before this script so that demo data
% and identified_parameters.json exist.

clear; clc; close all;
thisFile = mfilename('fullpath');
projectRoot = fileparts(fileparts(thisFile));
dataDir = fullfile(projectRoot, 'data');
resultsDir = fullfile(projectRoot, 'results');

ocvTable = readtable(fullfile(dataDir, 'ocv_soc.csv'));
dyn = readtable(fullfile(dataDir, 'dynamic_cycle.csv'));
parameterFile = fullfile(resultsDir, 'identified_parameters.json');
if ~isfile(parameterFile)
    error('Run "python run_demo.py" first to generate identified_parameters.json.');
end
p = jsondecode(fileread(parameterFile));

socGrid = ocvTable.soc;
ocvGrid = ocvTable.ocv;
time = dyn.time_s;
current = dyn.current_a;
voltage = dyn.voltage_v;
dt = median(diff(time));

x = [0.68; 0; 0];
P = diag([0.15^2, 0.05^2, 0.05^2]);
Q = diag([1e-8, 2e-6, 2e-6]);
R = 0.008^2;

n = height(dyn);
socHat = zeros(n,1);
voltageHat = zeros(n,1);
innovation = zeros(n,1);

for k = 1:n
    soc = min(max(x(1), 0), 1);
    ocv = interp1(socGrid, ocvGrid, soc, 'pchip');
    epsSoc = 1e-5;
    ocvPlus = interp1(socGrid, ocvGrid, min(soc+epsSoc,1), 'pchip');
    ocvMinus = interp1(socGrid, ocvGrid, max(soc-epsSoc,0), 'pchip');
    dOcv = max((ocvPlus-ocvMinus)/(2*epsSoc), 1e-5);

    voltageHat(k) = ocv - p.r0_ohm*current(k) - x(2) - x(3);
    H = [dOcv, -1, -1];
    innovation(k) = voltage(k) - voltageHat(k);
    S = H*P*H' + R;
    K = P*H'/S;
    x = x + K*innovation(k);
    x(1) = min(max(x(1),0),1);
    A = eye(3) - K*H;
    P = A*P*A' + K*R*K';
    P = 0.5*(P+P');
    socHat(k) = x(1);

    a1 = exp(-dt/(p.r1_ohm*p.c1_f));
    a2 = exp(-dt/(p.r2_ohm*p.c2_f));
    x(1) = min(max(x(1) - p.coulombic_efficiency*current(k)*dt/(3600*p.capacity_ah),0),1);
    x(2) = a1*x(2) + p.r1_ohm*(1-a1)*current(k);
    x(3) = a2*x(3) + p.r2_ohm*(1-a2)*current(k);
    F = diag([1,a1,a2]);
    P = F*P*F' + Q;
end

figure('Name','SOC estimation');
if any(strcmp(dyn.Properties.VariableNames, 'true_soc'))
    plot(time/60, 100*dyn.true_soc, 'LineWidth', 1.2); hold on;
end
plot(time/60, 100*socHat, '--', 'LineWidth', 1.2);
grid on; xlabel('Time (min)'); ylabel('SOC (%)');
title('Second-order RC + EKF SOC estimation');
legend('Reference SOC','EKF SOC','Location','best');

if any(strcmp(dyn.Properties.VariableNames, 'true_soc'))
    errorPct = 100*(socHat-dyn.true_soc);
    rmsePct = sqrt(mean(errorPct.^2));
    maePct = mean(abs(errorPct));
    fprintf('MATLAB EKF RMSE: %.3f %%SOC\n', rmsePct);
    fprintf('MATLAB EKF MAE : %.3f %%SOC\n', maePct);
    figure('Name','SOC error');
    plot(time/60, errorPct, 'LineWidth', 1.2); hold on;
    yline(3,'--'); yline(-3,'--');
    grid on; xlabel('Time (min)'); ylabel('Error (%SOC)');
    title('SOC estimation error');
end

figure('Name','Voltage reconstruction');
plot(time/60, voltage, 'LineWidth', 1.0); hold on;
plot(time/60, voltageHat, 'LineWidth', 1.0);
grid on; xlabel('Time (min)'); ylabel('Voltage (V)');
title('Terminal-voltage reconstruction');
legend('Measured','EKF predicted','Location','best');
