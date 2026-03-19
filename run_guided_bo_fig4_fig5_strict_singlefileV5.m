function run_guided_bo_fig4_fig5_strict_singlefile
% =========================================================================
% 极简GP稳定版（完整单文件，可直接运行）
% -------------------------------------------------------------------------
% 特点：
% 1) 不使用 fitrgp，彻底避免版本兼容问题
% 2) 使用固定超参数极简GP + EI
% 3) 保留 Guided BO / BO、Figure4/5、表格输出流程
% 4) 归一化与式(23)权重按你的当前设定
% =========================================================================

clc; close all; rng(42);

%% ===================== 0) 参数 =====================
cfg.t_end = 5.0;
cfg.dt = 0.01;
cfg.t = (0:cfg.dt:cfg.t_end)';

cfg.r1 = 245;
cfg.r2 = 306;
cfg.u = cfg.r2 * ones(size(cfg.t));
cfg.sigma_eps = 0.03;

cfg.dr = cfg.r2 - cfg.r1;
cfg.T  = cfg.t_end;

% 式(23)权重
cfg.w = [0.44, 0.22, 0.22, 0.11];

% 指标归一化分母（你当前版本）
cfg.norm_zeta = 0.125;
cfg.norm_Ts   = 0.650;
cfg.norm_Tr   = 0.180;
cfg.norm_ITAE = 0.450;

% 可行域 Eq.(16)
cfg.lb = [0.11, 0.87];
cfg.ub = [1.10, 2.08];

% 植物（Table I）
tau1 = 4.145; tau2 = 4.199; L_gain = 9.544; l_delay = 0.002;
cfg.G_real = tf(L_gain,[1 tau1 tau2],'InputDelay',l_delay);

% DT 模型
cfg.G_dt_high = tf(9.40,[1 4.10 4.25],'InputDelay',0.002);
cfg.G_dt_low  = tf(8.20,[1 3.20 3.60],'InputDelay',0.000);

% Monte Carlo 设置
cfg.N_batches = 100;  % 最终论文复现实验可改100
cfg.nmax = 50;
cfg.N0 = 1;
cfg.nEI = 3;

% eta 扫描
eta1_list = [1e-6 1 2 3 4 5 6 7 8 9 10 20];

% 12b DT保真门限
eta2_high = 1.2;
eta2_low  = 18;

eta3 = 0.2;
NG_fig4 = 3;
theta_nom = [0.85, 1.07];
NG_list = [1 3 5 7];

% 极简GP固定超参数
gp.ell = 0.8;
gp.sf2 = 1.0;
gp.sn2 = 0.01^2;
gp.maxTrain = 80;
gp.Ncand = 120;
cfg.gp = gp;

%% ===================== 1) Ground truth =====================
fprintf('Step 1/7: ground truth dense grid...\n');
[Kp_star, Ki_star, J_star] = dense_grid_ground_truth(cfg, 45);
theta_star = [Kp_star, Ki_star];
fprintf('theta*=[%.4f, %.4f], J*=%.6f\n', theta_star(1), theta_star(2), J_star);

J_nom = eval_cost_J23(theta_nom, cfg.G_real, cfg, false);
phi_nom = J_nom / J_star;
fprintf('J_nom=%.6f, Nominal phi=%.4f\n', J_nom, phi_nom);

cfg.rmse_dt_high = estimate_dt_rmse_once(cfg, cfg.G_dt_high);
cfg.rmse_dt_low  = estimate_dt_rmse_once(cfg, cfg.G_dt_low);
fprintf('DT RMSE: high=%.4f, low=%.4f\n', cfg.rmse_dt_high, cfg.rmse_dt_low);

%% ===================== 2) BO baseline =====================
fprintf('Step 2/7: BO baseline (nominal/ground-truth)...\n');
bo_to_nom_all = cfg.nmax*ones(cfg.N_batches,1);
bo_to_gt_all  = cfg.nmax*ones(cfg.N_batches,1);
bo_Jend = zeros(cfg.N_batches,1);

for b = 1:cfg.N_batches
    out_b = run_plain_bo_one_batch(cfg, J_star);

    ph = out_b.phi_best_hist;
    i_nom = find(ph <= phi_nom,1,'first'); if ~isempty(i_nom), bo_to_nom_all(b)=i_nom; end
    i_gt  = find(ph <= 1.05,1,'first');    if ~isempty(i_gt),  bo_to_gt_all(b)=i_gt;  end

    bo_Jend(b) = out_b.J_best_hist(end);
end

bo_to_nom = mean(bo_to_nom_all);
bo_to_gt  = mean(bo_to_gt_all);

fprintf('BO: mean(J_end)=%.6f, mean(phi_end)=%.6f\n', mean(bo_Jend), mean(bo_Jend)/J_star);

%% ===================== 3) Figure4 数据 =====================
fprintf('Step 3/7: Figure4 curves...\n');
guided_to_nom = zeros(size(eta1_list));
guided_to_gt  = zeros(size(eta1_list));
phi_end_mean  = zeros(size(eta1_list));
dt_act_mean   = zeros(size(eta1_list));

for i = 1:numel(eta1_list)
    eta1 = eta1_list(i);

    exp_nom_all = cfg.nmax*ones(cfg.N_batches,1);
    exp_gt_all  = cfg.nmax*ones(cfg.N_batches,1);
    phi_end_all = zeros(cfg.N_batches,1);
    dt_cnt_all  = zeros(cfg.N_batches,1);

    for b = 1:cfg.N_batches
        out = run_guided_bo_one_batch(cfg, J_star, eta1, eta2_high, eta3, NG_fig4, "high");
        ph = out.phi_best_hist;

        i_nom = find(ph <= phi_nom,1,'first'); if ~isempty(i_nom), exp_nom_all(b)=i_nom; end
        i_gt  = find(ph <= 1.05,1,'first');    if ~isempty(i_gt),  exp_gt_all(b)=i_gt;  end

        phi_end_all(b) = ph(end);
        dt_cnt_all(b)  = out.dt_evals;
    end

    guided_to_nom(i) = mean(exp_nom_all);
    guided_to_gt(i)  = mean(exp_gt_all);
    phi_end_mean(i)  = mean(phi_end_all);
    dt_act_mean(i)   = mean(dt_cnt_all);

    fprintf('  eta1=%-6g done. avg DT evals=%.2f\n', eta1, dt_act_mean(i));
end

%% ===================== 4) Figure5 数据 =====================
fprintf('Step 4/7: Figure5 data...\n');
phi_guided = zeros(cfg.nmax, cfg.N_batches);
phi_bo     = zeros(cfg.nmax, cfg.N_batches);

for b = 1:cfg.N_batches
    out_g = run_guided_bo_one_batch(cfg, J_star, 3, eta2_high, eta3, 3, "high");
    out_b = run_plain_bo_one_batch(cfg, J_star);
    phi_guided(:,b) = out_g.phi_best_hist(:);
    phi_bo(:,b)     = out_b.phi_best_hist(:);
end

Qg = quantile(phi_guided', [0.05 0.25 0.50 0.75 0.95])';
Qb = quantile(phi_bo',     [0.05 0.25 0.50 0.75 0.95])';

%% ===================== 5) 表格 =====================
fprintf('Step 5/7: table-like summary...\n');
table_rows = [];
for NG = NG_list
    phi_end_bo = zeros(cfg.N_batches,1);
    phi_end_high = zeros(cfg.N_batches,1);
    phi_end_low = zeros(cfg.N_batches,1);
    dt_high = zeros(cfg.N_batches,1);
    dt_low = zeros(cfg.N_batches,1);

    for b = 1:cfg.N_batches
        oB = run_plain_bo_one_batch(cfg, J_star);
        oH = run_guided_bo_one_batch(cfg, J_star, 3, eta2_high, eta3, NG, "high");
        oL = run_guided_bo_one_batch(cfg, J_star, 3, eta2_low,  eta3, NG, "low");

        phi_end_bo(b)   = oB.phi_best_hist(end);
        phi_end_high(b) = oH.phi_best_hist(end);
        phi_end_low(b)  = oL.phi_best_hist(end);
        dt_high(b) = oH.dt_evals;
        dt_low(b)  = oL.dt_evals;
    end

    table_rows = [table_rows; NG, mean(phi_end_bo), mean(phi_end_high), mean(phi_end_low), mean(dt_high), mean(dt_low)];
end

%% ===================== 6) 绘图 =====================
fprintf('Step 6/7: plotting...\n');

figure('Color','w','Position',[80 40 980 720]);
tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

nexttile; hold on; box on; grid on;
x = 1:numel(eta1_list);

idx2 = find(eta1_list==2,1,'first');
idx8 = find(eta1_list==8,1,'first');
if ~isempty(idx2) && ~isempty(idx8)
    patch([idx2-0.5 idx8+0.5 idx8+0.5 idx2-0.5], [0 0 cfg.nmax+5 cfg.nmax+5], ...
        [0.85 1.00 0.85], 'FaceAlpha',0.30,'EdgeColor','none','HandleVisibility','off');
end

plot(x, guided_to_nom, '-o','LineWidth',1.6,'Color',[0.6 0.4 0.1],'DisplayName','Guided BO, Nominal');
plot(x, guided_to_gt,  '-s','LineWidth',1.6,'Color',[0.6 0.2 0.8],'DisplayName','Guided BO, Ground truth');
yline(bo_to_nom,'--','Color',[0.7 0.6 0.4],'LineWidth',1.5,'DisplayName','BO, Nominal');
yline(bo_to_gt, '--','Color',[0.8 0.6 0.9],'LineWidth',1.5,'DisplayName','BO, Ground truth');

set(gca,'XTick',x,'XTickLabel',string(eta1_list));
xlabel('\eta_1'); ylabel('Experiment');
ylim([0 50]);
title('(a)');
legend('Location','best');

nexttile; hold on; box on; grid on;
yyaxis left
plot(x, phi_end_mean, '-s','LineWidth',1.6,'Color',[0.15 0.45 0.9], 'DisplayName','Optimality ratio');
ylabel('Optimality ratio');
yyaxis right
plot(x, dt_act_mean, '-o','LineWidth',1.6,'Color',[0.95 0.1 0.9], 'DisplayName','DT activation');
ylabel('DT activation'); set(gca, 'YScale', 'log');
set(gca,'XTick',x,'XTickLabel',string(eta1_list));
xlabel('\eta_1');
title('(b)');

figure('Color','w','Position',[100 60 980 540]); hold on; box on; grid on;
xx = (1:cfg.nmax)';

fill([xx;flipud(xx)], [Qg(:,1);flipud(Qg(:,5))], [0.74 0.62 0.90], 'FaceAlpha',0.20,'EdgeColor','none','HandleVisibility','off');
fill([xx;flipud(xx)], [Qg(:,2);flipud(Qg(:,4))], [0.62 0.50 0.86], 'FaceAlpha',0.35,'EdgeColor','none','HandleVisibility','off');
plot(xx, Qg(:,3), 'Color',[0.45 0.28 0.75], 'LineWidth',2.2, 'DisplayName','Guided BO');

fill([xx;flipud(xx)], [Qb(:,1);flipud(Qb(:,5))], [0.98 0.78 0.65], 'FaceAlpha',0.20,'EdgeColor','none','HandleVisibility','off');
fill([xx;flipud(xx)], [Qb(:,2);flipud(Qb(:,4))], [0.95 0.56 0.36], 'FaceAlpha',0.35,'EdgeColor','none','HandleVisibility','off');
plot(xx, Qb(:,3), 'Color',[0.86 0.33 0.09], 'LineWidth',2.2, 'DisplayName','BO');

yline(phi_nom,'k--','Nominal','LineWidth',1.2,'LabelHorizontalAlignment','left');
xlabel('Experiment'); ylabel('Optimality ratio');
title('Figure 5 style convergence');
legend('Location','northeast');

%% ===================== 7) 输出 =====================
fprintf('Step 7/7: summary\n');
fprintf('列含义: [NG, BO_phi_end, GuidedHigh_phi_end, GuidedLow_phi_end, DTact_high, DTact_low]\n');
disp(table_rows);
mask_eta = eta1_list>=2 & eta1_list<=8;
fprintf('eta1∈[2,8] 平均DT评估次数 = %.3f\n', mean(dt_act_mean(mask_eta)));

end

%% ========================================================================
function out = run_plain_bo_one_batch(cfg, J_star)
X = lhs_sample(cfg.N0, cfg.lb, cfg.ub);
Y = zeros(cfg.N0,1);
for i = 1:cfg.N0
    Y(i) = eval_cost_J23(X(i,:), cfg.G_real, cfg, true);
end

phi_best_hist = zeros(cfg.nmax,1);
J_best_hist = zeros(cfg.nmax,1);
bestJ = min(Y);

for k = 1:cfg.nmax
    [xnew, ~] = propose_by_gp_ei(X, Y, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp, false);
    ynew = eval_cost_J23(xnew, cfg.G_real, cfg, true);
    X = [X; xnew]; Y = [Y; ynew];

    bestJ = min(bestJ, ynew);
    J_best_hist(k) = bestJ;
    phi_best_hist(k) = bestJ / J_star;
end

out.phi_best_hist = phi_best_hist;
out.J_best_hist = J_best_hist;
end

function out = run_guided_bo_one_batch(cfg, J_star, eta1, eta2, eta3, NG, dt_mode)
if dt_mode=="high"
    e_rmse = cfg.rmse_dt_high; Gdt = cfg.G_dt_high;
else
    e_rmse = cfg.rmse_dt_low;  Gdt = cfg.G_dt_low;
end

X = lhs_sample(cfg.N0, cfg.lb, cfg.ub);
Y = zeros(cfg.N0,1);
for i = 1:cfg.N0
    Y(i) = eval_cost_J23(X(i,:), cfg.G_real, cfg, true);
end

phi_best_hist = zeros(cfg.nmax,1);
J_best_hist = zeros(cfg.nmax,1);
bestJ = min(Y);

dt_evals = 0;
real_count = 0;

while real_count < cfg.nmax
    dt_on = true;

    % (12b) DT 保真门限
    if e_rmse >= eta2
        dt_on = false;
    end

    % (12a) 不确定性门限（原尺度）
    [~, max_sd] = propose_by_gp_ei(X, Y, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp, false);
    if 2*max_sd <= eta1
        dt_on = false;
    end

    % DT 段
    if dt_on
        dt_evals = dt_evals + cfg.nEI;
        for i = 1:cfg.nEI
            [xnew, ~] = propose_by_gp_ei(X, Y, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp, false);
            ydt = eval_cost_J23(xnew, Gdt, cfg, true);
            X = [X; xnew]; Y = [Y; ydt];
        end
    end

    % 真实段
    for j = 1:NG
        if real_count >= cfg.nmax, break; end
        [xnew, ~] = propose_by_gp_ei(X, Y, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp, false);
        yreal = eval_cost_J23(xnew, cfg.G_real, cfg, true);
        X = [X; xnew]; Y = [Y; yreal];

        real_count = real_count + 1;
        bestJ = min(bestJ, yreal);
        J_best_hist(real_count) = bestJ;
        phi_best_hist(real_count) = bestJ / J_star;
    end

    % 可选早停
    if real_count > 8
        recent = phi_best_hist(real_count-7:real_count);
        if max(recent)-min(recent) < eta3*1e-2
            phi_best_hist(real_count+1:end) = phi_best_hist(real_count);
            J_best_hist(real_count+1:end) = J_best_hist(real_count);
            break;
        end
    end
end

if real_count < cfg.nmax
    phi_best_hist(real_count+1:end) = phi_best_hist(real_count);
    J_best_hist(real_count+1:end) = J_best_hist(real_count);
end

out.phi_best_hist = phi_best_hist;
out.J_best_hist = J_best_hist;
out.dt_evals = dt_evals;
end

function [xbest, max_sd] = propose_by_gp_ei(X, Y, lb, ub, Ncand, gp, ~)
% 极简GP + EI（最小化）
C = lhs_sample(Ncand, lb, ub);

mask = isfinite(Y);
Xf = X(mask,:);
Yf = Y(mask);

% 防极端值导致方差爆炸
Yf = min(Yf, 50.0);

N = size(Xf,1);
if N < 2
    xbest = C(randi(size(C,1)),:);
    max_sd = inf;
    return;
end

if N > gp.maxTrain
    idx = randperm(N, gp.maxTrain);
    Xf = Xf(idx,:);
    Yf = Yf(idx,:);
    N = gp.maxTrain;
end

% 标准化
mx = mean(Xf,1); sx = std(Xf,0,1) + 1e-9;
my = mean(Yf);   sy = std(Yf) + 1e-9;

Xn = (Xf - mx)./sx;
Yn = (Yf - my)./sy;
Cn = (C  - mx)./sx;

% RBF核
Dxx = pdist2(Xn,Xn).^2;
K = gp.sf2 * exp(-0.5 * Dxx / gp.ell^2) + gp.sn2 * eye(N);

L = chol(K,'lower');
alpha = L'\(L\Yn);

Dcx = pdist2(Cn,Xn).^2;
Ks  = gp.sf2 * exp(-0.5 * Dcx / gp.ell^2);

mu_n = Ks * alpha;
v = L \ Ks';
var_n = max(gp.sf2 - sum(v.^2,1)', 1e-12);

mu = mu_n*sy + my;
sd = sqrt(var_n)*sy;
max_sd = max(sd);

% EI
fbest = min(Yf);
z = (fbest - mu) ./ max(sd,1e-12);
EI = (fbest - mu).*normcdf(z) + sd.*normpdf(z);

[~,id] = max(EI);
xbest = C(id,:);
end

function [Kp_star, Ki_star, J_star] = dense_grid_ground_truth(cfg, N)
Kp_list = linspace(cfg.lb(1), cfg.ub(1), N);
Ki_list = linspace(cfg.lb(2), cfg.ub(2), N);

J_star = inf; Kp_star = NaN; Ki_star = NaN;
for i = 1:N
    for j = 1:N
        th = [Kp_list(i), Ki_list(j)];
        J = eval_cost_J23(th, cfg.G_real, cfg, false);
        if isfinite(J) && J < J_star
            J_star = J; Kp_star = th(1); Ki_star = th(2);
        end
    end
end
end

function J = eval_cost_J23(theta, Gp, cfg, addNoise)
Kp = theta(1); Ki = theta(2);

[num, den] = tfdata(Gp, 'v');
if isempty(num) || isempty(den) || numel(den) < 3
    J = inf; return;
end

b0 = num(end); a1 = den(2); a0 = den(3);
num_cl = [b0*Kp, b0*Ki];
den_cl = [1, a1, (a0 + b0*Kp), b0*Ki];

try
    T = tf(num_cl, den_cl, 'InputDelay', Gp.InputDelay);
    y = lsim(T, cfg.u, cfg.t);
catch
    J = inf; return;
end

if any(~isfinite(y)) || max(abs(y)) > 1e8
    J = inf; return;
end

if addNoise
    y = y + cfg.sigma_eps * randn(size(y));
end

[zetaN, TsN, TrN, eITAEN] = metrics_20_21_22_normalized(y, cfg.t, cfg.r1, cfg.r2, cfg);
w = cfg.w;
J = w(1)*(zetaN / cfg.norm_zeta) + ...
    w(2)*(TsN / cfg.norm_Ts)   + ...
    w(3)*(TrN / cfg.norm_Tr)   + ...
    w(4)*(eITAEN / cfg.norm_ITAE);
end

function [zetaN, TsN, TrN, eITAEN] = metrics_20_21_22_normalized(y, t, r1, r2, cfg)
dr = r2 - r1;

% 超调
ymax = max(y);
Mp = ymax - r2;
zeta_percent = 100 * max(0, Mp/dr);

% 收敛时间 Ts (2%带宽)
band = 0.02 * dr;
idx = find(abs(y-r2) > band, 1, 'last');
if isempty(idx), Ts = 0; else, Ts = t(idx); end

% 上升时间 Tr (10%->60%)
y10 = r1 + 0.1*dr;
y60 = r1 + 0.6*dr;
i10 = find(y >= y10, 1, 'first');
i60 = find(y >= y60, 1, 'first');
if isempty(i10) || isempty(i60), Tr = cfg.T; else, Tr = t(i60) - t(i10); end

% ITAE
e = (y - r2) / cfg.dr;
eITAE = (1/cfg.T) * trapz(t, t .* abs(e));

zetaN = zeta_percent/100;
TsN = Ts;
TrN = Tr;
eITAEN = eITAE;
end

function rmse = estimate_dt_rmse_once(cfg, Gdt)
theta_ref = [0.85, 1.07];
y_real = simulate_closed_loop(theta_ref, cfg.G_real, cfg);
y_dt   = simulate_closed_loop(theta_ref, Gdt, cfg);
if any(~isfinite(y_real)) || any(~isfinite(y_dt))
    rmse = inf;
else
    rmse = sqrt(mean((y_real - y_dt).^2));
end
end

function y = simulate_closed_loop(theta, Gp, cfg)
Kp = theta(1); Ki = theta(2);

[num, den] = tfdata(Gp, 'v');
if isempty(num) || isempty(den) || numel(den) < 3
    y = nan(size(cfg.t));
    return;
end

b0 = num(end); a1 = den(2); a0 = den(3);
num_cl = [b0*Kp, b0*Ki];
den_cl = [1, a1, (a0 + b0*Kp), b0*Ki];

try
    T = tf(num_cl, den_cl, 'InputDelay', Gp.InputDelay);
    y = lsim(T, cfg.u, cfg.t);
catch
    y = nan(size(cfg.t));
end
end

function X = lhs_sample(n, lb, ub)
% Latin Hypercube Sampling in [lb, ub]
d = numel(lb);
X = zeros(n,d);

for k = 1:d
    p = randperm(n)';
    X(:,k) = (p - rand(n,1)) / n;
end

X = lb + X .* (ub - lb);
end