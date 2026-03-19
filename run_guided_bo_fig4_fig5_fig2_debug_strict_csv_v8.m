function run_guided_bo_fig4_fig5_strict_singlefile
% =========================================================================
% Fig.2 严格流程 + fitrgp兼容 + 终端详细日志 + 不写CSV
% -------------------------------------------------------------------------
% 关键点（严格按你要求）：
% 1) D_real 只存真实样本 (theta, J_real)
% 2) DT激活后在 D_tilde 上做 nEI 次虚拟循环，J_tilde 用 G_tilde 计算
% 3) 虚拟循环结束从新增虚拟点中选 theta_plus = argmin(J_tilde)
% 4) Remove All {(theta~,J~) from D}：虚拟点不写入 D_real（天然删除）
% 5) 真实循环中 J_real 用 G_real 计算
% 6) eta1 使用科学计数法日志输出，不会显示成0.0000误导
%
% 说明：
% - 该版优先使用 fitrgp（兼容降级），仅在 fitrgp失败时兜底极简GP
% - 输出为终端详细日志，不生成CSV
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

% 归一化分母
cfg.norm_zeta = 0.125;
cfg.norm_Ts   = 0.650;
cfg.norm_Tr   = 0.180;
cfg.norm_ITAE = 0.450;

% 可行域
cfg.lb = [0.11, 0.87];
cfg.ub = [1.10, 2.08];

% 真实系统 G
tau1 = 4.145; tau2 = 4.199; L_gain = 9.544; l_delay = 0.002;
cfg.G_real = tf(L_gain,[1 tau1 tau2],'InputDelay',l_delay);

% 虚拟系统 G_tilde（辨识后模型）
cfg.G_dt = tf(9.40,[1 4.10 4.25],'InputDelay',0.002);

% 运行参数
cfg.N_batches = 30;   % 最终可设100
cfg.nmax = 50;
cfg.N0 = 1;
cfg.nEI = 3;
cfg.NG  = 3;

eta1_list = [1e-6 1 2 3 4 5 6 7 8 9 10 20];
eta2 = 0.09;
eta3 = 0.2;

theta_nom = [0.85, 1.07];
phi_nom_target = 1.49;
phi_gt_target  = 1.05;

% fitrgp/GP参数
gp.ell = 0.8;       % 兜底极简GP用
gp.sf2 = 1.0;
gp.sn2 = 0.01^2;
gp.maxTrain = 120;
gp.Ncand = 200;
cfg.gp = gp;

% 日志控制
cfg.log.verbose = true;
cfg.log.only_first_batch = true;      % 只打印每个eta1的第一个batch
cfg.log.only_first_two_eta = true;    % 只打印eta1前两个，防止刷屏
cfg.log.show_virtual_each_point = true;
cfg.log.show_real_each_point = true;

%% ===================== 1) Ground truth =====================
fprintf('Step 1/7: ground truth dense grid...\n');
[Kp_star, Ki_star, J_star] = dense_grid_ground_truth(cfg, 45);
fprintf('theta*=[%.4f, %.4f], J*=%.6f\n', Kp_star, Ki_star, J_star);

J_nom = eval_cost_J23(theta_nom, cfg.G_real, cfg, false);
fprintf('J_nom=%.6f, auto phi_nom=%.4f\n', J_nom, J_nom/J_star);

cfg.rmse_dt = estimate_dt_rmse_once_normalized(cfg, cfg.G_dt);
fprintf('DT normalized RMSE=%.6f, eta2=%.4f\n', cfg.rmse_dt, eta2);

%% ===================== 2) BO baseline =====================
fprintf('Step 2/7: BO baseline...\n');
bo_to_nom_all = cfg.nmax*ones(cfg.N_batches,1);
bo_to_gt_all  = cfg.nmax*ones(cfg.N_batches,1);
bo_phi_end = zeros(cfg.N_batches,1);

for b = 1:cfg.N_batches
    out_b = run_plain_bo_one_batch(cfg, J_star);
    ph = out_b.phi_best_hist;

    i_nom = find(ph <= phi_nom_target,1,'first'); if ~isempty(i_nom), bo_to_nom_all(b)=i_nom; end
    i_gt  = find(ph <= phi_gt_target,1,'first');  if ~isempty(i_gt),  bo_to_gt_all(b)=i_gt; end
    bo_phi_end(b) = ph(end);
end

bo_to_nom = mean(bo_to_nom_all);
bo_to_gt  = mean(bo_to_gt_all);
fprintf('BO baseline: toNom=%.2f, toGT=%.2f, phi_end=%.4f\n', bo_to_nom, bo_to_gt, mean(bo_phi_end));

%% ===================== 3) Figure4 =====================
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
        doPrint = cfg.log.verbose && ...
                  (~cfg.log.only_first_batch || b==1) && ...
                  (~cfg.log.only_first_two_eta || i<=2);

        out = run_guided_bo_one_batch_strict_fig2(cfg, J_star, eta1, eta2, eta3, doPrint, i, b);

        ph = out.phi_best_hist;
        i_nom = find(ph <= phi_nom_target,1,'first'); if ~isempty(i_nom), exp_nom_all(b)=i_nom; end
        i_gt  = find(ph <= phi_gt_target,1,'first');  if ~isempty(i_gt),  exp_gt_all(b)=i_gt; end

        phi_end_all(b) = ph(end);
        dt_cnt_all(b)  = out.dt_evals;
    end

    guided_to_nom(i) = mean(exp_nom_all);
    guided_to_gt(i)  = mean(exp_gt_all);
    phi_end_mean(i)  = mean(phi_end_all);
    dt_act_mean(i)   = mean(dt_cnt_all);

    fprintf('eta1=%-10.4e | toNom=%.2f toGT=%.2f DT=%.2f phi_end=%.4f\n', ...
        eta1, guided_to_nom(i), guided_to_gt(i), dt_act_mean(i), phi_end_mean(i));
end

%% ===================== 4) Figure5 =====================
fprintf('Step 4/7: Figure5 data...\n');
phi_guided = zeros(cfg.nmax, cfg.N_batches);
phi_bo     = zeros(cfg.nmax, cfg.N_batches);

for b = 1:cfg.N_batches
    out_g = run_guided_bo_one_batch_strict_fig2(cfg, J_star, 3, eta2, eta3, false, 0, b);
    out_b = run_plain_bo_one_batch(cfg, J_star);
    phi_guided(:,b) = out_g.phi_best_hist(:);
    phi_bo(:,b)     = out_b.phi_best_hist(:);
end

Qg = quantile(phi_guided', [0.05 0.25 0.50 0.75 0.95])';
Qb = quantile(phi_bo',     [0.05 0.25 0.50 0.75 0.95])';

%% ===================== 5) Plot =====================
fprintf('Step 5/7: plotting...\n');
figure('Color','w','Position',[80 40 980 720]);
tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

nexttile; hold on; box on; grid on;
x = 1:numel(eta1_list);
idx2 = find(eta1_list==2,1,'first'); idx8 = find(eta1_list==8,1,'first');
if ~isempty(idx2) && ~isempty(idx8)
    patch([idx2-0.5 idx8+0.5 idx8+0.5 idx2-0.5], [0 0 cfg.nmax+5 cfg.nmax+5], ...
        [0.85 1.00 0.85], 'FaceAlpha',0.30,'EdgeColor','none','HandleVisibility','off');
end

plot(x, guided_to_nom, '-o','LineWidth',1.6,'DisplayName','Guided BO, Nominal');
plot(x, guided_to_gt,  '-s','LineWidth',1.6,'DisplayName','Guided BO, Ground truth');
yline(bo_to_nom,'--','LineWidth',1.5,'DisplayName','BO, Nominal');
yline(bo_to_gt,'--','LineWidth',1.5,'DisplayName','BO, Ground truth');
set(gca,'XTick',x,'XTickLabel',string(eta1_list));
xlabel('\eta_1'); ylabel('Experiment'); ylim([0 50]); title('(a)'); legend('Location','best');

nexttile; hold on; box on; grid on;
yyaxis left
plot(x, phi_end_mean, '-s','LineWidth',1.6,'DisplayName','Optimality ratio');
ylabel('Optimality ratio');
yyaxis right
plot(x, dt_act_mean, '-o','LineWidth',1.6,'DisplayName','DT activation');
set(gca,'YScale','log'); ylabel('DT activation');
set(gca,'XTick',x,'XTickLabel',string(eta1_list));
xlabel('\eta_1'); title('(b)');

figure('Color','w','Position',[100 60 980 540]); hold on; box on; grid on;
xx = (1:cfg.nmax)';
fill([xx;flipud(xx)], [Qg(:,1);flipud(Qg(:,5))], [0.74 0.62 0.90], 'FaceAlpha',0.20,'EdgeColor','none');
fill([xx;flipud(xx)], [Qg(:,2);flipud(Qg(:,4))], [0.62 0.50 0.86], 'FaceAlpha',0.35,'EdgeColor','none');
plot(xx, Qg(:,3), 'Color',[0.45 0.28 0.75], 'LineWidth',2.2, 'DisplayName','Guided BO');

fill([xx;flipud(xx)], [Qb(:,1);flipud(Qb(:,5))], [0.98 0.78 0.65], 'FaceAlpha',0.20,'EdgeColor','none');
fill([xx;flipud(xx)], [Qb(:,2);flipud(Qb(:,4))], [0.95 0.56 0.36], 'FaceAlpha',0.35,'EdgeColor','none');
plot(xx, Qb(:,3), 'Color',[0.86 0.33 0.09], 'LineWidth',2.2, 'DisplayName','BO');

yline(phi_nom_target,'k--','Nominal(\phi=1.49)','LineWidth',1.2,'LabelHorizontalAlignment','left');
xlabel('Experiment'); ylabel('Optimality ratio');
title('Figure 5 style');
legend('Location','northeast');

%% ===================== 6) Summary =====================
fprintf('Step 6/7: summary\n');
mask = eta1_list>=2 & eta1_list<=8;
fprintf('eta1 in [2,8], avg DT activations = %.3f\n', mean(dt_act_mean(mask)));

fprintf('Step 7/7: done.\n');
fprintf(['[If still far from paper] 主因通常是：\n' ...
         '1) 真实对象/噪声与论文不一致；2) DT辨识误差分布与论文不一致；\n' ...
         '3) 即便用fitrgp，不同MATLAB版本/超参优化路径也会改变不确定度尺度。\n']);
end

%% ========================================================================
function out = run_guided_bo_one_batch_strict_fig2(cfg, J_star, eta1, eta2, eta3, doPrint, etaIdx, batchIdx)
% Fig.2严格流程 + 终端详细日志

% D_real 初始化（仅真实样本）
X_real = lhs_sample(cfg.N0, cfg.lb, cfg.ub);
Y_real = zeros(cfg.N0,1);
for i = 1:cfg.N0
    Y_real(i) = eval_cost_J23(X_real(i,:), cfg.G_real, cfg, true);
end

phi_best_hist = zeros(cfg.nmax,1);
J_best_hist   = zeros(cfg.nmax,1);
bestJ = min(Y_real);

real_count = 0;
dt_evals = 0;
round_id = 0;

while real_count < cfg.nmax
    round_id = round_id + 1;

    dt_on = false;
    max_sd = NaN;

    % DT Activation Condition: (rmse gate) AND (uncertainty gate)
    if cfg.rmse_dt < eta2
        [~, max_sd] = propose_by_gp_ei(X_real, Y_real, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp);
        if 2*max_sd > eta1
            dt_on = true;
            if doPrint
                fprintf('[Debug][etaIdx=%d batch=%d round=%d] DT_ON=1: 2*sd=%.4e > eta1=%.4e\n', ...
                    etaIdx, batchIdx, round_id, 2*max_sd, eta1);
            end
        else
            if doPrint
                fprintf('[Debug][etaIdx=%d batch=%d round=%d] DT_ON=0 (uncertainty gate): 2*sd=%.4e <= eta1=%.4e\n', ...
                    etaIdx, batchIdx, round_id, 2*max_sd, eta1);
            end
        end
    else
        if doPrint
            fprintf('[Debug][etaIdx=%d batch=%d round=%d] DT_ON=0 (rmse gate): rmse=%.4e >= eta2=%.4e\n', ...
                etaIdx, batchIdx, round_id, cfg.rmse_dt, eta2);
        end
    end

    theta_plus = [];
    D_before = size(X_real,1);

    if dt_on
        % -------- Virtual loop on D_tilde --------
        X_tilde = X_real; 
        Y_tilde = Y_real; % 复制D_real；后续只在临时空间操作

        if doPrint
            fprintf('    [Virtual Start] |D_real|=%d, nEI=%d\n', D_before, cfg.nEI);
        end

        for vi = 1:cfg.nEI
            [theta_v, ~] = propose_by_gp_ei(X_tilde, Y_tilde, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp);

            % 关键：虚拟代价 J_tilde 必须来自 G_tilde（辨识模型）
            J_tilde = eval_cost_J23(theta_v, cfg.G_dt, cfg, true);

            X_tilde = [X_tilde; theta_v];
            Y_tilde = [Y_tilde; J_tilde];

            if doPrint && cfg.log.show_virtual_each_point
                fprintf('      [Virtual %d/%d] theta_v=[%.4f, %.4f], J_tilde=%.6f (from G_tilde)\n', ...
                    vi, cfg.nEI, theta_v(1), theta_v(2), J_tilde);
            end
        end

        % 关键：theta_plus 从"本轮虚拟新增点"中选最优
        X_new = X_tilde(D_before+1:end,:);
        Y_new = Y_tilde(D_before+1:end,:);
        [~, id_best] = min(Y_new);
        theta_plus = X_new(id_best,:);

        if doPrint
            fprintf('    [Virtual Select] theta_plus=[%.4f, %.4f], best J_tilde=%.6f\n', ...
                theta_plus(1), theta_plus(2), Y_new(id_best));
        end

        % 关键：Remove All {(theta~,J~)} from D
        % 实现方式：虚拟点从未写入 X_real/Y_real，故 D_real 大小不变
        if doPrint
            fprintf('    [Remove All] |D| before=%d, after=%d\n', D_before, size(X_real,1));
        end

        dt_evals = dt_evals + cfg.nEI;
    end

    % -------- Real loop (NG points on real plant) --------
    for j = 1:cfg.NG
        if real_count >= cfg.nmax, break; end

        if j==1 && ~isempty(theta_plus)
            theta_real = theta_plus;
            src = 'theta_plus';
        else
            [theta_real, ~] = propose_by_gp_ei(X_real, Y_real, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp);
            src = 'BO-proposed';
        end

        % 关键：真实代价 J_real 来自 G_real
        J_real = eval_cost_J23(theta_real, cfg.G_real, cfg, true);

        if doPrint && cfg.log.show_real_each_point
            fprintf('      [Real %d/%d][%s] theta_real=[%.4f, %.4f], J_real=%.6f (from G_real)\n', ...
                j, cfg.NG, src, theta_real(1), theta_real(2), J_real);
        end

        X_real = [X_real; theta_real];
        Y_real = [Y_real; J_real];

        real_count = real_count + 1;
        bestJ = min(bestJ, J_real);
        J_best_hist(real_count) = bestJ;
        phi_best_hist(real_count) = bestJ / J_star;
    end

    % optional stop
    if real_count > 8
        recent = phi_best_hist(real_count-7:real_count);
        if max(recent)-min(recent) < eta3*1e-2
            phi_best_hist(real_count+1:end) = phi_best_hist(real_count);
            J_best_hist(real_count+1:end)   = J_best_hist(real_count);
            break;
        end
    end
end

if real_count < cfg.nmax
    phi_best_hist(real_count+1:end) = phi_best_hist(real_count);
    J_best_hist(real_count+1:end)   = J_best_hist(real_count);
end

out.phi_best_hist = phi_best_hist;
out.J_best_hist   = J_best_hist;
out.dt_evals      = dt_evals;
end

%% ========================================================================
function out = run_plain_bo_one_batch(cfg, J_star)
X = lhs_sample(cfg.N0, cfg.lb, cfg.ub);
Y = zeros(cfg.N0,1);
for i = 1:cfg.N0
    Y(i) = eval_cost_J23(X(i,:), cfg.G_real, cfg, true);
end

phi_best_hist = zeros(cfg.nmax,1);
J_best_hist   = zeros(cfg.nmax,1);
bestJ = min(Y);

for k = 1:cfg.nmax
    [xnew, ~] = propose_by_gp_ei(X, Y, cfg.lb, cfg.ub, cfg.gp.Ncand, cfg.gp);
    ynew = eval_cost_J23(xnew, cfg.G_real, cfg, true);

    X = [X; xnew];
    Y = [Y; ynew];

    bestJ = min(bestJ, ynew);
    J_best_hist(k) = bestJ;
    phi_best_hist(k) = bestJ / J_star;
end

out.phi_best_hist = phi_best_hist;
out.J_best_hist   = J_best_hist;
end

%% ========================================================================
function [xbest, max_sd] = propose_by_gp_ei(X, Y, lb, ub, Ncand, gp)
% 优先fitrgp（兼容降级），失败兜底极简GP

C = lhs_sample(Ncand, lb, ub);

mask = isfinite(Y);
Xf = X(mask,:);
Yf = Y(mask);

N = size(Xf,1);
if N < 2
    xbest = C(randi(size(C,1)),:);
    max_sd = inf;
    return;
end

Yf = min(Yf, 50.0);

if N > gp.maxTrain
    idx = randperm(N, gp.maxTrain);
    Xf = Xf(idx,:);
    Yf = Yf(idx,:);
end

[mu, sd, ok] = predict_by_fitrgp_compat(Xf, Yf, C);

if ~ok
    [mu, sd] = predict_by_simple_gp(Xf, Yf, C, gp);
end

max_sd = max(sd);

fbest = min(Yf);
z = (fbest - mu)./max(sd,1e-12);
EI = (fbest - mu).*normcdf(z) + sd.*normpdf(z);

[~,id] = max(EI);
xbest = C(id,:);
end

function [mu, sd, ok] = predict_by_fitrgp_compat(Xtr, Ytr, Xte)
ok = false; mu = []; sd = [];
sigma0 = max(1e-4, 0.01*std(Ytr));

% 尝试1：ARD SE
try
    mdl = fitrgp(Xtr, Ytr, ...
        'KernelFunction','ardsquaredexponential', ...
        'Standardize', true, ...
        'Sigma', sigma0, ...
        'FitMethod','exact', ...
        'PredictMethod','exact');
    [mu, sd] = predict(mdl, Xte);
    sd = max(sd, 1e-12);
    ok = true;
    return;
catch
end

% 尝试2：SE
try
    mdl = fitrgp(Xtr, Ytr, ...
        'KernelFunction','squaredexponential', ...
        'Standardize', true, ...
        'Sigma', sigma0, ...
        'FitMethod','exact', ...
        'PredictMethod','exact');
    [mu, sd] = predict(mdl, Xte);
    sd = max(sd, 1e-12);
    ok = true;
    return;
catch
end

% 尝试3：最简默认
try
    mdl = fitrgp(Xtr, Ytr, 'Standardize', true);
    [mu, sd] = predict(mdl, Xte);
    sd = max(sd, 1e-12);
    ok = true;
catch
    ok = false;
end
end

function [mu, sd] = predict_by_simple_gp(Xf, Yf, C, gp)
mx = mean(Xf,1); sx = std(Xf,0,1)+1e-9;
my = mean(Yf);   sy = std(Yf)+1e-9;

Xn = (Xf-mx)./sx; Yn=(Yf-my)./sy; Cn=(C-mx)./sx;
N = size(Xn,1);

Dxx = pdist2(Xn,Xn).^2;
K = gp.sf2*exp(-0.5*Dxx/gp.ell^2) + gp.sn2*eye(N);

L = chol(K,'lower');
alpha = L'\(L\Yn);

Dcx = pdist2(Cn,Xn).^2;
Ks = gp.sf2*exp(-0.5*Dcx/gp.ell^2);

mu_n = Ks*alpha;
v = L\Ks';
var_n = max(gp.sf2 - sum(v.^2,1)', 1e-12);

mu = mu_n*sy + my;
sd = sqrt(var_n)*sy;
sd = max(sd,1e-12);
end

%% ========================================================================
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
J = w(1)*(zetaN / cfg.norm_zeta) + w(2)*(TsN / cfg.norm_Ts) + ...
    w(3)*(TrN / cfg.norm_Tr) + w(4)*(eITAEN / cfg.norm_ITAE);
end

function [zetaN, TsN, TrN, eITAEN] = metrics_20_21_22_normalized(y, t, r1, r2, cfg)
dr = r2 - r1;

ymax = max(y);
Mp = ymax - r2;
zeta_percent = 100 * max(0, Mp/dr);

band = 0.02 * dr;
idx = find(abs(y-r2) > band, 1, 'last');
if isempty(idx), Ts = 0; else, Ts = t(idx); end

y10 = r1 + 0.1*dr;
y60 = r1 + 0.6*dr;
i10 = find(y >= y10, 1, 'first');
i60 = find(y >= y60, 1, 'first');
if isempty(i10) || isempty(i60), Tr = cfg.T; else, Tr = t(i60) - t(i10); end

e = (y - r2) / cfg.dr;
eITAE = (1/cfg.T) * trapz(t, t .* abs(e));

zetaN = zeta_percent/100;
TsN = Ts;
TrN = Tr;
eITAEN = eITAE;
end

function rmse = estimate_dt_rmse_once_normalized(cfg, Gdt)
theta_ref = [0.85, 1.07];
y_real = simulate_closed_loop(theta_ref, cfg.G_real, cfg);
y_dt   = simulate_closed_loop(theta_ref, Gdt, cfg);

if any(~isfinite(y_real)) || any(~isfinite(y_dt))
    rmse = inf;
else
    rmse = sqrt(mean(((y_real - y_dt)/cfg.dr).^2));
end
end

function y = simulate_closed_loop(theta, Gp, cfg)
Kp = theta(1); Ki = theta(2);

[num, den] = tfdata(Gp, 'v');
if isempty(num) || isempty(den) || numel(den) < 3
    y = nan(size(cfg.t)); return;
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

function X = lhs_sample(n,lb,ub)
d=numel(lb); X=zeros(n,d);
for k=1:d
    p=randperm(n)';
    X(:,k)=(p-rand(n,1))/n;
end
X=lb + X.*(ub-lb);
end
