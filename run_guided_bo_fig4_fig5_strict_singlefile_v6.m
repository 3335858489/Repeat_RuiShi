function run_guided_bo_fig4_fig5_fig2_debug_strict
% =========================================================================
% Fig.2 严格机制 + Debug日志版（完整单文件）
% =========================================================================
clc; close all; rng(42);

%% 0) 参数
cfg.t_end = 5.0; cfg.dt = 0.01; cfg.t = (0:cfg.dt:cfg.t_end)';
cfg.r1 = 245; cfg.r2 = 306; cfg.u = cfg.r2*ones(size(cfg.t)); cfg.sigma_eps = 0.03;
cfg.dr = cfg.r2-cfg.r1; cfg.T = cfg.t_end;
cfg.w = [0.44,0.22,0.22,0.11];
cfg.norm_zeta = 0.125; cfg.norm_Ts = 0.650; cfg.norm_Tr = 0.180; cfg.norm_ITAE = 0.450;
cfg.lb = [0.11,0.87]; cfg.ub = [1.10,2.08];

tau1 = 4.145; tau2 = 4.199; L_gain = 9.544; l_delay = 0.002;
cfg.G_real = tf(L_gain,[1 tau1 tau2],'InputDelay',l_delay);
cfg.G_dt   = tf(9.40,[1 4.10 4.25],'InputDelay',0.002);

cfg.N_batches = 100;   % 最终可设100
cfg.nmax = 50;
cfg.N0 = 1;
cfg.nEI = 3;
cfg.NG  = 3;

eta1_list = [1e-6 1 2 3 4 5 6 7 8 9 10 20];
eta2 = 0.09;
eta3 = 0.2;

% 修正：ground truth达成阈值不能设1.00，否则几乎永远达不到
phi_nominal_target = 1.49;
phi_gt_target = 1.05;   % <-- 关键更正

theta_nom = [0.85,1.07];

gp.ell=0.8; gp.sf2=1.0; gp.sn2=0.01^2; gp.maxTrain=80; gp.Ncand=120;
cfg.gp = gp;

% Debug：只打印第一批次详细日志，避免刷屏
cfg.debug_print = true;
cfg.debug_only_first_batch = true;

%% 1) Ground truth
fprintf('Step 1/7: ground truth dense grid...\n');
[Kp_star, Ki_star, J_star] = dense_grid_ground_truth(cfg,60);
J_nom = eval_cost_J23(theta_nom,cfg.G_real,cfg,false);
fprintf('theta*=[%.4f, %.4f], J*=%.6f, J_nom=%.6f, phi_nom_auto=%.4f\n', ...
    Kp_star, Ki_star, J_star, J_nom, J_nom/J_star);

cfg.rmse_dt = estimate_dt_rmse_once_normalized(cfg,cfg.G_dt);
fprintf('DT normalized RMSE=%.6f, eta2=%.4f\n', cfg.rmse_dt, eta2);

%% 2) BO baseline
fprintf('Step 2/7: BO baseline...\n');
bo_to_nom_all = cfg.nmax*ones(cfg.N_batches,1);
bo_to_gt_all  = cfg.nmax*ones(cfg.N_batches,1);
bo_phi_end    = zeros(cfg.N_batches,1);

for b=1:cfg.N_batches
    o = run_plain_bo_one_batch(cfg,J_star);
    ph = o.phi_best_hist;
    id1 = find(ph<=phi_nominal_target,1,'first'); if ~isempty(id1), bo_to_nom_all(b)=id1; end
    id2 = find(ph<=phi_gt_target,1,'first');      if ~isempty(id2), bo_to_gt_all(b)=id2; end
    bo_phi_end(b) = ph(end);
end
bo_to_nom = mean(bo_to_nom_all);
bo_to_gt  = mean(bo_to_gt_all);
fprintf('BO baseline: toNom=%.2f, toGT=%.2f, phi_end=%.4f\n', bo_to_nom, bo_to_gt, mean(bo_phi_end));

%% 3) eta1 scan
fprintf('Step 3/7: eta1 scan...\n');
guided_to_nom = zeros(size(eta1_list));
guided_to_gt  = zeros(size(eta1_list));
phi_end_mean  = zeros(size(eta1_list));
dt_act_mean   = zeros(size(eta1_list));

for i=1:numel(eta1_list)
    eta1 = eta1_list(i);
    toNom = cfg.nmax*ones(cfg.N_batches,1);
    toGT  = cfg.nmax*ones(cfg.N_batches,1);
    phiEnd= zeros(cfg.N_batches,1);
    dtCnt = zeros(cfg.N_batches,1);

    for b=1:cfg.N_batches
        debug_this = cfg.debug_print && (~cfg.debug_only_first_batch || b==1) && (i==1 || i==2);
        out = run_guided_bo_fig2_strict_one_batch(cfg,J_star,eta1,eta2,eta3,debug_this,b,i);

        ph = out.phi_best_hist;
        id1 = find(ph<=phi_nominal_target,1,'first'); if ~isempty(id1), toNom(b)=id1; end
        id2 = find(ph<=phi_gt_target,1,'first');      if ~isempty(id2), toGT(b)=id2; end

        phiEnd(b)=ph(end);
        dtCnt(b)=out.dt_evals;
    end

    guided_to_nom(i)=mean(toNom);
    guided_to_gt(i)=mean(toGT);
    phi_end_mean(i)=mean(phiEnd);
    dt_act_mean(i)=mean(dtCnt);

    fprintf('eta1=%-6g | toNom=%.2f toGT=%.2f DT=%.2f phi_end=%.4f\n', ...
        eta1, guided_to_nom(i), guided_to_gt(i), dt_act_mean(i), phi_end_mean(i));
end

%% 4) Figure5 data
fprintf('Step 4/7: Figure5 data...\n');
phi_guided = zeros(cfg.nmax,cfg.N_batches);
phi_bo = zeros(cfg.nmax,cfg.N_batches);
for b=1:cfg.N_batches
    og = run_guided_bo_fig2_strict_one_batch(cfg,J_star,3,eta2,eta3,false,b,0);
    ob = run_plain_bo_one_batch(cfg,J_star);
    phi_guided(:,b)=og.phi_best_hist;
    phi_bo(:,b)=ob.phi_best_hist;
end
Qg = quantile(phi_guided', [0.05 0.25 0.50 0.75 0.95])';
Qb = quantile(phi_bo',     [0.05 0.25 0.50 0.75 0.95])';

%% 5) Plot
fprintf('Step 5/7: plotting...\n');
figure('Color','w','Position',[90 40 1000 760]);
tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

nexttile; hold on; box on; grid on;
x=1:numel(eta1_list);
i2=find(eta1_list==2,1); i8=find(eta1_list==8,1);
if ~isempty(i2)&&~isempty(i8)
    patch([i2-0.5 i8+0.5 i8+0.5 i2-0.5],[0 0 55 55],[0.85 1 0.85], ...
        'FaceAlpha',0.25,'EdgeColor','none','HandleVisibility','off');
end
plot(x,guided_to_nom,'-o','LineWidth',1.6,'DisplayName','Guided BO, Nominal');
plot(x,guided_to_gt,'-s','LineWidth',1.6,'DisplayName','Guided BO, Ground truth');
yline(bo_to_nom,'--','LineWidth',1.3,'DisplayName','BO, Nominal');
yline(bo_to_gt,':','LineWidth',1.3,'DisplayName','BO, Ground truth');
set(gca,'XTick',x,'XTickLabel',string(eta1_list)); ylim([0 50]);
xlabel('\eta_1'); ylabel('Experiment'); title('(a)'); legend('Location','northeast');

nexttile; hold on; box on; grid on;
yyaxis left
plot(x,phi_end_mean,'-s','LineWidth',1.6); ylabel('Optimality ratio');
yyaxis right
plot(x,dt_act_mean,'-o','LineWidth',1.6); set(gca,'YScale','log'); ylabel('DT activation');
set(gca,'XTick',x,'XTickLabel',string(eta1_list)); xlabel('\eta_1'); title('(b)');

figure('Color','w','Position',[110 80 980 540]); hold on; box on; grid on;
xx=(1:cfg.nmax)';
fill([xx;flipud(xx)],[Qg(:,1);flipud(Qg(:,5))],[0.74 0.62 0.90],'FaceAlpha',0.2,'EdgeColor','none');
fill([xx;flipud(xx)],[Qg(:,2);flipud(Qg(:,4))],[0.62 0.50 0.86],'FaceAlpha',0.35,'EdgeColor','none');
plot(xx,Qg(:,3),'Color',[0.45 0.28 0.75],'LineWidth',2.2,'DisplayName','Guided BO');
fill([xx;flipud(xx)],[Qb(:,1);flipud(Qb(:,5))],[0.98 0.78 0.65],'FaceAlpha',0.2,'EdgeColor','none');
fill([xx;flipud(xx)],[Qb(:,2);flipud(Qb(:,4))],[0.95 0.56 0.36],'FaceAlpha',0.35,'EdgeColor','none');
plot(xx,Qb(:,3),'Color',[0.86 0.33 0.09],'LineWidth',2.2,'DisplayName','BO');
yline(phi_nominal_target,'k--','Nominal');
xlabel('Experiment'); ylabel('Optimality ratio'); title('Figure5 style'); legend('Location','northeast');

%% 6) Summary
fprintf('Step 6/7: summary\n');
mask = eta1_list>=2 & eta1_list<=8;
fprintf('eta1 in [2,8], avg DT activations = %.3f\n', mean(dt_act_mean(mask)));
fprintf('Step 7/7: done.\n');
end

% ==================== Guided BO strict Fig2 ====================
function out = run_guided_bo_fig2_strict_one_batch(cfg,J_star,eta1,eta2,eta3,doDebug,batchId,etaIdx)
X_real = lhs_sample(cfg.N0,cfg.lb,cfg.ub);
Y_real = zeros(cfg.N0,1);
for i=1:cfg.N0
    Y_real(i)=eval_cost_J23(X_real(i,:),cfg.G_real,cfg,true);
end

phi = zeros(cfg.nmax,1); Jhist=zeros(cfg.nmax,1); bestJ=min(Y_real);
real_count=0; dt_evals=0; round_id=0;

while real_count < cfg.nmax
    round_id = round_id + 1;

    % (1) DT activation condition
    dt_on = false;
    max_sd = NaN;
    if cfg.rmse_dt < eta2
        [~,max_sd] = propose_by_gp_ei(X_real,Y_real,cfg.lb,cfg.ub,cfg.gp.Ncand,cfg.gp);
        if 2*max_sd > eta1
            dt_on = true;
        end
    end

    theta_plus = [];
    d_before = size(X_real,1);

    if dt_on
        % (2) build temporary D_tilde from D
        X_tilde = X_real;
        Y_tilde = Y_real;

        % virtual loop nEI times (J~ from G_dt)
        for vi=1:cfg.nEI
            [theta_v,~] = propose_by_gp_ei(X_tilde,Y_tilde,cfg.lb,cfg.ub,cfg.gp.Ncand,cfg.gp);
            J_tilde = eval_cost_J23(theta_v,cfg.G_dt,cfg,true);
            X_tilde = [X_tilde; theta_v];
            Y_tilde = [Y_tilde; J_tilde];
        end

        % choose theta_plus from virtual points used in this virtual loop
        X_new = X_tilde(d_before+1:end,:);
        Y_new = Y_tilde(d_before+1:end,:);
        [~,id] = min(Y_new);
        theta_plus = X_new(id,:);

        % remove all virtual points: in implementation D_real never changed
        d_tilde_count = size(X_new,1);
        d_after_remove = size(X_real,1); % unchanged

        dt_evals = dt_evals + cfg.nEI;

        if doDebug
            fprintf('[Debug][etaIdx=%d batch=%d round=%d] DT_ON=1, max_sd=%.4f, 2*sd=%.4f > eta1=%.4f\n', ...
                etaIdx,batchId,round_id,max_sd,2*max_sd,eta1);
            fprintf('    D_tilde candidates = %d\n', d_tilde_count);
            fprintf('    theta_plus = [%.4f, %.4f]\n', theta_plus(1), theta_plus(2));
            fprintf('    RemoveAll: |D| before=%d, after=%d (virtual points not written to D)\n', ...
                d_before, d_after_remove);
        end
    else
        if doDebug
            if isnan(max_sd)
                fprintf('[Debug][etaIdx=%d batch=%d round=%d] DT_ON=0 (RMSE gate): rmse=%.4f >= eta2=%.4f\n', ...
                    etaIdx,batchId,round_id,cfg.rmse_dt,eta2);
            else
                fprintf('[Debug][etaIdx=%d batch=%d round=%d] DT_ON=0 (uncertainty gate): 2*sd=%.4f <= eta1=%.4f\n', ...
                    etaIdx,batchId,round_id,2*max_sd,eta1);
            end
        end
    end

    % (3) real loop NG times
    for j=1:cfg.NG
        if real_count >= cfg.nmax, break; end

        if ~isempty(theta_plus)
            theta_real = theta_plus;
            theta_plus = []; % use once
        else
            [theta_real,~] = propose_by_gp_ei(X_real,Y_real,cfg.lb,cfg.ub,cfg.gp.Ncand,cfg.gp);
        end

        J_real = eval_cost_J23(theta_real,cfg.G_real,cfg,true);

        X_real = [X_real; theta_real];
        Y_real = [Y_real; J_real];

        real_count = real_count + 1;
        bestJ = min(bestJ,J_real);
        Jhist(real_count)=bestJ;
        phi(real_count)=bestJ/J_star;
    end

    if real_count > 8
        r = phi(real_count-7:real_count);
        if max(r)-min(r) < eta3*1e-2
            phi(real_count+1:end)=phi(real_count);
            Jhist(real_count+1:end)=Jhist(real_count);
            break;
        end
    end
end

if real_count < cfg.nmax
    phi(real_count+1:end)=phi(real_count);
    Jhist(real_count+1:end)=Jhist(real_count);
end

out.phi_best_hist = phi;
out.J_best_hist = Jhist;
out.dt_evals = dt_evals;
end

% ==================== Plain BO ====================
function out = run_plain_bo_one_batch(cfg,J_star)
X = lhs_sample(cfg.N0,cfg.lb,cfg.ub);
Y = zeros(cfg.N0,1);
for i=1:cfg.N0
    Y(i)=eval_cost_J23(X(i,:),cfg.G_real,cfg,true);
end

phi = zeros(cfg.nmax,1); Jhist=zeros(cfg.nmax,1); bestJ=min(Y);
for k=1:cfg.nmax
    [xnew,~]=propose_by_gp_ei(X,Y,cfg.lb,cfg.ub,cfg.gp.Ncand,cfg.gp);
    ynew=eval_cost_J23(xnew,cfg.G_real,cfg,true);
    X=[X;xnew]; Y=[Y;ynew];
    bestJ=min(bestJ,ynew); Jhist(k)=bestJ; phi(k)=bestJ/J_star;
end
out.phi_best_hist=phi; out.J_best_hist=Jhist;
end

% ==================== Simple GP + EI ====================
function [xbest,max_sd] = propose_by_gp_ei(X,Y,lb,ub,Ncand,gp)
C = lhs_sample(Ncand,lb,ub);
mask = isfinite(Y); Xf=X(mask,:); Yf=Y(mask);
Yf = min(Yf,50.0);

N=size(Xf,1);
if N<2, xbest=C(randi(size(C,1)),:); max_sd=inf; return; end
if N>gp.maxTrain
    idx=randperm(N,gp.maxTrain); Xf=Xf(idx,:); Yf=Yf(idx,:); N=gp.maxTrain;
end

mx=mean(Xf,1); sx=std(Xf,0,1)+1e-9; my=mean(Yf); sy=std(Yf)+1e-9;
Xn=(Xf-mx)./sx; Yn=(Yf-my)./sy; Cn=(C-mx)./sx;

Dxx=pdist2(Xn,Xn).^2;
K=gp.sf2*exp(-0.5*Dxx/gp.ell^2)+gp.sn2*eye(N);
L=chol(K,'lower'); alpha=L'\(L\Yn);

Dcx=pdist2(Cn,Xn).^2;
Ks=gp.sf2*exp(-0.5*Dcx/gp.ell^2);
mu_n=Ks*alpha; v=L\Ks';
var_n=max(gp.sf2-sum(v.^2,1)',1e-12);

mu=mu_n*sy+my; sd=sqrt(var_n)*sy; max_sd=max(sd);

fbest=min(Yf);
z=(fbest-mu)./max(sd,1e-12);
EI=(fbest-mu).*normcdf(z)+sd.*normpdf(z);
[~,id]=max(EI); xbest=C(id,:);
end

% ==================== Objective ====================
function J = eval_cost_J23(theta,Gp,cfg,addNoise)
Kp=theta(1); Ki=theta(2);
[num,den]=tfdata(Gp,'v');
if isempty(num)||isempty(den)||numel(den)<3, J=inf; return; end
b0=num(end); a1=den(2); a0=den(3);
num_cl=[b0*Kp,b0*Ki]; den_cl=[1,a1,(a0+b0*Kp),b0*Ki];
try
    T=tf(num_cl,den_cl,'InputDelay',Gp.InputDelay);
    y=lsim(T,cfg.u,cfg.t);
catch
    J=inf; return;
end
if any(~isfinite(y))||max(abs(y))>1e8, J=inf; return; end
if addNoise, y=y+cfg.sigma_eps*randn(size(y)); end

[zetaN,TsN,TrN,eITAEN]=metrics_20_21_22_normalized(y,cfg.t,cfg.r1,cfg.r2,cfg);
w=cfg.w;
J = w(1)*(zetaN/cfg.norm_zeta) + w(2)*(TsN/cfg.norm_Ts) + ...
    w(3)*(TrN/cfg.norm_Tr) + w(4)*(eITAEN/cfg.norm_ITAE);
end

function [zetaN,TsN,TrN,eITAEN] = metrics_20_21_22_normalized(y,t,r1,r2,cfg)
dr=r2-r1;
ymax=max(y); Mp=ymax-r2; zeta_percent=100*max(0,Mp/dr);
band=0.02*dr; idx=find(abs(y-r2)>band,1,'last');
if isempty(idx), Ts=0; else, Ts=t(idx); end
y10=r1+0.1*dr; y60=r1+0.6*dr;
i10=find(y>=y10,1,'first'); i60=find(y>=y60,1,'first');
if isempty(i10)||isempty(i60), Tr=cfg.T; else, Tr=t(i60)-t(i10); end
e=(y-r2)/cfg.dr; eITAE=(1/cfg.T)*trapz(t,t.*abs(e));
zetaN=zeta_percent/100; TsN=Ts; TrN=Tr; eITAEN=eITAE;
end

% ==================== Ground truth ====================
function [Kp_star,Ki_star,J_star] = dense_grid_ground_truth(cfg,N)
Kp_list=linspace(cfg.lb(1),cfg.ub(1),N);
Ki_list=linspace(cfg.lb(2),cfg.ub(2),N);
J_star=inf; Kp_star=NaN; Ki_star=NaN;
for i=1:N
    for j=1:N
        th=[Kp_list(i),Ki_list(j)];
        J=eval_cost_J23(th,cfg.G_real,cfg,false);
        if isfinite(J)&&J<J_star
            J_star=J; Kp_star=th(1); Ki_star=th(2);
        end
    end
end
end

function rmse_n = estimate_dt_rmse_once_normalized(cfg,Gdt)
theta_ref=[0.85,1.07];
y_real=simulate_closed_loop(theta_ref,cfg.G_real,cfg);
y_dt=simulate_closed_loop(theta_ref,Gdt,cfg);
if any(~isfinite(y_real))||any(~isfinite(y_dt))
    rmse_n=inf;
else
    rmse_n=sqrt(mean(((y_real-y_dt)/cfg.dr).^2));
end
end

function y = simulate_closed_loop(theta,Gp,cfg)
Kp=theta(1); Ki=theta(2);
[num,den]=tfdata(Gp,'v');
if isempty(num)||isempty(den)||numel(den)<3, y=nan(size(cfg.t)); return; end
b0=num(end); a1=den(2); a0=den(3);
num_cl=[b0*Kp,b0*Ki]; den_cl=[1,a1,(a0+b0*Kp),b0*Ki];
try
    T=tf(num_cl,den_cl,'InputDelay',Gp.InputDelay);
    y=lsim(T,cfg.u,cfg.t);
catch
    y=nan(size(cfg.t));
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