import numpy as np
import networkx as nx
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import seaborn as sns
from copy import deepcopy

# --- 1. 基本設定 ---
N_nodes = 150
N_layers = 5
N_total = N_nodes * N_layers
simulation_days = 200

# 感度分析の解像度 (手元でのテスト用。本番は 20~50 等に設定)
grid_size = 10

params_base = {
    # 全レイヤーで感染が広がりやすい厳しいシナリオ(⑤)をベースラインとする
    'betas': np.array([0.8, 0.8, 0.8, 0.8, 0.8]),
    'beta_Ds': np.array([0.1, 0.2, 0.5, 0.05, 0.0]),
    'omega': 0.4,
    'sigma': 1/7,
    'gamma': 1/12,
    'mu': 0.3,
    'delta': 1/2,
    'p_inter': 0.0005,
    'theta': 0.3,
    'nu': 0.05,
    'epsilon': 0.3,
    'sigma_1': 0.3,
    'sigma_2': 0.5,
    'alpha': 0.6,
    'eta': 0.6,
    'delta_p': 0.05,
    'c_v': 0.2,
    'kappa': 0.5,
    'rho': 0.1
}

# --- 2. ネットワーク構築 (ループ外で1度だけ実行) ---
def generate_multiplex_matrices(n, layers, p_inter):
    np.random.seed(42)
    networks = [nx.barabasi_albert_graph(n, 3) for _ in range(layers)]
    A_list = [nx.to_numpy_array(g) for g in networks]

    A_supra = np.block([[A_list[i] if i == j else np.zeros((n, n)) for j in range(layers)] for i in range(layers)])
    F_weighted = np.block([[A_list[i] * params_base['beta_Ds'][i] if i == j else np.zeros((n, n)) for j in range(layers)] for i in range(layers)])
    A_weighted = np.block([[A_list[i] * params_base['betas'][i] if i == j else np.zeros((n, n)) for j in range(layers)] for i in range(layers)])

    C = np.zeros((n * layers, n * layers))
    for l in range(layers):
        for m in range(layers):
            if l != m:
                mask = np.random.rand(n, n) < p_inter
                C[l*n:(l+1)*n, m*n:(m+1)*n] = mask.astype(float)

    G_matrix = A_supra + C
    return A_supra, A_weighted, F_weighted, C, G_matrix

A_supra, A_weighted, F_weighted, C_matrix, G_matrix = generate_multiplex_matrices(N_nodes, N_layers, params_base['p_inter'])

# --- 3. SVEIRDPX ODEモデル ---
def model(y, t, A_w, F_w, C, A_base, G_mat, p):
    y_reshaped = y.reshape((8, N_total))
    S, V, E, I, R, D, P, X = y_reshaped

    deg_base = np.sum(A_base + C, axis=1)
    deg_base[deg_base == 0] = 1
    deg_G = np.sum(G_mat, axis=1)
    deg_G[deg_G == 0] = 1

    L = p['sigma_1'] * I + p['sigma_2'] * (np.dot(G_mat, P) / deg_G)

    dP = (p['alpha'] * I + p['eta'] * L) * (1 - P) - p['delta_p'] * P
    dX = X * (1 - X) * (-p['c_v'] + p['kappa'] * P) - p['rho'] * X * (1 - P)

    base_lambda = (np.dot(A_w, I) + np.dot(F_w, D) + p['omega'] * np.dot(C, I + D)) / deg_base
    lambda_i = (1.0 - p['theta'] * X) * base_lambda

    dS = -lambda_i * S - p['nu'] * X * S
    dV = p['nu'] * X * S - p['epsilon'] * lambda_i * V
    dE = lambda_i * S + p['epsilon'] * lambda_i * V - p['sigma'] * E
    dI = p['sigma'] * E - (p['gamma'] + p['mu']) * I
    dR = p['gamma'] * I + p['delta'] * D
    dD = p['mu'] * I - p['delta'] * D

    return np.concatenate([dS, dV, dE, dI, dR, dD, dP, dX])

# --- 4. 感度分析用の実行関数 ---
def run_sensitivity_sweep(param_x_name, param_x_vals, param_y_name, param_y_vals):
    results = np.zeros((len(param_y_vals), len(param_x_vals)))
    t = np.linspace(0, simulation_days, simulation_days)

    y0 = np.zeros((8, N_total))
    y0[0, :] = 1.0
    y0[0, :5] -= 0.01
    y0[3, :5] = 0.01
    y0[6, :] = 0.01
    y0[7, :] = 0.01
    y0_flat = y0.flatten()

    for i, y_val in enumerate(param_y_vals):
        for j, x_val in enumerate(param_x_vals):
            p = deepcopy(params_base)
            p[param_y_name] = y_val
            p[param_x_name] = x_val

            sol = odeint(model, y0_flat, t, args=(A_weighted, F_weighted, C_matrix, A_supra, G_matrix, p))

            # 最終的な総感染者割合 (R + D) を計算
            final_R = np.sum(sol[-1, 4*N_total : 5*N_total])
            final_D = np.sum(sol[-1, 5*N_total : 6*N_total])
            total_infected_ratio = (final_R + final_D) / N_total

            results[i, j] = total_infected_ratio

    return results

# --- 5. 感度分析のシナリオ設定 ---
sweep_configs = [
    # 1. 意思決定の境界線
    {'x_name': 'kappa', 'x_label': r'Risk Reactivity ($\kappa$)', 'x_range': np.linspace(0.0, 2.0, grid_size),
     'y_name': 'c_v', 'y_label': r'Vaccine Cost ($c_v$)', 'y_range': np.linspace(0.0, 1.0, grid_size),
     'title': "1. Decision Boundary\n(Cost vs Reactivity)"},

    # 2. 情報の力 vs 現実の壁
    {'x_name': 'c_v', 'x_label': r'Vaccine Cost ($c_v$)', 'x_range': np.linspace(0.0, 1.0, grid_size),
     'y_name': 'eta', 'y_label': r'Information Sensitivity ($\eta$)', 'y_range': np.linspace(0.0, 1.0, grid_size),
     'title': "2. Information vs Cost\n(Cost vs Info Sensitivity)"},

    # 3. パンデミック疲れのシミュレーション
    {'x_name': 'rho', 'x_label': r'Behavioral Relaxation ($\rho$)', 'x_range': np.linspace(0.0, 0.5, grid_size),
     'y_name': 'delta_p', 'y_label': r'Perception Decay ($\delta_P$)', 'y_range': np.linspace(0.0, 0.5, grid_size),
     'title': "3. Pandemic Fatigue\n(Relaxation vs Forgetting)"},

    # 4. 情報源のハイブリッド効果
    {'x_name': 'sigma_2', 'x_label': r'Social Info Weight ($\sigma_2$)', 'x_range': np.linspace(0.0, 1.0, grid_size),
     'y_name': 'sigma_1', 'y_label': r'Epidemic Info Weight ($\sigma_1$)', 'y_range': np.linspace(0.0, 1.0, grid_size),
     'title': "4. Hybrid Information Source\n(Social vs Epidemic)"}
]

# --- 6. 実行と 2x2 プロット ---
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.flatten()

for idx, config in enumerate(sweep_configs):
    print(f"Running sweep {idx+1}/4: {config['title']} ...")
    heat_data = run_sensitivity_sweep(config['x_name'], config['x_range'], config['y_name'], config['y_range'])

    # 視覚的に直感的にするため、Y軸は下から上へ増加するように反転
    heat_data = np.flipud(heat_data)
    y_labels = np.round(np.flipud(config['y_range']), 2)
    x_labels = np.round(config['x_range'], 2)

    sns.heatmap(heat_data, ax=axes[idx], cmap="YlOrRd",
                xticklabels=x_labels, yticklabels=y_labels,
                cbar_kws={'label': 'Total Infected Ratio (R+D)'})

    axes[idx].set_title(config['title'], fontsize=16, fontweight='bold', pad=15)
    axes[idx].set_xlabel(config['x_label'], fontsize=14)
    axes[idx].set_ylabel(config['y_label'], fontsize=14)

    # x軸ラベルが重ならないように回転
    axes[idx].tick_params(axis='x', rotation=45)
    axes[idx].tick_params(axis='y', rotation=0)

plt.tight_layout(pad=3.0)
plt.show()
print("All simulations completed.")