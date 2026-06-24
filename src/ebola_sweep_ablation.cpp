// P/X (情報拡散・行動変容) を導入したことによる効果を、感度分析と同じ4枚のヒートマップ平面上で見るための版。
// ebola_sweep.cpp の感染力学・RK4積分・ネットワーク生成はそのまま複製し、変更していない。
// 追加した点は1つだけ: theta=nu=0 (P/Xが疫学コンパートメントへ効かない) のベースライン走行を
// グリッド全体で1回だけ計算し、sweep_ablation_baseline.txt に保存すること。
// このベースラインは行動パラメータ(kappa, c_v, eta, rho, delta_p, sigma_1, sigma_2)を振っても
// 値が変化しない(P/Xがdisease方程式から切り離されているため)ので、32x32点ごとに計算するのは無駄になる。
// 出力される sweep_abl_{1..4}.csv は ebola_sweep.cpp の sweep_{1..4}.csv と同じ「P/Xあり」の最終感染率であり、
// Python側で (baseline - sweep_abl_X) を取れば「P/X導入による感染率の低減効果」をヒートマップ化できる。
#include <bits/stdc++.h>
#include <random>
#include <ostream>

using namespace std;

const int N_nodes = 200;
const int N_layers = 5;
const int N_total = N_nodes * N_layers;
const int sim_days = 200;
const double dt = 0.1;
const int steps = sim_days / dt;
const int grid_size = 32;

// パラメータ構造体
struct Params {
    double beta_H, beta_M, beta_F, beta_C, beta_T;
    double beta_D_H, beta_D_M, beta_D_F, beta_D_C, beta_D_T;
    double omega, sigma, gamma, mu, delta, p_inter;
    double theta, nu, epsilon, sigma_1, sigma_2;
    double alpha, eta, delta_p, c_v, kappa, rho;
};

// 繋がっているエッジのみを保持する構造体 (高速化の要)
struct Edge {
    int to;
    double a_w, f_w, c, g;
};

// Barabasi-Albert ネットワークの簡易生成
vector<vector<int>> generate_BA(int n, int m, mt19937& gen) {
    vector<vector<int>> adj(n, vector<int>(n, 0));
    vector<int> degrees(n, 0);
    vector<int> targets;
    for(int i=0; i<m; i++) {
        for(int j=i+1; j<=m; j++) {
            adj[i][j] = 1; adj[j][i] = 1;
            degrees[i]++; degrees[j]++;
            targets.push_back(i); targets.push_back(j);
        }
    }
    uniform_real_distribution<> dis(0.0, 1.0);
    for(int i=m+1; i<n; i++) {
        int edges_added = 0;
        vector<bool> connected(n, false);
        while(edges_added < m) {
            uniform_int_distribution<> int_dis(0, targets.size()-1);
            int target = targets[int_dis(gen)];
            if(!connected[target]) {
                connected[target] = true;
                adj[i][target] = 1; adj[target][i] = 1;
                degrees[i]++; degrees[target]++;
                targets.push_back(i); targets.push_back(target);
                edges_added++;
            }
        }
    }
    return adj;
}

// 微分方程式の計算 (隣接リスト版)
void compute_derivatives(const vector<double>& y, vector<double>& dy,
                         const vector<vector<Edge>>& adj_list,
                         const vector<double>& deg_base, const vector<double>& deg_G,
                         const Params& p) {
    for (int i = 0; i < N_total; ++i) {
        double S = y[0*N_total + i];
        double V = y[1*N_total + i];
        double E = y[2*N_total + i];
        double I = y[3*N_total + i];
        double R = y[4*N_total + i];
        double D = y[5*N_total + i];
        double P = y[6*N_total + i];
        double X = y[7*N_total + i];

        double sum_AI = 0.0, sum_FD = 0.0, sum_C_ID = 0.0, sum_GP = 0.0;

        // 繋がっている相手だけをループする (大幅な計算量削減)
        for (const auto& edge : adj_list[i]) {
            double I_j = y[3*N_total + edge.to];
            double D_j = y[5*N_total + edge.to];
            double P_j = y[6*N_total + edge.to];

            sum_AI += edge.a_w * I_j;
            sum_FD += edge.f_w * D_j;
            sum_C_ID += edge.c * (I_j + D_j);
            sum_GP += edge.g * P_j;
        }

        double social_info = sum_GP / deg_G[i];
        double L = p.sigma_1 * I + p.sigma_2 * social_info;

        dy[6*N_total + i] = (p.alpha * I + p.eta * L) * (1 - P) - p.delta_p * P; // dP
        dy[7*N_total + i] = X * (1 - X) * (-p.c_v + p.kappa * P) - p.rho * X * (1 - P); // dX

        double base_lambda = (sum_AI + sum_FD + p.omega * sum_C_ID) / deg_base[i];
        double lambda_i = (1.0 - p.theta * X) * base_lambda;

        dy[0*N_total + i] = -lambda_i * S - p.nu * X * S; // dS
        dy[1*N_total + i] = p.nu * X * S - p.epsilon * lambda_i * V; // dV
        dy[2*N_total + i] = lambda_i * S + p.epsilon * lambda_i * V - p.sigma * E; // dE
        dy[3*N_total + i] = p.sigma * E - (p.gamma + p.mu) * I; // dI
        dy[4*N_total + i] = p.gamma * I + p.delta * D; // dR
        dy[5*N_total + i] = p.mu * I - p.delta * D; // dD
    }
}

// シミュレーション実行
double run_simulation(Params p, const vector<vector<Edge>>& adj_list,
                      const vector<double>& deg_base, const vector<double>& deg_G) {
    vector<double> y(8 * N_total, 0.0);
    for(int i=0; i<N_total; i++) {
        y[0*N_total + i] = 1.0;
        if(i < 5) {
            y[0*N_total + i] -= 0.01;
            y[3*N_total + i] = 0.01;
        }
        y[6*N_total + i] = 0.01;
        y[7*N_total + i] = 0.01;
    }

    vector<double> k1(8*N_total), k2(8*N_total), k3(8*N_total), k4(8*N_total), y_temp(8*N_total);

    for (int step = 0; step < steps; ++step) {
        compute_derivatives(y, k1, adj_list, deg_base, deg_G, p);
        for(int i=0; i<8*N_total; i++) y_temp[i] = y[i] + 0.5 * dt * k1[i];

        compute_derivatives(y_temp, k2, adj_list, deg_base, deg_G, p);
        for(int i=0; i<8*N_total; i++) y_temp[i] = y[i] + 0.5 * dt * k2[i];

        compute_derivatives(y_temp, k3, adj_list, deg_base, deg_G, p);
        for(int i=0; i<8*N_total; i++) y_temp[i] = y[i] + dt * k3[i];

        compute_derivatives(y_temp, k4, adj_list, deg_base, deg_G, p);

        for(int i=0; i<8*N_total; i++) {
            y[i] += (dt / 6.0) * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
        }
    }

    double final_R_D = 0.0;
    for(int i=0; i<N_total; i++) final_R_D += y[4*N_total + i] + y[5*N_total + i];
    return final_R_D / N_total;
}

int main() {
    mt19937 gen(42);
    vector<vector<double>> A_w(N_total, vector<double>(N_total, 0.0));
    vector<vector<double>> F_w(N_total, vector<double>(N_total, 0.0));
    vector<vector<double>> C(N_total, vector<double>(N_total, 0.0));
    vector<vector<double>> G(N_total, vector<double>(N_total, 0.0));

    Params base_p = {0.8, 0.8, 0.8, 0.8, 0.8, 0.1, 0.2, 0.5, 0.05, 0.0,
                     0.4, 1.0/7.0, 1.0/12.0, 0.3, 0.5, 0.0005,
                     0.3, 0.05, 0.3, 0.3, 0.5, 0.6, 0.6, 0.05, 0.2, 0.5, 0.1};

    double betas[5] = {base_p.beta_H, base_p.beta_M, base_p.beta_F, base_p.beta_C, base_p.beta_T};
    double beta_Ds[5] = {base_p.beta_D_H, base_p.beta_D_M, base_p.beta_D_F, base_p.beta_D_C, base_p.beta_D_T};

    for(int l=0; l<N_layers; l++) {
        auto adj = generate_BA(N_nodes, 3, gen);
        int offset = l * N_nodes;
        for(int i=0; i<N_nodes; i++) {
            for(int j=0; j<N_nodes; j++) {
                if(adj[i][j]) {
                    A_w[offset+i][offset+j] = betas[l];
                    F_w[offset+i][offset+j] = beta_Ds[l];
                    G[offset+i][offset+j] = 1.0;
                }
            }
        }
    }

    uniform_real_distribution<> p_dis(0.0, 1.0);
    for(int l=0; l<N_layers; l++) {
        for(int m=0; m<N_layers; m++) {
            if(l != m) {
                for(int i=0; i<N_nodes; i++) {
                    for(int j=0; j<N_nodes; j++) {
                        if(p_dis(gen) < base_p.p_inter) {
                            C[l*N_nodes+i][m*N_nodes+j] = 1.0;
                            G[l*N_nodes+i][m*N_nodes+j] = 1.0;
                        }
                    }
                }
            }
        }
    }

    vector<double> deg_base(N_total, 0.0), deg_G(N_total, 0.0);
    vector<vector<Edge>> adj_list(N_total);

    // 隣接リストと次数を一度だけ計算してメモリに保持
    for(int i=0; i<N_total; i++) {
        for(int j=0; j<N_total; j++) {
            if(A_w[i][j] > 0 || C[i][j] > 0 || G[i][j] > 0 || F_w[i][j] > 0) {
                adj_list[i].push_back({j, A_w[i][j], F_w[i][j], C[i][j], G[i][j]});
            }
            if(A_w[i][j] > 0 || C[i][j] > 0) deg_base[i] += 1.0;
            if(G[i][j] > 0) deg_G[i] += 1.0;
        }
        if(deg_base[i] == 0) deg_base[i] = 1.0;
        if(deg_G[i] == 0) deg_G[i] = 1.0;
    }

    // --- P/Xなしベースライン (theta=nu=0) ---
    // 行動パラメータ(kappa, c_v, eta, rho, delta_p, sigma_1, sigma_2)に依存しないので、
    // sweep_X_1..4.csv のグリッド点ごとに計算する必要はなく、ネットワーク1つにつき1回でよい。
    Params off_p = base_p;
    off_p.theta = 0.0;
    off_p.nu = 0.0;
    double baseline_attack_rate = run_simulation(off_p, adj_list, deg_base, deg_G);
    cout << "Baseline (without P/X feedback) attack rate: " << baseline_attack_rate << endl;
    {
        ofstream bfile("sweep_ablation_baseline.txt");
        bfile << baseline_attack_rate << endl;
    }

    struct SweepConfig { int id; string name_x; double min_x, max_x; string name_y; double min_y, max_y; };
    vector<SweepConfig> sweeps = {
        {1, "kappa", 0.0, 2.0, "c_v", 0.0, 1.0},
        {2, "c_v", 0.0, 1.0, "eta", 0.0, 1.0},
        {3, "rho", 0.0, 0.5, "delta_p", 0.0, 0.5},
        {4, "sigma_2", 0.0, 1.0, "sigma_1", 0.0, 1.0}
    };

    for(const auto& s : sweeps) {
        cout << "Running Sweep " << s.id << "..." << endl;
        vector<vector<double>> results(grid_size, vector<double>(grid_size, 0.0));

        // collapseを外し、安全な外側のループのみを並列化
        #pragma omp parallel for
        for(int i=0; i<grid_size; i++) {
            for(int j=0; j<grid_size; j++) {
                double val_y = s.min_y + i * (s.max_y - s.min_y) / (grid_size - 1);
                double val_x = s.min_x + j * (s.max_x - s.min_x) / (grid_size - 1);

                Params p = base_p;
                if(s.name_x == "kappa") p.kappa = val_x; else if(s.name_x == "c_v") p.c_v = val_x;
                else if(s.name_x == "rho") p.rho = val_x; else if(s.name_x == "sigma_2") p.sigma_2 = val_x;

                if(s.name_y == "c_v") p.c_v = val_y; else if(s.name_y == "eta") p.eta = val_y;
                else if(s.name_y == "delta_p") p.delta_p = val_y; else if(s.name_y == "sigma_1") p.sigma_1 = val_y;

                results[i][j] = run_simulation(p, adj_list, deg_base, deg_G);
            }
        }

        ofstream file("sweep_abl_" + to_string(s.id) + ".csv");
        for(int i=0; i<grid_size; i++) {
            for(int j=0; j<grid_size; j++) {
                file << results[i][j] << (j == grid_size - 1 ? "" : ",");
            }
            file << "\n";
        }
        file.close();
    }
    cout << "All simulations completed." << endl;
    return 0;
}
