# encoding: utf8
import os
import math
import numpy as np
import matplotlib.pyplot as plt

def rrbf(xi, xj, theta):
    xi = np.asarray(xi, dtype=float)
    return np.exp(-0.5 * theta * (xi - xj) ** 2)

class GP:
    _plot_counter = 0   # 可視化用の通し番号
    def __init__(self, in_dim=1, M=20, sigma=0.1, alpha=1.0, beta=10.0, theta=0.1, xs=None, optimize_rff=True, base_gp=None ):
        if base_gp is not None:
            self.sigma = base_gp.sigma
            self.alpha = base_gp.alpha
            self.beta  = base_gp.beta
            self.M = base_gp.M
            self.D = base_gp.D
            self.K = base_gp.K.copy()
            self.B = base_gp.B.copy()
            return

        self.sigma = sigma
        self.alpha = alpha
        self.beta  = beta
        self.M = M
        self.D = in_dim
        self.theta = theta

        if optimize_rff and xs is not None:
            # MCMC で RBF との誤差が最小の K, B を選ぶ
            self.K, self.B = self._select_best_rff_mcmc(xs=np.asarray(xs, dtype=float), theta=theta, num_steps=1000, burn_in=200, step_sigma=0.01, temp=1.0)
        else:
            # 従来どおりランダム初期化
            self.K = np.random.randn(self.D, self.M) * self.sigma
            self.B = np.random.rand(self.M) * np.pi
        """"
        if base_gp is None:
            self.sigma = sigma
            self.alpha = alpha
            self.beta = beta

            self.M = M
            self.D = in_dim

            self.K = np.random.randn(self.D,self.M)*self.sigma
            self.B = np.random.random(self.D)*np.pi

        else:
            # base_gpが渡された場合は同じパラメータを使う
            self.sigma = base_gp.sigma
            self.alpha = base_gp.alpha
            self.beta = base_gp.beta

            self.M = base_gp.M
            self.D = base_gp.D

            self.K = base_gp.K
            self.B = base_gp.B
        """

    #ランダムフーリエ特徴へ変換
    def phi( self, xt ):
        #return np.cos(np.dot(xt,self.K)+self.B) * math.sqrt(2/self.M)
        xt = np.asarray(xt, dtype=float)
        if xt.ndim == 1:          # (N,) → (N,1) に整形
            xt = xt[:, None]
        return np.cos(np.dot(xt, self.K) + self.B) * math.sqrt(2.0 / self.M)

    def _select_best_rff_mcmc(self, xs: np.ndarray, theta: float, num_steps: int = 1000, burn_in: int = 200, step_sigma: float = 0.01, temp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        xs = np.asarray(xs, dtype=float)
        if xs.ndim == 1:
            xs_mat = xs[:, None]        # (N,1)
            xs_vec = xs                 # (N,)   ← 真カーネル用
        else:
            xs_mat = xs                 # (N,D)
            xs_vec = xs[:, 0]           # 1 列目を使う

        # --- 真値ベクトル (N,) ---
        kernel_true = np.array([rrbf(x, 0, theta) for x in xs_vec])

        scale = math.sqrt(2.0 / self.M)

        # --- 初期状態 ---
        K_cur = np.random.randn(self.D, self.M) * self.sigma
        B_cur = np.random.rand(self.M) * math.pi
        def rmse_of(K, B):
            # φ(0)
            phi0 = scale * np.cos(np.zeros(self.D).dot(K) + B)
            # φ(xs)
            phixs = scale * np.cos(xs_mat.dot(K) + B)
            approx = phixs.dot(phi0)
            return math.sqrt(np.mean((kernel_true - approx)**2))

        rmse_cur = rmse_of(K_cur, B_cur)
        K_best, B_best, rmse_best = K_cur.copy(), B_cur.copy(), rmse_cur

        # --- MCMC ループ ---
        for i in range(num_steps):
            # 提案
            K_prop = K_cur + np.random.randn(self.D, self.M) * step_sigma
            B_prop = B_cur + np.random.randn(self.M) * step_sigma
            rmse_prop = rmse_of(K_prop, B_prop)

            # 受理率
            delta = rmse_prop**2 - rmse_cur**2
            if delta < 0 or np.random.rand() < math.exp(-delta/(temp)):
                K_cur, B_cur, rmse_cur = K_prop, B_prop, rmse_prop
                # — burn-in 終了後にだけ「最良値」を更新する —
                if i >= burn_in:
                    if rmse_cur < rmse_best:
                        K_best, B_best, rmse_best = K_cur.copy(), B_cur.copy(), rmse_cur

        print(f"best RMSE = {rmse_best:.3e}")

        # --- 可視化：アンカーをデータの中央値 x_q にして k(x, x_q) を描く ---
        os.makedirs("mcmc_rbf_plots", exist_ok=True)

        # 並べ替え（見やすさ用）
        order = np.argsort(xs_vec)
        xplot = xs_vec[order]          # (N,)  観測 x を昇順
        xmat  = xs_mat[order]          # (N,D)

        # アンカー tq をデータ中心に：中央値（or 平均でもOK）
        #x_q = np.median(xs_vec)
        x_q = 0.0

        # 真の RBF：k(x, x_q)
        k_true = np.exp(-0.5 * theta * (xplot - x_q)**2)

        # RFF 近似：φ(x)·φ(x_q)  （最良 K_best, B_best を使用）
        scale = math.sqrt(2.0 / self.M)
        phi_x  = scale * np.cos(xmat.dot(K_best) + B_best)             # (N,M)
        # x_q を (1,D) 形状にして特徴を計算
        #xq_row = np.full((1, self.D), x_q, dtype=float)
        # t_q=0 を (1,D) ベクトルで表現
        xq_row = np.zeros((1, self.D), dtype=float)
        phi_xq = scale * np.cos(xq_row.dot(K_best) + B_best).ravel()   # (M,)
        k_rff  = phi_x.dot(phi_xq)                                     # (N,)

        plt.figure(figsize=(7,4))
        plt.plot(xplot, k_true, label="$k(t_p, 0)$", linewidth=2)
        plt.plot(xplot, k_rff, "--", label="$\\widehat{k}(t_p, 0)$")
        plt.xlabel("$t_p$")
        #plt.ylabel("Kernel value")
        #plt.title(f"RBF vs RFF (after MCMC)  RMSE={rmse_best:.3f}")
        #plt.grid(alpha=0.3); 
        plt.legend()

        # 連番ファイル名でクラス数ぶん保存
        if not hasattr(GP, "_plot_counter"): GP._plot_counter = 0
        idx = GP._plot_counter; GP._plot_counter += 1
        plt.savefig(os.path.join("mcmc_rbf_plots", f"rff_rbf_comparison_class{idx:02d}.png"),
        bbox_inches="tight", dpi=300)
        plt.close()

        return K_best, B_best

    """""
    #ランダムフーリエ特徴に対するベイズ線形回帰
    def learn(self, xt, yt, feat=None, S=None ):
        xt = np.array(xt)
        yt = np.array(yt)
        N = len(xt)

        # 基底関数で写像
        if feat is None:
            feat = self.phi( xt )

        # 線形回帰の重みを計算
        #self.W = np.linalg.solve( np.dot(feat.T, feat), np.dot(feat.T, self.yt) )

        # ベイズ線形回帰
        if S is None:
            self.S = np.linalg.inv(self.alpha * np.eye(self.M) + self.beta * np.dot(feat.T, feat))
        else:
            self.S = S

        self.mu = self.beta * np.dot(self.S, np.dot(feat.T, yt))

        return feat, self.S
    """""

    def learn(self, xt, yt, feat=None, prior_cov=None, prior_mean=None):
        x = np.array(xt, dtype=float).reshape(-1,1)
        y = np.array(yt, dtype=float).reshape(-1,1)

        # 特徴行列 Φ の計算（再利用可能なら feat）
        feat = self.phi(x) if feat is None else feat

        # 事前分散の逆行列と事前平均の項を準備
        if prior_cov is None:
            #print("learn: prior_cov is None (using αI)")
            inv_prior = self.alpha * np.eye(self.M)   # αI
            mean_term = np.zeros((self.M,1))          # μ_pr = 0
        else:
            #print(f"learn: prior_cov.shape = {prior_cov.shape}, "f"trace(prior_cov) = {np.trace(prior_cov):.4f}")
            inv_prior = np.linalg.inv(prior_cov)      # Σ_pr⁻¹
            # prior_mean が None ならゼロ項扱い
            if prior_mean is None:
                #print("learn: prior_mean is None (using zero)")
                mean_term = np.zeros((self.M,1))
            else:
                #print(f"learn: prior_mean.shape = {prior_mean.shape}, "f"||prior_mean|| = {np.linalg.norm(prior_mean):.4f}")
                mean_term = inv_prior.dot(prior_mean) # Σ_pr⁻¹ μ_pr

        # バッチ更新式
        PhiT_Phi = feat.T.dot(feat)
        post_precision = inv_prior + self.beta * PhiT_Phi
        S_post = np.linalg.inv(post_precision) 
        PhiT_y   = feat.T.dot(y)
        mu_post = S_post.dot(mean_term + self.beta * PhiT_y) 

        # 更新後パラメータを保存
        self.S  = S_post
        self.mu = mu_post

        return feat, self.S, self.mu

    def predict( self, x ):
        feat = self.phi(x)
        #return np.dot(feat, self.W)
        return np.dot( feat, self.mu ), 1/self.beta + np.diag(np.dot(np.dot(feat,self.S), feat.T))

    def calc_lik( self, x, y ):
        mus, sigmas = self.predict(x)
        return -0.5*np.sum( np.log(sigmas) + (y-mus)**2/sigmas )

    def save_model(self, dir ):
        if not os.path.exists(dir):
            os.makedirs(dir)

        np.save( os.path.join(dir, "K.npy"), self.K )
        np.save( os.path.join(dir, "B.npy"), self.B )
        np.save( os.path.join(dir, "S.npy"), self.S )
        np.save( os.path.join(dir, "mu.npy"), self.mu )
        np.save( os.path.join(dir, "alpha_beta_sigma.npy"), [self.alpha, self.beta, self.sigma] )

    def load_model(self, dir ):
        self.K = np.load( os.path.join(dir, "K.npy") )
        self.B = np.load( os.path.join(dir, "B.npy") )
        self.S = np.load( os.path.join(dir, "S.npy") )
        self.mu = np.load( os.path.join(dir, "mu.npy") )
        self.alpha, self.beta, self.sigma = np.load( os.path.join(dir, "alpha_beta_sigma.npy") )

class GPMD:
    def __init__(self, dim, M ,xs_for_mc=None):
        self.__dim = dim
        self.__M = M

        gp = GP(1, M)
        self.__gp = [gp] + [GP(1, base_gp=gp) for i in range(dim-1)] # 同じパラメータのGPを複数作成]

    #多次元出力を学習するメソッド
    def learn(self,x, y, same_cov=True ):
        y = np.array(y, dtype=float).reshape( (-1,self.__dim, 1) )
        x = np.array(x, dtype=float).reshape( (-1,1) )

        # featとSは各次元で共通なので，1回計算したら使い回す
        feat = None
        S = None

        for d in range(self.__dim):
            if len(y) != 0:
                out = self.__gp[d].learn(x, y[:, d], feat, S)
            else:
                out = self.__gp[d].learn(x, y, feat, S)
            feat, S = out[:2]

        # ここで最終的な (feat, S) を返す
        return feat, S

    def calc_lik(self, x, y ):
        lik = 0.0

        if self.__dim==1:
            y = np.asarray(y, dtype=float).reshape( (-1,self.__dim) )
        #x = np.asarray(x,dtype=np.float)
        for d in range(self.__dim):
            lik += self.__gp[d].calc_lik( x.reshape(-1,1) , y[:,d].reshape(-1,1) )

        return lik

    def plot(self, x ):
        for d in range(self.__dim):
            plt.subplot( self.__dim, 1, d+1 )

            mus, sigmas = self.__gp[d].predict(x.reshape(-1,1))
            y_min = mus.flatten() - sigmas
            y_max = mus.flatten() + sigmas

            plt.fill_between( x, y_min, y_max, facecolor="lavender" , alpha=0.9 , edgecolor="lavender"  )
            plt.plot(x, y_min, 'b--')
            plt.plot(x, mus, 'b-')
            plt.plot(x, y_max, 'b--')

    #各次元の GP に対して predict を呼び出し、(mean,variance)をまとめて返す
    def predict(self, x ):
        params = []
        for d in range(self.__dim):
            mus, sigmas = self.__gp[d].predict(np.array(x, dtype=float).reshape(-1,1))
            params.append( (mus, sigmas) )
        return params

    def save_model(self, dir ):
        if not os.path.exists(dir):
            os.makedirs(dir)

        for d in range(self.__dim):
            self.__gp[d].save_model( os.path.join(dir, f"gp{d:03}") )

    def load_model(self, dir ):
        for d in range(self.__dim):
            sub_path = os.path.join(dir, f"gp{d:03}")
            self.__gp[d].load_model(sub_path)

def main():
    g = GPMD(1, 5)
    g.learn([],[])
    g.plot( np.linspace(0,10,100) )
    plt.show()

if __name__ == '__main__':
    main()
