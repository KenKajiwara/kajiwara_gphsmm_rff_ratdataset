# encoding: utf8
from __future__ import unicode_literals
from __future__ import print_function
import GaussianProcessMultiDim
import random
import math
import matplotlib.pyplot as plt
import time
import numpy as np
import sys
import os
#from scipy.special import logsumexp
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]}, inplace=True)
from cymath import logsumexp, calc_forward_probability

import GPRFF

# シード固定（例として0を使用）
#random.seed(252)
#np.random.seed(252)

class GPSegmentation():
    # parameters
    MAX_LEN = 70
    MIN_LEN = 35
    AVE_LEN = 50
    SKIP_LEN = 1

    def __init__(self, dim, nclass):
        self.dim = dim
        self.numclass = nclass
        self.segmlen = 3
        #self.gps = [ GaussianProcessMultiDim.GPMD(dim) for i in range(self.numclass) ]
        self.gps = [ GPRFF.GPMD(dim, 20) for i in range(self.numclass) ]
        self.segm_in_class= [ [] for i in range(self.numclass) ]
        self.initial_prior_cov  = [ None ] * self.numclass
        self.initial_prior_mean = [ None ] * self.numclass
        self.mc_done       = [False]*self.numclass
        self.segmclass = {}
        self.segments = []
        self.trans_prob = np.ones( (nclass,nclass) )
        self.trans_prob_bos = np.ones( nclass )
        self.trans_prob_eos = np.ones( nclass )
        self.is_initialized = False
        self.streaming = False
        #セグメントの長さに対する事前分布
        self.prior_table = [ i*math.log(self.AVE_LEN) -self.AVE_LEN - sum(np.log(np.arange(1,i+1))) for i in range(1,self.MAX_LEN+1) ]

    def load_data(self, filenames, classfile=None):
        self.filenames = filenames
        self.data = []
        self.segments = []
        self.segmclass = {}
        self.segm_in_class = [[] for _ in range(self.numclass)]
        self.is_initialized = False

        for n, fname in enumerate(filenames):
            y_all = np.loadtxt(fname, delimiter=",")
            #y_all = np.loadtxt(fname)
            y = y_all[:, 2:] 
            segm = []
            i = 0
            lengths = []
            while i < len(y):
                length = random.randint(self.MIN_LEN, self.MAX_LEN)
                if i + length >= len(y):
                    length = len(y) - i
                lengths.append(length)  # セグメントの長さを記録
                s = y[i:i+length]
                segm.append(s)

                c = random.randint(0, self.numclass-1)
                self.segmclass[(n, len(segm)-1)] = c
                self.segm_in_class[c].append(s)

                i += length
            """
            #新たに最小・最大セグメント長を印字
            print("ファイル:", fname)
            print("平均セグメント長:", np.mean(lengths))
            print("最小セグメント長:", np.min(lengths))
            print("最大セグメント長:", np.max(lengths))
            print("------------------------------")
            """

            self.data.append(y)
            self.segments.append(segm)
        #遷移確率の更新
        self.calc_trans_prob()

    """""
    def load_model( self, basename ):
        # GP読み込み
        for c in range(self.numclass):
            #filename = basename + "class%03d.npy" % c
            #self.segm_in_class[c] = np.load( filename, allow_pickle=True)
            #self.update_gp( c )
            self.gps[c].load_model( basename+"gp%03d" % c )

        # 遷移確率更新
        self.trans_prob = np.load( basename+"trans.npy", allow_pickle=True )
        self.trans_prob_bos = np.load( basename+"trans_bos.npy", allow_pickle=True )
        self.trans_prob_eos = np.load( basename+"trans_eos.npy", allow_pickle=True )


    def update_gp(self, c ):
        #クラス c に属するすべてのセグメントから、個々のデータ点とそのインデックスを抽出し、
        #GP モデルの学習用データとしてまとめる
        datay = []
        datax = []
        for s in self.segm_in_class[c]:
            datay += [ y for y in s ]
            datax += range(len(s))
        #GPのパラメータの更新
        self.gps[c].learn( datax, datay )
    """""

    def load_model(self, basename):
        for c in range(self.numclass):
            path = os.path.join(basename, f"gp{c:03}")
            self.gps[c].load_model(path)

        self.trans_prob     = np.load(os.path.join(basename, "trans.npy"))
        self.trans_prob_bos = np.load(os.path.join(basename, "trans_bos.npy"))
        self.trans_prob_eos = np.load(os.path.join(basename, "trans_eos.npy"))

        # 初期バッチ事後分散・平均を二重リストで保存
        # self.gps[c]._GPMD__gp は各次元の GP オブジェクトリスト
        self.initial_prior_cov  = [[ gp_i.S.copy()  for gp_i in self.gps[c]._GPMD__gp ]for c in range(self.numclass)]
        self.initial_prior_mean = [[ gp_i.mu.copy() for gp_i in self.gps[c]._GPMD__gp ]for c in range(self.numclass)]

        self.is_initialized = True
        self.mc_done = [True]*self.numclass

    """
    def update_gp(self, c):
        datay, datax = [], []
        for s in self.segm_in_class[c]:
            datay += list(s.flatten())
            datax += list(range(len(s)))
    """

    def update_gp(self, c):
        datay, datax = [], []
        for s in self.segm_in_class[c]:
            datay += list(s.flatten())
            datax += list(range(len(s)))
        datax = np.asarray(datax, dtype=float)

         # datax が空なら事前分布だけで初期化
        if datax.size == 0:
            #self.gps[c].learn([], [])
            return

        #print("▶ update_gp: datax 型 =", type(datax))
        #print("▶ update_gp: datax.shape =", getattr(datax, 'shape', None))
        #print("▶ update_gp: datax の先頭 5 行 =", datax[:5] if hasattr(datax, '__len__') else datax)

        # MCMC で RFF (K, B) を一度だけ選択
        base_gp = self.gps[c]._GPMD__gp[0]
        if not self.mc_done[c]:
            # datax と base_gp.theta を渡す
            K_best, B_best = base_gp._select_best_rff_mcmc(xs=datax, theta=base_gp.theta, num_steps=1000, burn_in=200, step_sigma=0.01, temp=0.5)
            # 全次元の GP に適用
            base_gp.K, base_gp.B = K_best, B_best
            for gp in self.gps[c]._GPMD__gp[1:]:
                gp.K, gp.B = K_best, B_best
            self.mc_done[c] = True

        # streaming=False の間は初期バッチ学習とみなす
        if not self.streaming:
            # 初回バッチ学習
            feat = None
            priors_cov_list  = []
            priors_mean_list = []

            for dim_idx, gp in enumerate(self.gps[c]._GPMD__gp):
                # この次元のターゲットだけを取り出す
                targets = []
                for s in self.segm_in_class[c]:
                    targets += list(s[:, dim_idx])

                # ベイズ学習（事前指定なし）
                # learn() が (Phi, S, mu) を返す
                feat, S, mu = gp.learn(datax, targets, feat=feat, prior_cov=None, prior_mean=None)
                priors_cov_list.append(S.copy())
                priors_mean_list.append(mu.copy())

            # ① で用意したリストに格納
            self.initial_prior_cov[c]  = priors_cov_list
            self.initial_prior_mean[c] = priors_mean_list

        else:
            #  逐次学習
            feat = None

            for dim_idx, gp in enumerate(self.gps[c]._GPMD__gp):
                targets = []
                for s in self.segm_in_class[c]:
                    targets += list(s[:, dim_idx])

                #if self.streaming and c==0 and dim_idx==0: print("[DEBUG] prior_cov None?", self.initial_prior_cov[c][dim_idx] is None, " prior_mean None?", self.initial_prior_mean[c][dim_idx] is None)
                feat, S, mu = gp.learn(datax, targets, feat=feat, prior_cov = self.initial_prior_cov[c][dim_idx], prior_mean= self.initial_prior_mean[c][dim_idx])
                # 次のバッチ用に更新された事後分布を保存
                self.initial_prior_cov[c][dim_idx]  = S.copy()
                self.initial_prior_mean[c][dim_idx] = mu.copy()

    def calc_emission_logprob( self, c, segm ):
        #セグメントの対数尤度計算
        gp = self.gps[c]
        slen = len(segm)

        if len(segm) > 2:
            #plen = self.AVE_LEN**slen * math.exp(-self.AVE_LEN) / math.factorial(slen)
            #入力セグメント segm の長さに対する事前確率つまり
            log_plen = (slen*math.log(self.AVE_LEN) + (-self.AVE_LEN)*math.log(math.e)) - (sum(np.log(np.arange(1,slen+1))))
            #GPモデル(クラス c のもの)による対数尤度(先述の prior_table を利用）
            p = gp.calc_lik( np.arange(len(segm), dtype=float) , segm )
            #return p + math.log(plen)
            return p + log_plen
        else:
            return math.log(1.0e-100)

    #全時刻に対する出力確率の一括計算
    def calc_emission_logprob_all(self, d):
        T = len(d)
        # 出力確率を計算
        emission_prob_all = np.zeros( ( self.numclass, self.MAX_LEN, len(d)) )
        for c in range(self.numclass):
            params = self.gps[c].predict( range(self.MAX_LEN) )
            for k in range(self.MAX_LEN):
                for dim in range( self.dim ):
                    mu = params[dim][0][k]
                    sig = params[dim][1][k]
                    emission_prob_all[c, k, 0:T-k] += -math.log(math.sqrt( 2*math.pi*sig**2)) - (d[k:,dim]-mu)**2 / (2*sig**2)

        # 累積確率にする
        for k in range(1, self.MAX_LEN):
            emission_prob_all[:, k, :] += emission_prob_all[:, k-1, :]

        for k in range(self.MAX_LEN):
            emission_prob_all[:,k,:] += self.prior_table[k]

        return emission_prob_all


    def save_model(self, basename, save_segm=True, segm_dir=None):
        if not os.path.exists(basename):
            os.mkdir( basename )

        if save_segm and hasattr(self, "filenames"):
            dst = segm_dir if segm_dir is not None else basename
            for idx, (fname, segm) in enumerate(zip(self.filenames, self.segments)):
                 # ファイル名から数字部分を抽出（例："data_043.txt" → 43）
                 number = int(''.join(filter(str.isdigit, os.path.basename(fname))))
                 classes = []
                 cut_points = []
                 for i, s in enumerate(segm):
                     c = self.segmclass[(idx, i)]
                     classes += [c] * len(s)
                     cut_points += [0] * len(s)
                     # 各セグメントの最終点に1（区切り印）を設定
                     cut_points[-1] = 1
                 # 抽出した番号を用いてファイル名を生成
                 out_filename = os.path.join(dst, f"segm{number:03}.txt")
                 np.savetxt(out_filename, np.vstack([classes, cut_points]).T, fmt="%d")
        else:
            # self.filenames が存在しない場合は従来の方式で出力
            for n, segm in enumerate(self.segments):
                classes = []
                cut_points = []
                for i, s in enumerate(segm):
                    c = self.segmclass[(n,i)]
                    classes += [c] * len(s)
                    cut_points += [0] * len(s)
                    cut_points[-1] = 1
                dst = segm_dir if segm_dir is not None else basename
                out_filename = os.path.join(dst, f"segm{n:03}.txt")
                np.savetxt(out_filename, np.vstack([classes, cut_points]).T, fmt="%d")

        # 各クラスに分類されたデータを保存
        for c in range(len(self.gps)):
            for d in range(self.dim):
                plt.clf()
                for data in self.segm_in_class[c]:
                    if self.dim==1:
                        plt.plot( range(len(data)), data, "o-" )
                    else:
                        plt.plot( range(len(data[:,d])), data[:,d], "o-" )
                fname = f"class{c:03d}_dim{d:03d}.png"
                plt.savefig(os.path.join(basename, fname))

            # 全次元をまとめてプロットして保存
            plt.clf()
            for data in self.segm_in_class[c]:
                if self.dim == 1:
                    # 1次元なら個別と同じ
                    plt.plot(range(len(data)), data, "o-")
                else:
                    # 複数次元をループでプロット、凡例付き
                    for d in range(self.dim):
                        plt.plot(range(len(data[:, d])), data[:, d], label=f"Dim {d}")
            # out_filename: class000.png, class001.png, …
            out_all = os.path.join(basename, f"class{c:03d}.png")
            plt.savefig(out_all)

        # テキストでも保存
        np.save(os.path.join(basename, "trans.npy")     , self.trans_prob)
        np.save(os.path.join(basename, "trans_bos.npy"), self.trans_prob_bos)
        np.save(os.path.join(basename, "trans_eos.npy"), self.trans_prob_eos)

        for c in range(self.numclass):
            np.save(os.path.join(basename, f"class{c:03d}.npy"), np.array(self.segm_in_class[c], dtype=object))
            self.gps[c].save_model(os.path.join(basename, f"gp{c:03d}"))

    #Viterbi アルゴリズムによる最尤経路の探索
    def calc_vitervi_path(self, d ):
        T = len(d)
        #3次元配列 log_a（各時刻、セグメント長、クラスごとに尤度を保持）を初期化
        #各候補セグメントについて、前の時刻からの遷移確率（trans_prob）と出力確率（emission_prob_all）を加えて尤度を更新
        log_a = np.zeros( (len(d), self.MAX_LEN, self.numclass) )  - 99999999999999
        valid = np.zeros( (len(d), self.MAX_LEN, self.numclass) ) # 計算された有効な値可どうか．計算されていない場所の確率を0にするため．
        z = np.ones( T ) # 正規化定数
        #前向き計算の結果から、最尤経路（最も高い尤度を持つセグメント分割とクラス割り当て）を、保存されたポインタ
        path_kc = -np.ones(  (len(d), self.MAX_LEN, self.numclass, 2), dtype=np.int32 )
        emission_prob_all = self.calc_emission_logprob_all( d )


        # 前向き確率計算
        for t in range(T):
            for k in range(self.MIN_LEN,self.MAX_LEN,self.SKIP_LEN):
                if t-k<0:
                    break

                segm = d[t-k:t+1]
                for c in range(self.numclass):
                    #out_prob = self.calc_emission_logprob( c, segm )
                    out_prob = emission_prob_all[c,k,t-k] 
                    foward_prob = 0.0

                    # 遷移確率
                    tt = t-k-1
                    if tt>=0:
                        prev_prob = log_a[tt,:,:] + z[tt] + np.log(self.trans_prob[:,c])

                        # 最大値を取る
                        idx = np.argmax( prev_prob.reshape( self.MAX_LEN*self.numclass ))
                        kk = int(idx/self.numclass)
                        cc = idx % self.numclass

                        path_kc[t, k, c, 0] = kk
                        path_kc[t, k, c, 1] = cc

                        foward_prob = prev_prob[kk, cc] + out_prob
                    else:
                        # 最初の単語
                        foward_prob = out_prob + math.log(self.trans_prob_bos[c])

                        path_kc[t, k, c, 0] = t+1
                        path_kc[t, k, c, 1] = -1


                    if t==T-1:
                        # 最後の単語
                        foward_prob += math.log(self.trans_prob_eos[c])


                    log_a[t,k,c] = foward_prob
                    valid[t,k,c] = 1.0
                    if math.isnan(foward_prob):
                        print( "a[t=%d,k=%d,c=%d] became NAN!!" % (t,k,c) )
                        sys.exit(-1)
            # 正規化
            if t-self.MIN_LEN>=0:
                z[t] = logsumexp( log_a[t,:,:] )
                log_a[t,:,:] -= z[t]
                #z[t] = logsumexp( a[t,:,:] )
                #a[t,:,:] -= z[t]

        # バックトラック
        t = T-1
        idx = np.argmax( log_a[t].reshape( self.MAX_LEN*self.numclass ))
        k = int(idx/self.numclass)
        c = idx % self.numclass

        segm = [ d[t-k:t+1] ]
        segm_class = [ c ]

        while True:
            kk, cc = path_kc[t, k, c]

            t = t-k-1
            k = kk
            c = cc

            if t<=0:
                break

            if t-k-1<=0:
                #先頭
                s = d[0:t+1]
            else:
                #先頭以外
                s = d[t-k:t+1]

            segm.insert( 0, s )
            segm_class.insert( 0, c )

        return segm, segm_class


    #Cython を用いた効率的な前向きフィルタリング
    def forward_filtering(self, d ):
        #### cythonで処理 #######
        # 全時刻の出力確率をあらかじめ計算
        emission_prob_all = self.calc_emission_logprob_all( d )
        forward_prob = calc_forward_probability( emission_prob_all, self.trans_prob, self.trans_prob_bos, self.trans_prob_eos, len(d), self.MIN_LEN, self.SKIP_LEN, self.MAX_LEN, self.numclass )
        return forward_prob

        """
        ### Pythonで計算 ########
        T = len(d)
        log_a = np.log( np.zeros( (len(d), self.MAX_LEN, self.numclass) )  + 1.0e-100 )  # 前向き確率．対数で確率を保持．1.0e-100で確率0を近似的に表現．
        #a = np.zeros( (len(d), self.MAX_LEN, self.numclass) ) + 1.0-e100
        valid = np.zeros( (len(d), self.MAX_LEN, self.numclass) ) # 計算された有効な値可どうか．計算されていない場所の確率を0にするため．
        z = np.ones( T ) # 正規化定数
        m = np.zeros( len(d) )  # t-kの計算結果を入れるバッファ

        # 全時刻の出力確率をあらかじめ計算
        emission_prob_all = self.calc_emission_logprob_all( d )

        for t in range(T):
            for k in range(self.MIN_LEN,self.MAX_LEN,self.SKIP_LEN):
                if t-k<0:
                    break

                #segm = d[t-k:t+1]
                for c in range(self.numclass):
                    #out_prob = self.calc_emission_logprob( c, segm )
                    out_prob = emission_prob_all[c,k-1,t-k] 
                    foward_prob = 0.0

                    # 遷移確率
                    tt = t-k-1
                    if tt>=0:
                        #for kk in range(self.MAX_LEN):
                        #    for cc in range(self.numclass):
                        #        foward_prob += a[tt,kk,cc] * self.trans_prob[cc, c]
                        #foward_prob = math.log(np.sum( a[tt,:,:] * self.trans_prob[:,c] )) + out_prob


                        if m[tt]==0:
                            #m[tt] = torch.logsumexp( torch.Tensor(log_a[tt,:,:] + z[tt] + np.log(self.trans_prob[:,c])).flatten(), -1 ) 
                            m[tt] = logsumexp( log_a[tt,:,:] + z[tt] + np.log(self.trans_prob[:,c]) )
                        foward_prob = m[tt] + out_prob
                        #foward_prob = logsumexp( log_a[tt,:,:] + z[tt] + np.log(self.trans_prob[:,c]) ) + out_prob


                    else:
                        # 最初の単語
                        foward_prob = out_prob + math.log(self.trans_prob_bos[c])

                    if t==T-1:
                        # 最後の単語
                        foward_prob += math.log(self.trans_prob_eos[c])

                    # 正規化を元に戻す
                    log_a[t,k,c] = foward_prob
                    #a[t,k,c] = foward_prob
                    valid[t,k,c] = 1.0
                    if math.isnan(foward_prob):
                        print( "a[t=%d,k=%d,c=%d] became NAN!!" % (t,k,c) )
                        sys.exit(-1)
            # 正規化
            if t-self.MIN_LEN>=0:
                z[t] = logsumexp( log_a[t,:,:] )
                log_a[t,:,:] -= z[t]
                #z[t] = logsumexp( a[t,:,:] )
                #a[t,:,:] -= z[t]
        return np.exp(log_a)*valid
        """


    def sample_idx(self, prob ):
        accm_prob = [0,] * len(prob)
        for i in range(len(prob)):
            accm_prob[i] = prob[i] + accm_prob[i-1]

        rnd = random.random() * accm_prob[-1]
        for i in range(len(prob)):
            if rnd <= accm_prob[i]:
                return i

    #前向きフィルタリングで得られた確率分布 a をもとに、確率的にセグメント分割とクラス割り当てをサンプリング
    def backward_sampling(self, a, d):
        T = a.shape[0]
        t = T-1

        segm = []
        segm_class = []

        c = -1
        while True:
            if t==T-1:
                transp = self.trans_prob_eos
            else:
                transp = self.trans_prob[:,c]

            idx = self.sample_idx( (a[t]*transp).reshape( self.MAX_LEN*self.numclass ))

            k = int(idx/self.numclass)
            c = idx % self.numclass

            if t-k-1<=0:
                #先頭
                s = d[0:t+1]
            else:
                #先頭以外
                s = d[t-k:t+1]

            segm.insert( 0, s )
            segm_class.insert( 0, c )

            t = t-k-1

            if t<=0:
                break

        return segm, segm_class

    #遷移確率の更新
    def calc_trans_prob( self ):
       self.trans_prob = np.zeros( (self.numclass,self.numclass) )
       self.trans_prob_bos = np.zeros( self.numclass )
       self.trans_prob_eos = np.zeros( self.numclass )
       self.trans_prob += 0.1
       self.trans_prob_bos += 0.1
       self.trans_prob_eos += 0.1
       # 数え上げ
       for n,segm in enumerate(self.segments):
           if (n,0) in self.segmclass:
               c_begin = self.segmclass[(n, 0)]
               self.trans_prob_bos[c_begin]+=1
           if (n, len(segm)-1) in self.segmclass:
               c_end = self.segmclass[(n, len(segm)-1)]
               self.trans_prob_eos[c_end]+=1
           for i in range(1,len(segm)):
               try:
                   cc = self.segmclass[ (n, i-1) ]
                   c = self.segmclass[ (n, i) ]
               except KeyError:
                   # gibss samplingで除かれているものは無視
                   continue
               self.trans_prob[cc,c] += 1
       # 正規化
       self.trans_prob = self.trans_prob / self.trans_prob.sum(1).reshape(self.numclass,1)
       self.trans_prob_bos = self.trans_prob_bos / np.sum( self.trans_prob_bos )
       self.trans_prob_eos = self.trans_prob_eos / np.sum( self.trans_prob_eos )


    # list.remove( elem )だとValueErrorになる
    def remove_ndarray(self, lst, elem ):
        l = len(elem)
        for i,e in enumerate(lst):
            if len(e)!=l:
                continue
            if (e==elem).all():
                lst.pop(i)
                return
        raise ValueError( "ndarray is not found!!" )

    def learn(self):
        if self.is_initialized==False:
            # GPの学習
            for n in range(len(self.segments)):
                for i, s in enumerate(self.segments[n]):
                    c = self.segmclass[(n,i)]
                    self.segm_in_class[c].append( s )

            # 各クラス毎に学習
            for c in range(self.numclass):
                self.update_gp( c )

            self.is_initialized = True
        #学習フェーズとしてセグメントの再推定とパラメータ更新
        self.update(True)

    def recog(self):
        #self.update(False)
        self.segmclass.clear()

        for n, d in enumerate(self.data):
            # viterviで解く
            segms, classes = self.calc_vitervi_path( d )
            self.segments[n] = segms
            for i, (s, c) in enumerate(zip( segms, classes )):
                self.segmclass[(n,i)] = c

    def update(self, learning_phase=True ):
        for n in range(len(self.segments)):
            d = self.data[n]
            segm = self.segments[n]

            for i, s in enumerate(segm):
                c = self.segmclass[(n,i)]
                self.segmclass.pop( (n,i) )

                if learning_phase:
                    # パラメータ更新
                    self.remove_ndarray( self.segm_in_class[c], s )

            if learning_phase and not self.streaming:
                # GP更新
                for c in range(self.numclass):
                    self.update_gp( c )

                # 遷移確率更新
                #self.calc_trans_prob()
                # 遷移確率更新（ストリーミング中はスキップして初期状態を維持）
                if not self.streaming:
                    self.calc_trans_prob()

            start = time.time()
            #print( "forward...", end="")
            a = self.forward_filtering( d )

            #print( "backward...", end="" )
            segm, segm_class = self.backward_sampling( a, d )
            #print( time.time()-start, "sec" )

            #print( "Number of classified segments: [", end="")
            for s in self.segm_in_class:
                #print( len(s), end=" " )
            #print( "]" )


             self.segments[n] = segm

            start = time.time()
            for i, (s,c) in enumerate(zip( segm, segm_class )):
                self.segmclass[(n,i)] = c

                # パラメータ更新
                if learning_phase:
                    self.segm_in_class[c].append(s)

            if learning_phase:
                # GP更新
                for c in range(self.numclass):
                    self.update_gp( c )

                # 遷移確率更新
                #self.calc_trans_prob()
                # 遷移確率更新（ストリーミング中はスキップ）
                if not self.streaming:
                    self.calc_trans_prob()
            #print( "parameter update...", time.time()-start, "sec" )

        # hyperparameter更新
        #for c in range(self.numclass):
        #    self.gps[c].estimate_hyperparams(100)

        """
        for c in range(self.numclass):
            x = np.linspace(0, self.MAX_LEN, 100)
            self.gps[c].plot(x)
            plt.figure()
        plt.show()
        """
        return

    #現在のセグメント分割と各 GP モデルに基づいて、全セグメントの対数尤度を計算
    def calc_lik(self):
        lik = 0
        for n, segm in enumerate(self.segments):
            for i, s in enumerate(segm):
                c = self.segmclass[(n,i)]
                #lik += self.gps[c].calc_lik( np.arange(len(s),dtype=np.float) , np.array(s) )
                lik += self.gps[c].calc_lik( np.arange(len(s), dtype=float) , s )

        return lik
