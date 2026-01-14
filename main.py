import matplotlib.pyplot as plt
from GPSegmentation import GPSegmentation
import os
import time
import numpy as np
import glob
import csv
from datetime import datetime
import shutil

# ① まず、ファイル出力済みの segm*.txt を読み込んで評価指標を返す関数を定義
from sklearn.metrics.cluster import adjusted_rand_score
from scipy.spatial import distance
import class_acc

"""
# ここに calc_ari を定義
def calc_ari(segm_files, correct_files):
    # 予測ラベルを横連結
    result = np.hstack([ np.loadtxt(f, dtype=int)[:,0] for f in segm_files ])
    # 正解ラベルもファイルごとに読み込んで横連結
    correct = np.hstack([ np.loadtxt(f, dtype=int) for f in correct_files ])
    # 指標計算
    ari = adjusted_rand_score(result, correct)
    acc, result2, correct2 = class_acc.calc_acc(result, correct)
    nhd = distance.hamming(result2, correct2)
    print("=== ARI,NHDの評価 ===")
    print(f"  セグメンテーション: {segm_files}")
    print(f"  正解ファイル:       {correct_files}")
    print(f"  ARI = {ari:.4f},  ACC = {acc:.4f},  NHD = {nhd:.4f}")
    return ari, acc, nhd
"""

# "init"  : 初期学習のみ（data1）
# "stream": 逐次学習のみ（data2）※PRIOR_DIRが必須
# "full"  : init→stream を同一実行でやる（priorはinit結果を自動使用）
# "auto"  : PRIOR_DIRがあれば stream、なければ init
#RUN_MODE = "auto"
RUN_MODE = "init"
#RUN_MODE = "stream"
#RUN_MODE = "full"

# 出力先（Noneなら learn_YYYYmmdd_HHMMSS を作る）
SAVE_DIR = None

# 逐次学習のときに使う prior フォルダ（例: "run1/init" や "run1/stream_iter02"）
# stream / autoで prior を使いたい場合に指定
PRIOR_DIR = None
#PRIOR_DIR = "normal_female_20251226_184831/init"

# 学習反復回数
N_INIT_ITERS = 5
N_STREAM_ITERS = 5

# 入力データパス
DATA1_GLOB = "datarat/female/nonlabel/a*_female_posture_trunk.txt"
DATA2_GLOB = "datarat/female/pharmacology/a*_female_posture_trunk.txt"

def sorted_files_by_number(pattern: str):
    files = glob.glob(pattern)
    files = sorted(files, key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x))) or 0))
    return files

def save_graph(files, result_dir, segm_dir=None):
    if segm_dir is None:
        segm_dir = result_dir
    # ファイル名中の数字部分に基づいて昇順にソートする
    files = sorted(files, key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))
    for file in files:
        basename = os.path.basename(file)
        # 例: "data_5.txt" → 5 を抽出
        number = int(''.join(filter(str.isdigit, basename)))
        data = np.loadtxt(file, delimiter=",")
        # 対応する segm テキストファイルを読み込む（ゼロ埋め3桁）
        result_file_txt = os.path.join(segm_dir, f"segm{number:03}.txt")
        result = np.loadtxt(result_file_txt)[:, 0]

        # サンプルインデックスを横軸に
        #idx = np.arange(data.shape[0])
        idx = data[:, 0]

        # グラフの作成
        fig = plt.figure(figsize=(10, 10))
        plt.clf()
        plt.subplot(2, 1, 1)
        #plt.plot(idx, data[:, 0], label='x1')
        #plt.plot(idx, data[:, 1], label='HDx')
        plt.plot(idx, data[:, 2], label='HDy')
        plt.plot(idx, data[:, 3], label='HDz')
        plt.plot(idx, data[:, 4], label='Nx')
        plt.plot(idx, data[:, 5], label='Ny')
        plt.plot(idx, data[:, 6], label='Nz')
        plt.plot(idx, data[:, 7], label='HPx')
        plt.plot(idx, data[:, 8], label='HPy')
        plt.plot(idx, data[:, 9], label='HPz')
        #plt.plot(idx, data[:, 10], label='HPx')
        #plt.plot(idx, data[:, 11], label='HPy')
        #plt.plot(idx, data[:, 12], label='HPz')
        plt.legend()
        
        plt.subplot(2, 1, 2)
        plt.plot(idx, result)
        #plt.yticks(range(0, 11))
        plt.xlabel("sec")
        # PNG も segm と同じフォルダへ保存
        plt.savefig(os.path.join(segm_dir,  f"segm{number:03}.png"))
        plt.close(fig)

#def learn(savedir):
def learn_init(savedir: str):
    gpsegm = GPSegmentation(8, 30)
    # ファイル名中の数字に基づいてソート
    #files = sorted(glob.glob("data1/sample_*_data1.txt"), key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))
    files = sorted_files_by_number(DATA1_GLOB)
    if len(files) == 0:
        raise FileNotFoundError(f"data1 が見つかりません: {DATA1_GLOB}")
    #先頭のファイルだけ読み込む
    gpsegm.load_data(files)
    log_likelihoods = []
    print("=== 初期データ (data1) を反復学習 ===")
    ari_init = []
    nhd_init = []

    #print("=== 初期データを 3 回反復学習 ===")
    start = time.time()
    #for it in range(3):
    for it in range(N_INIT_ITERS):
        #print("----- 初期データイテレーション", it+1, "-----")
        print(f"----- init iteration {it+1}/{N_INIT_ITERS} -----")
        gpsegm.learn()
        print("log-lik =", gpsegm.calc_lik())
        # 対数尤度を計算して変数に格納
        ll = gpsegm.calc_lik()
        # リストへ追加
        log_likelihoods.append(ll)

        """
        # ここで結果を各イテレーション用フォルダに保存
        iter_init_dir = os.path.join(savedir, f"init_iter{it+1:02d}")
        os.makedirs(iter_init_dir, exist_ok=True)
        gpsegm.save_model(iter_init_dir, save_segm=True, segm_dir=iter_init_dir)

        # segm000〜002 と correct000〜002 の ARI/NHD 計算
        segm_files_i   = [os.path.join(iter_init_dir, f"segm{num:03}.txt") for num in (0,1,2)]
        correct_i    = [f"correct{num:03}.txt" for num in (0,1,2)]
        ari_i, _, nhd_i = calc_ari(segm_files_i, correct_i)

        ari_init.append(ari_i)
        nhd_init.append(nhd_i)
        """

    """
    # 初期バッチで NHD が最小のイテレーションを報告＆結果保存
    idx_best_init = int(np.argmin(nhd_init))  # 0-based
    print(f">>> 初期バッチで最小 NHD だったイテレーション: {idx_best_init+1} <<<")
    best_init_dir = os.path.join(savedir, f"init_best")
    os.makedirs(best_init_dir, exist_ok=True)
    # その時のセグメンテーション結果をまとめ直し
    shutil.copytree(os.path.join(savedir, f"init_iter{idx_best_init+1:02d}"), best_init_dir, dirs_exist_ok=True)
    print(f"初期バッチ最良セグメンテーションを保存: {best_init_dir}")
    """

    # 収束判定（相対変化率<tol_rel）
    tol_rel = 1e-3   # 相対変化率の閾値
    rel_diffs = [abs((log_likelihoods[i] - log_likelihoods[i-1]) / log_likelihoods[i-1]) for i in range(1, len(log_likelihoods))]
    conv_iter = next((i+1 for i, rd in enumerate(rel_diffs) if rd < tol_rel), None)
    if conv_iter is not None:
        print(f"収束（相対変化率<{tol_rel*100:.2f}%）到達イテレーション: {conv_iter+1}")
    else:
        print(f"収束（相対変化率<{tol_rel*100:.2f}%）未到達。最大イテレーションまで継続。")
    learn_time = time.time() - start
    final_loglik = gpsegm.calc_lik()
    print(f"初期学習時間: {learn_time:.2f} sec")

    """""
    # 対数尤度推移のプロットを作成
    plt.figure()
    plt.plot(
        list(range(1, len(log_likelihoods)+1)),
        log_likelihoods,
        marker='o',
        linestyle='-'
    )
    plt.xlabel('Iteration')
    plt.ylabel('Log-likelihood')
    plt.title('Log-likelihood Progression')
  
    # 画像として保存
    plot_path = os.path.join(savedir, 'loglik_progress.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"対数尤度推移プロットを保存しました: {plot_path}")
    """""

    # === 初期バッチ後の出力を init_dir にまとめる ===
    init_dir = os.path.join(savedir, "init")
    os.makedirs(init_dir, exist_ok=True)
    gpsegm.save_model(init_dir, save_segm=True, segm_dir=savedir)
    save_graph(files, init_dir, segm_dir=savedir)

    return init_dir, gpsegm.calc_lik(), learn_time

def learn_stream(savedir: str, prior_dir: str):
    #事前分布として先頭の事後分布の読み込み
    gp2 = GPSegmentation(8, 30)
    #stream_files = sorted(glob.glob("data2/sample_*_data2.txt"), key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))
    stream_files = sorted_files_by_number(DATA2_GLOB)
    if len(stream_files) == 0:
        raise FileNotFoundError(f"data2 が見つかりません: {DATA2_GLOB}")
    gp2.load_data(stream_files)
    #gp2.load_model(init_dir)
    log_likelihoods_stream = []

    if prior_dir is None:
        raise ValueError("stream実行には prior_dir が必要です（例: run1/init）")
    
    if not os.path.isdir(prior_dir):
        raise FileNotFoundError(f"prior_dir が存在しません: {prior_dir}")
    
    gp2.load_model(prior_dir)

    # 事前初期化済みフラグを立てる
    #gp2.is_initialized = True
    # こうすると、次の gp2.learn() は初期学習フェーズをスキップして
    # update(True) のみ実行されるようになる
    gp2.streaming = True

    """""
    # ↓【検証用】ここで hyperparams をキャプチャ
    prior_params = []
    for c in range(gp2.numclass):
        # GPRFF.GPMD 内部の list[GP] から主要パラメータを抜き出し
        lst = [(elem.sigma, elem.alpha, elem.beta)
               for elem in gp2.gps[c]._GPMD__gp]
        prior_params.append(lst)

    # 4) 継続学習１回目（実際の学習ループの最初だけ回す）
    gp2.learn()

    # 学習後に同じパラメータをもう一度キャプチャ
    post_params = []
    for c in range(gp2.numclass):
        lst = [(elem.sigma, elem.alpha, elem.beta)
               for elem in gp2.gps[c]._GPMD__gp]
        post_params.append(lst)

    # 変わっていないことを断言
    assert prior_params == post_params, "ERROR: Prior parameters were overwritten!"
    print("事後分布を事前分布として正しく受け渡しています。")

    """""

    """""
    #  追加コードここから
    print("先頭バッチ事後を読み込んだ後の HMM 遷移確率")
    print("trans_prob (shape", gp2.trans_prob.shape, "):")
    print(gp2.trans_prob)
    print("trans_prob_bos:", gp2.trans_prob_bos)
    print("trans_prob_eos:", gp2.trans_prob_eos)

    # GPモデルも同様に、クラス0・次元0で最初の3点だけ
    mu0, var0 = gp2.gps[0].predict([0,1,2])[0]
    print("【確認】クラス0 次元0 の事後平均 mu =", np.round(mu0,3), "分散 var =", np.round(var0,3))
    """""
    # ストリーミング学習前のログ尤度リスト
    log_likelihoods_stream = []
    # ARI, NHD を格納するリスト
    ari_stream = []
    nhd_stream = []

    #print("=== 追加データを 3 回反復学習 ===")
    print("=== 追加データ (data2) を反復学習 ===")
    start2 = time.time()
    #for it2 in range(3):
        #print("----- 追加データイテレーション", it2+1, "-----")
    for it2 in range(N_STREAM_ITERS):
        print(f"----- stream iteration {it2+1}/{N_STREAM_ITERS} -----")

        # 推論結果を初期ラベルとして学習実行
        gp2.learn()

        # 対数尤度の計算＆出力
        ll2 = gp2.calc_lik()
        log_likelihoods_stream.append(ll2)
        print(f"log-lik = {ll2:.4f}")

        # セグメンテーション結果を一時ディレクトリに保存
        iter_dir = os.path.join(savedir, f"stream_iter{it2+1:02d}")
        os.makedirs(iter_dir, exist_ok=True)
        gp2.save_model(iter_dir, save_segm=True, segm_dir=savedir)

        """
        # segm003〜005 と correct003〜005 の ARI/NHD 計算
        segm_files_it = [os.path.join(iter_dir, f"segm{num:03}.txt") for num in (3,4,5)]
        correct_list  = [f"correct{num:03}.txt" for num in (3,4,5)]
        ari_i, _, nhd_i = calc_ari(segm_files_it, correct_list)

        ari_stream.append(ari_i)
        nhd_stream.append(nhd_i)
        """

    # 学習時間の計算
    stream_time = time.time() - start2
    #total_learn_time = learn_time + stream_time
    print(f"後続バッチ学習時間: {stream_time:.2f} sec")
    #print(f"総学習時間 (全てのデータ)   = {total_learn_time:.2f} sec")

    """
    # NHD が最小のイテレーションを報告
    import numpy as _np
    idx_min_nhd = int(_np.argmin(nhd_stream))  # 0-based index
    print("\n>>> NHD が最小だったのは追加データイテレーション", idx_min_nhd+1, "です <<<")
    print(f"    ARI = {ari_stream[idx_min_nhd]:.4f},  NHD = {nhd_stream[idx_min_nhd]:.4f}")
    bad_dir = os.path.join(savedir, f"stream_iter{idx_min_nhd+1:02d}")
    """
    
     # 収束判定（相対変化率<tol_rel）
    tol_rel = 1e-3   # 相対変化率の閾値
    rel_diffs = [abs((log_likelihoods_stream[i] - log_likelihoods_stream[i-1]) / log_likelihoods_stream[i-1]) for i in range(1, len(log_likelihoods_stream))]
    conv_iter = next((i+1 for i, rd in enumerate(rel_diffs) if rd < tol_rel), None)
    if conv_iter is not None:
        print(f"収束（相対変化率<{tol_rel*100:.2f}%）到達イテレーション: {conv_iter+1}")
    else:
        print(f"収束（相対変化率<{tol_rel*100:.2f}%）未到達。最大イテレーションまで継続。")

    # — 追加：追加データの対数尤度推移をプロット・保存 —
    plt.figure()
    plt.plot(list(range(1, len(log_likelihoods_stream)+1)),log_likelihoods_stream,marker='o',linestyle='-')
    #plt.xticks(range(1, len(log_likelihoods_stream)+1))
    plt.xlabel('Iteration')
    plt.ylabel('Log-likelihood')
    plot_path2 = os.path.join(savedir, 'loglik_progress_stream.png')
    plt.savefig(plot_path2)
    plt.close()
    print(f"追加データ対数尤度推移プロットを保存しました: {plot_path2}")

    # === 後続バッチ後の出力を after_dir にまとめる ===
    after_dir = os.path.join(savedir, "after")
    os.makedirs(after_dir, exist_ok=True)
    gp2.save_model(after_dir, save_segm=True, segm_dir=savedir)
    save_graph(stream_files, after_dir, segm_dir=savedir)

    return gp2.calc_lik(), stream_time

    """
    # — ストリーミングバッチ(segm003〜005)のみを評価 —
    # after_dir 以下に保存されたファイルを指定
    stream_segm = [ os.path.join(savedir, f"segm{num:03}.txt") for num in (3,4,5) ]
    correct_list = [ f"correct{num:03}.txt" for num in (1,2,3) ]
    calc_ari(stream_segm, correct_list)

    final_loglik = gp2.calc_lik()
    return final_loglik, learn_time, stream_time, total_learn_time
    """
"""
def recog(modeldir, savedir):
    # 全ファイルのリスト取得
    files = sorted(glob.glob("data1/sample_*_data1.txt"), key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))

    # データ読み込み
    gpsegm = GPSegmentation(60, 7)
    gpsegm.load_data(files)

    # 最終モデル読み込み（後続バッチ後のモデル）
    gpsegm.load_model(os.path.join(modeldir, "after"))

    # 認識実行
    start = time.time()
    gpsegm.recog()
    recog_time = time.time() - start
    final_loglik = gpsegm.calc_lik()

    print("認識処理後の対数尤度 =", final_loglik)
    print("認識処理にかかった時間 =", recog_time)

    # 結果出力先ディレクトリ
    out_dir = os.path.join(savedir, "recog")
    os.makedirs(out_dir, exist_ok=True)

    # モデル＋グラフ出力
    gpsegm.save_model(out_dir)
    save_graph(files, out_dir)

    return final_loglik, recog_time


def main():
    # 現在時刻を文字列に変換（例: 20250402_142530）
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    # フォルダ名に時刻を付与
    learn_dir = f"learn_{timestamp}/"
    recog_dir = f"recog_{timestamp}/"
    os.makedirs(learn_dir, exist_ok=True)
    os.makedirs(recog_dir, exist_ok=True)

    # 学習処理の実行
    learn_loglik, learn_time, stream_time, total_learn_time = learn(learn_dir)
    # 認識処理の実行
    recog_loglik, recognition_time = recog(learn_dir, recog_dir)

    # CSVに出力するデータ（実行時刻付き）
    results = {
        "timestamp": timestamp,
        "learning_log_likelihood": learn_loglik,
        "first_learn_time": learn_time,
        "second_learn_time": stream_time,
        "total_learn_time": total_learn_time,
        "recognition_log_likelihood": recog_loglik,
        "recognition_time": recognition_time
    }
    csv_filename = f"results_{timestamp}.csv"
    with open(csv_filename, "w", newline="") as csvfile:
        fieldnames = list(results.keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(results)
    print(f"結果をCSVファイル {csv_filename} に出力しました。")

if __name__ == "__main__":
    main()
"""

def main():
    # savedir 決定
    if SAVE_DIR is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        savedir = f"nonlabel_female_{timestamp}"
    else:
        savedir = SAVE_DIR
    os.makedirs(savedir, exist_ok=True)

    # mode 決定（auto対応）
    mode = RUN_MODE
    if mode == "auto":
        mode = "stream" if (PRIOR_DIR is not None) else "init"
    if mode not in ("init", "stream", "full"):
        raise ValueError(f"RUN_MODEが不正です: {RUN_MODE}")

    results = {
        "run_mode": mode,
        "savedir": savedir,
        "prior_dir": PRIOR_DIR
    }

    if mode == "init":
        init_dir, init_ll, init_time = learn_init(savedir)
        results.update({
            "init_dir": init_dir,
            "init_loglik": init_ll,
            "init_time": init_time
        })
        print(f"[init] init_dir = {init_dir}")

    elif mode == "stream":
        # prior_dir は設定変数 PRIOR_DIR で指定
        final_ll, stream_time = learn_stream(savedir, PRIOR_DIR)
        results.update({
            "stream_from": PRIOR_DIR,
            "stream_loglik": final_ll,
            "stream_time": stream_time
        })
        print(f"[stream] prior_dir = {PRIOR_DIR}")

    elif mode == "full":
        # full は 1回で init→stream（priorは init_dir を自動で使う）
        init_dir, init_ll, init_time = learn_init(savedir)
        final_ll, stream_time = learn_stream(savedir, init_dir)
        results.update({
            "init_dir": init_dir,
            "init_loglik": init_ll,
            "init_time": init_time,
            "stream_from": init_dir,
            "stream_loglik": final_ll,
            "stream_time": stream_time,
            "total_time": init_time + stream_time
        })
        print(f"[full] stream prior = {init_dir}")

    # 結果をCSV
    csv_path = os.path.join(savedir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results.keys()))
        writer.writeheader()
        writer.writerow(results)
    print(f"結果を保存しました: {csv_path}")


if __name__ == "__main__":
    main()

