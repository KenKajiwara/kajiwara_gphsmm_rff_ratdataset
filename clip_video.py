from __future__ import unicode_literals
import os
import cv2
import numpy as np
import glob
import re
import matplotlib.pyplot as plt

def clip_video(src, dst, start, duration):
    # ffmpegを利用して、指定した開始位置からduration秒間の動画クリップを作成する
    os.system("ffmpeg -i %s -t %d -ss %d -y -b 6000k %s" % (src, duration, start, dst))
    
def get_video_len(name):
    # 動画の総フレーム数とFPSから動画の長さ（秒）を取得する
    video = cv2.VideoCapture(name)
    count = video.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    return count / fps

def read_segments(fname):
    # セグメント情報を読み込み、クラスの変化するタイミングを検出する
    segms = np.loadtxt(fname)[:, 0]
    #segms = np.loadtxt(fname)
    
    segm_info = []
    L = float(len(segms))
    s = 0.0
    e = 0.0
    for i in range(len(segms) - 1):
        # 隣接する値が変わったら変化点とみなす
        if segms[i] != segms[i+1]:
            e = i / L
            c = int(segms[i])
            segm_info.append((s, e, c))
            s = (i+1) / L
    # 最後のセグメントを追加
    segm_info.append((s, 1.0, int(segms[-1])))
    
    return segm_info

def mkdir(dir_name):
    # ディレクトリが存在しない場合は作成する
    if not os.path.exists(dir_name):
        os.mkdir(dir_name)
       
def extract_segms(segmfile, videofile, idx):
    # セグメント情報を取得
    segm_info = read_segments(segmfile)
    
    # 動画の長さを秒単位で取得
    video_len = get_video_len(videofile)
    
    for s, e, c in segm_info:
        # クラス番号に対応するディレクトリを作成
        folder_name = f"{c:03d}"
        mkdir(folder_name)
        
        # 正規化された時間（0〜1）を実際の秒数に変換
        s_sec = s * video_len
        e_sec = e * video_len
        duration = int(e_sec - s_sec)
        
        # ファイル名を「クラス番号_動画番号_開始時間_終了時間.mp4」の形式で作成
        dst_name = f"{folder_name}/{idx:03d}_{s_sec:.1f}_{e_sec:.1f}.mp4"
        
        print("開始秒:", s_sec, "終了秒:", e_sec, "出力先:", dst_name)
        clip_video(videofile, dst_name, s_sec, duration)

def visualize_correspondence(video_files, segm_files):
    """
    動画ファイルとセグメントテキストファイルの対応関係を可視化する関数
    各インデックスにおいて動画ファイル名とセグメントファイル名をテーブルで表示する
    """
    headers = ["idx", "video", "segm"]
    table_data = []
    for i, (v, s) in enumerate(zip(video_files, segm_files)):
        table_data.append([str(i), os.path.basename(v), os.path.basename(s)])
    
    plt.figure(figsize=(10, 8))
    plt.axis('off')
    table = plt.table(cellText=table_data, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    #plt.title("動画ファイルとセグメントファイルの対応関係", fontweight="bold")
    
    plt.savefig("correspondence.png", bbox_inches="tight")
    plt.show()
    print("対応関係の図を correspondence.png に保存しました。")

def main():
    # 動画ファイルとセグメントファイルをそれぞれソートして取得
    video_files = sorted(glob.glob("movie_inf/pharmacology2/a*"))
    segm_files = sorted(glob.glob("pharmacology_female_20251226_191607/segm*.txt"))
    
    # 対応関係を可視化
    visualize_correspondence(video_files, segm_files)
    
    # 各動画ファイルと対応するセグメントファイルのペアで処理を実行する
    for i, v in enumerate(video_files):
        if i >= len(segm_files):
            print("対応するセグメントファイルが見つかりません:", v)
            break
        s = segm_files[i]
        print("処理中の動画:", v, "に対するセグメントファイル:", s)
        extract_segms(s, v, i)
        print("-----------------")

if __name__ == '__main__':
    main()
