import streamlit as st
import numpy as np
import librosa
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import japanize_matplotlib  # 🌟ここを追加！これだけで自動的に日本語対応になります
import io
import soundfile as sf
import time
import base64
from scipy.ndimage import gaussian_filter1d

# ==========================================
# 1. 初期設定とデザイン (CSS)
# ==========================================
# Windows標準フォントを指定（文字化け防止）
#plt.rcParams['font.family'] = 'Meiryo'

st.set_page_config(layout="wide", page_title="Guitarist Spectrum Pro")

# アプリ全体の見た目や、アップロード欄の「白枠化」などを設定
st.markdown("""
    <style>
    /* 全体の背景をダークに */
    .main, .stApp { background-color: #0e1117; }
    h1, h2, h3, h4, p, label, span, .stMarkdown { color: #ffffff !important; }
    h1 { color: #d4af37 !important; font-family: 'Georgia', serif; } 
    
    /* 左メニュー（サイドバー）の背景を元の暗い色に戻す */
    [data-testid="stSidebar"] {
        background-color: #1a1a1a !important;
        border-right: 1px solid #333;
    }
    
    /* アップロード欄を白い枠＋黒文字に強制 */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #ffffff !important; border: 2px solid #cccccc !important; border-radius: 5px !important;
    }
    [data-testid="stFileUploaderDropzone"] * { color: #000000 !important; }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #ffffff !important; color: #000000 !important; border: 1px solid #000000 !important; 
    }
    [data-testid="stFileUploaderDropzone"] svg { fill: #000000 !important; }
    
    /* アップロードされたファイル名とサイズ表記は「白」を維持 */
    [data-testid="stFileUploaderFile"] * { color: #ffffff !important; }

    /* グラフのホバー時ツールバーなどを非表示に */
    [data-testid="stImage"] img { pointer-events: none !important; }
    [data-testid="stImageToolbar"] { display: none !important; }

    /* ボタンのデザイン */
    div.stButton > button {
        background-color: #d4af37 !important; color: #1a1a1a !important; font-weight: bold; border: none;
    }
    div.stButton > button:hover { background-color: #ffcc00 !important; box-shadow: 0 0 15px #d4af37; }
    </style>
    """, unsafe_allow_html=True)

# グラフの線の色リスト
GUITAR_COLORS = ['#ff4b2b', '#ff9068', '#d4af37', '#00d2ff', '#92fe9d', '#8e2de2']

# スナップショット（記録）用のデータ保存場所を作成
if 'snapshots' not in st.session_state: 
    st.session_state.snapshots = []

# ==========================================
# 2. 音声解析関数 (キャッシュして高速化)
# ==========================================
@st.cache_data
def analyze_audio(file_bytes):
    """音源を読み込み、波形データと周波数データに変換する"""
    y, sr = librosa.load(io.BytesIO(file_bytes), sr=None)
    D = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    duration = len(y) / sr
    global_max = np.max(D)
    
    # 描画を軽くするため波形データを間引く
    step = max(1, int(sr / 100))
    y_fast, t_fast = y[::step], np.linspace(0, duration, len(y[::step]))
    
    return D, freqs, duration, global_max, sr, y_fast, t_fast, y


# ==========================================
# 3. メインUIとコントロールパネル
# ==========================================
st.title("🎸 GUITAR FREQ ANALYZER")
uploaded_files = st.file_uploader("Drop your tracks here...", type=["wav", "mp3", "m4a"], accept_multiple_files=True)

if uploaded_files:
    # --- サイドバーの設定 ---
    with st.sidebar:
        st.header("⚙️ MASTER CONTROL")
        smooth = st.slider("✨ SMOOTHING (なめらかさ)", 0, 10, 2)
        normalize = st.checkbox("📊 NORMALIZE LEVEL (音量揃え)", value=True)
        
        st.markdown("---")
        st.header("⏱️ TIMING OFFSET & SOLO PLAY")
        offsets = []
        for i, file in enumerate(uploaded_files[:6]): # 最大6ファイルまで
            # ファイル名を少し目立たせる
            st.markdown(f"**🎵 {file.name[:20]}**")
            
            # 0.01秒単位の入力
            off = st.number_input("ズレ調整 (秒)", value=0.00, step=0.01, format="%.2f", key=f"off_{i}")
            offsets.append(off)
            
            # 個別の再生プレイヤー
            st.audio(file.getvalue())
            st.markdown("---")

        if st.button("📸 TAKE SNAPSHOT (記録)"):
            st.session_state.snapshots.append(st.session_state.current_lines)
        if st.button("🗑️ CLEAR ALL (記録消去)"):
            st.session_state.snapshots = []

    # --- 音声データの解析と統合 ---
    analyzed_data = []
    max_end_time = 0.0

    for i, file in enumerate(uploaded_files[:6]):
        data = analyze_audio(file.getvalue())
        end_time = data[2] + offsets[i]
        max_end_time = max(max_end_time, end_time)
        
        analyzed_data.append({
            "name": file.name, "D": data[0], "freqs": data[1], "duration": data[2],
            "global_max": data[3], "sr": data[4], "y_fast": data[5], "t_fast": data[6],
            "color": GUITAR_COLORS[i % len(GUITAR_COLORS)], "y_raw": data[7], "offset": offsets[i]
        })

    # プレビュー再生用のミックス音源を作成
    target_sr = analyzed_data[0]["sr"]
    mixed_y = np.zeros(int(max_end_time * target_sr) + target_sr) 
    for d in analyzed_data:
        start_idx = int(max(0, d["offset"]) * target_sr)
        y_slice = d["y_raw"][int(abs(min(0, d["offset"])) * target_sr):]
        end_idx = min(start_idx + len(y_slice), len(mixed_y))
        mixed_y[start_idx:end_idx] += y_slice[:end_idx - start_idx]

    # 音割れ防止処理とBase64エンコード（ブラウザ全体ミックス再生用）
    if np.max(np.abs(mixed_y)) > 0: mixed_y = (mixed_y / np.max(np.abs(mixed_y))) * 0.9
    buf = io.BytesIO()
    sf.write(buf, mixed_y, target_sr, format='WAV')
    audio_b64 = base64.b64encode(buf.getvalue()).decode()

    # ==========================================
    # 4. グラフ描画関数
    # ==========================================
    def draw_plots(t):
        """指定された時間(t)における波形と周波数のグラフを描画する"""
        plt.style.use('dark_background')
        plt.rcParams['font.family'] = 'Meiryo'
        
        num_files = len(analyzed_data)
        
        # --- 波形グラフ (上部) ---
        # グラフ上部の余白(top)を少し広げてメモリの文字が切れないようにする
        fig_w, axes = plt.subplots(nrows=num_files, sharex=True, figsize=(10, max(1.5, 0.8 * num_files)), gridspec_kw={'hspace': 0.1, 'top': 0.85})
        if num_files == 1: axes = [axes]
            
        for i, d in enumerate(analyzed_data):
            ax = axes[i]
            # 波形の描画
            ax.plot(d["t_fast"] + d["offset"], d["y_fast"], color=d["color"], alpha=0.8, linewidth=0.8)
            # トラック名の表示
            ax.text(0.01, 0.1, f"{d['name'][:20]} (Offset: {d['offset']:.2f}s)", color='white', fontsize=10, transform=ax.transAxes)
            # 再生位置の縦線
            ax.axvline(x=t, color='#d4af37', linewidth=2.0, alpha=0.8) 
            
            # 軸の範囲設定
            ax.set_xlim([0, max_end_time])
            ax.set_ylim([-1.1, 1.1])
            
            # 見た目の調整
            ax.spines['left'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_yticks([]) 
            
            # 🌟 修正ポイント：一番上のトラックに秒数メモリ（白文字）をつける
            if i == 0:
                ax.spines['top'].set_visible(True)
                ax.spines['top'].set_color('gray')
                ax.xaxis.tick_top() 
                
                # メモリの刻み幅を設定（1秒ごとに大きなメモリと数字、0.5秒ごとに小さなメモリ）
                ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
                ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.5))
                
                # 文字色を白にして見やすくする
                ax.tick_params(axis='x', which='major', colors='white', labelsize=10, length=6)
                ax.tick_params(axis='x', which='minor', colors='gray', length=3)
                
                # 単位のラベルを付ける
                ax.set_xlabel("TIME (sec)", color='gray', fontsize=9)
                ax.xaxis.set_label_position('top')
            else:
                ax.spines['top'].set_visible(False)
                ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False, labeltop=False)

        fig_w.patch.set_facecolor('#0e1117')
        
        # --- 周波数グラフ (下部) ---
        fig_s, ax_s = plt.subplots(figsize=(10, 4))
        
        # スナップショット（記録）の描画
        for snap in st.session_state.snapshots:
            for line in snap:
                ax_s.plot(line["f"], line["db"], color=line["c"], ls='--', alpha=0.3)
        
        cur_lines = []
        # 現在の周波数の描画
        for d in analyzed_data:
            local_t = t - d["offset"] 
            if 0 <= local_t <= d["duration"]:
                idx = int(local_t * d["sr"] / 512)
                if idx < d["D"].shape[1]:
                    spec = d["D"][:, idx]
                    db = librosa.amplitude_to_db(spec, ref=(d["global_max"] if normalize else 1.0))
                    if smooth > 0: db = gaussian_filter1d(db, sigma=smooth)
                    
                    ax_s.plot(d["freqs"], db, color=d["color"], lw=2.0)
                    ax_s.fill_between(d["freqs"], db, -80, color=d["color"], alpha=0.15)
                    cur_lines.append({"f": d["freqs"], "db": db, "c": d["color"]})
        
        # グラフの見た目調整
        ax_s.set_xscale('log')
        ax_s.set_xlim([20, 20000])
        ax_s.set_ylim([-80, 0])
        ax_s.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
        ax_s.set_xticklabels(['20', '50', '100', '200', '500', '1k', '2k', '5k', '10k', '20k'], color='white')
        ax_s.minorticks_off() 
        ax_s.grid(True, which="major", ls="--", alpha=0.2)
        
        ax_s.set_facecolor('#0e1117')
        fig_s.patch.set_facecolor('#0e1117')
        
        return fig_w, fig_s, cur_lines

   # ==========================================
    # 5. アニメーションと表示エリア
    # ==========================================
    selected_time = st.slider("⏱️ SEEK POSITION (再生開始位置)", 0.0, float(max_end_time), 0.0, step=0.1)
    
    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        play_btn = st.button("▶️ PLAY (ここから再生)")
    with col2:
        # ストップボタン（押すと処理が中断され、画面がリロードされて止まる）
        stop_btn = st.button("⏹️ STOP (停止)") 
    
    # グラフ描画と音声用の空のコンテナを用意
    wave_area = st.empty()
    spec_area = st.empty()
    audio_area = st.empty() 

    if play_btn:
        # 🌟 修正1: スライダーの位置(selected_time)から音声を切り出して再生
        start_sample = int(selected_time * target_sr)
        mixed_y_slice = mixed_y[start_sample:]
        
        buf_slice = io.BytesIO()
        sf.write(buf_slice, mixed_y_slice, target_sr, format='WAV')
        audio_slice_b64 = base64.b64encode(buf_slice.getvalue()).decode()
        
        # 🌟 修正2: 毎回確実に再生されるようにランダムな数値を混ぜてHTMLを生成
        with audio_area:
            st.components.v1.html(f'<audio autoplay><source src="data:audio/wav;base64,{audio_slice_b64}" type="audio/wav"></audio><div style="display:none;">{time.time()}</div>', height=0)
        
        start_at = time.time()
        
        # 🌟 修正3: スライダーの位置からループを開始する
        for t in np.arange(selected_time, max_end_time, 0.1): 
            elapsed = time.time() - start_at
            current_t = selected_time + elapsed
            if current_t > max_end_time: break

            fw, fs, cl = draw_plots(current_t)
            wave_area.pyplot(fw)
            spec_area.pyplot(fs)
            plt.close(fw); plt.close(fs)
            
        # 再生が終わったら音声をクリア
        audio_area.empty()
        
    else:
        # スライダーの位置でグラフを表示 (停止中)
        fw, fs, cl = draw_plots(selected_time)
        wave_area.pyplot(fw)
        spec_area.pyplot(fs)
        st.session_state.current_lines = cl
        plt.close(fw); plt.close(fs)
        
        # 普段は音声を消去しておく
        audio_area.empty()