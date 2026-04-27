import streamlit as st
import cv2
import numpy as np
from PIL import Image

# ページの設定
st.set_page_config(page_title="手書き円 スコアテスター", layout="centered")

st.title("🔴 手書き円 スコアテスター")
st.write("ホワイトボードなどに描いた「黒い円」を撮影してください。")

# --- UI部：カメラ入力 ---
img_file = st.camera_input("円を撮影")

# --- 画像処理・採点ロジック部 ---
def process_and_score(img_array):
    # 1. OpenCV用のBGR形式に変換
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # 2. 【重要】ホワイトボードから黒線を抽出する処理
    # グレースケール化
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 照明ムラ対策：適応的閾値処理 (Adaptive Thresholding)
    # 局所的な周りの明るさに合わせて閾値を自動調整し、線を浮き上がらせる
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # ノイズ除去（小さな点々を消す）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary_clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # 3. 輪郭抽出
    contours, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None, None, None
        
    # 一番大きい輪郭（＝描かれた円）を取得
    contour = max(contours, key=cv2.contourArea)
    
    # あまりに小さい輪郭は無視（ノイズ対策）
    if cv2.contourArea(contour) < 500:
        return None, None, None

    # --- 採点計算 ---
    # a. 円形度 (形状のガタつき)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
    
    # b. 半径のバランス (楕円っぽさ)
    M = cv2.moments(contour)
    if M["m00"] == 0: return None, None, None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    
    distances = []
    for p in contour:
        dx = p[0][0] - cx
        dy = p[0][1] - cy
        distances.append(np.sqrt(dx**2 + dy**2))
    
    dist_array = np.array(distances)
    mean_dist = np.mean(dist_array)
    std_dev = np.std(dist_array)
    
    # バランススコア (標準偏差が小さいほど高得点)
    balance_score = max(0, 1.0 - (std_dev / mean_dist if mean_dist > 0 else 1))

    # --- 総合スコア化 (100点満点) ---
    # 円形度(ガタつき) 70% + バランス(歪み) 30% の配分（手書きに厳しめ）
    raw_score = (circularity * 70) + (balance_score * 30)
    
    # 甘め補正（手書きで100点は不可能に近いため）
    final_score = min(100, raw_score * 1.15)
    
    # 結果画像（抽出した線に緑の枠を描画）
    res_img = img_array.copy()
    cv2.drawContours(res_img, [contour], -1, (0, 255, 0), 3)
    # 中心点も描画
    cv2.circle(res_img, (cx, cy), 5, (255, 0, 0), -1)

    return round(final_score, 1), res_img, binary_clean

# --- 結果表示部 ---
if img_file is not None:
    # 画像の読み込み
    image = Image.open(img_file)
    img_array = np.array(image)
    
    with st.spinner('採点中...'):
        score, result_img, binary_img = process_and_score(img_array)
    
    if score is not None:
        st.subheader(f"あなたの円スコア")
        
        # スコアに応じた演出
        if score >= 90:
            st.balloons()
            st.success(f"🏆 {score} 点 / 100 点 (Perfect!)")
        elif score >= 75:
            st.info(f"👍 {score} 点 / 100 点 (Good!)")
        else:
            st.warning(f"🙃 {score} 点 / 100 点 (Keep trying!)")
            
        # 結果画像の表示
        st.image(result_img, caption="検出された円（緑）と中心（青）", use_column_width=True)
        
        # (デバッグ用) 実際に抽出された白黒画像を見せる
        with st.expander("内部で抽出された線を見る（デバッグ用）"):
            st.image(binary_img, caption="抽出された黒線部分", use_column_width=True)
            
    else:
        st.error("黒い円が検出できませんでした。はっきりと描いて、真上から撮影してください。")
