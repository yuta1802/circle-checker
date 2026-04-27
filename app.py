import streamlit as st
import cv2
import numpy as np
from PIL import Image

# ページの設定
st.set_page_config(page_title="真円度テスター", layout="centered")

st.title("🔴 真円度測定アプリ")
st.write("カメラで撮影して、どれくらい「正円」に近いか測定します。")

def calculate_score(contour):
    """
    輪郭の円形度を総合的に評価するスコアを計算
    
    Args:
        contour: OpenCV の輪郭データ
    
    Returns:
        float: 0～100のスコア
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    
    # 1. 円形度によるスコア (0.0 ~ 1.0)
    circularity = (4 * np.pi * area) / (perimeter ** 2)
    
    # 2. 半径のばらつきによるスコア
    # 重心（中心）を求める
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return 0
    
    cx = M["m10"] / M["m00"]  # 浮動小数点で計算精度を保つ
    cy = M["m01"] / M["m00"]
    
    # 各点から中心までの距離（半径）を計算
    distances = []
    for p in contour:
        dx = p[0][0] - cx
        dy = p[0][1] - cy
        distances.append(np.sqrt(dx**2 + dy**2))
    
    dist_array = np.array(distances)
    mean_dist = np.mean(dist_array)
    
    if mean_dist == 0:
        return 0
    
    std_dev = np.std(dist_array)  # 半径の標準偏差
    
    # バラつきが少ないほど高スコア (1.0 - 変動係数)
    balance_score = max(0, 1.0 - (std_dev / mean_dist))
    
    # --- 総合スコアの算出 ---
    # 円形度(60%) + バランス(40%) の配分で計算
    # 両方とも 0～1 のスコアなので 100 を乗じて 0～100 スケールに変換
    total_score = (circularity * 0.6 + balance_score * 0.4) * 100 * 1.1
    
    # 手書きの場合、1.0（完璧）はほぼ無理なので少し甘めに補正
    final_score = min(100, total_score)
    
    return round(final_score, 1)

# スマホのカメラを起動するコンポーネント
img_file = st.camera_input("写真を撮る")

if img_file is not None:
    # 画像の読み込み
    image = Image.open(img_file)
    img_array = np.array(image)
    
    # 解析用の画像処理（OpenCV）
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # 二値化（背景と対象を分ける）
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 輪郭抽出
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        # 一番大きい輪郭を取得
        c = max(contours, key=cv2.contourArea)
        
        # 総合スコアを計算
        score = calculate_score(c)
        
        # 画面に結果を表示
        st.subheader("判定結果")
        st.metric(label="真円度スコア (100に近いほど正円)", value=f"{score}")
        
        # 輪郭を描画して確認用に表示
        res_img = img_array.copy()
        cv2.drawContours(res_img, [c], -1, (0, 255, 0), 5)
        st.image(res_img, caption="検出された輪郭")
        
        # スコアに応じたフィードバック
        if score >= 85:
            st.success("素晴らしい！ほぼ完璧な円です。")
        elif score >= 70:
            st.info("かなり円に近い形です。")
        else:
            st.warning("円形としては少し歪みがあります。")
    else:
        st.error("物体をうまく検出できませんでした。背景をシンプルにして撮り直してください。")
