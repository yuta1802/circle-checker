import streamlit as st
import cv2
import numpy as np
from PIL import Image

# ページ設定
st.set_page_config(page_title="手書き円スコア - 完全版", layout="centered")

st.title("🔴 ホワイトボード円スコア")
st.write("黒いマーカーで描いた円を、カメラで撮影してください。")

# --- 画像処理関数 ---
def analyze_circle(img_array):
    # 1. OpenCV形式へ変換 (RGB -> BGR)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # 2. グレースケールと強力なノイズ除去
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # メディアンフィルタでホワイトボードの小さな汚れやノイズを消す
    blurred = cv2.medianBlur(gray, 7)
    
    # 3. 適応的閾値処理（照明ムラへの対策）
    # 黒い線を抽出するために binary_inv を使用
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 21, 10
    )
    
    # 4. 線の途切れを結合（クロージング処理）
    # 5x5のカーネルで線を少し太らせてから戻すことで、カスレを埋める
    kernel = np.ones((5, 5), np.uint8)
    binary_fixed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # 5. 輪郭抽出
    contours, _ = cv2.findContours(binary_fixed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # 一番面積が大きいものを「描いた円」とみなす
    target_contour = max(contours, key=cv2.contourArea)
    
    # あまりに小さいものは無視
    if cv2.contourArea(target_contour) < 1000:
        return None

    # --- 採点ロジック ---
    # A. 形状の滑らかさ (Circularity)
    area = cv2.contourArea(target_contour)
    perimeter = cv2.arcLength(target_contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
    
    # B. 歪みの少なさ (中心からの距離の一定性)
    M = cv2.moments(target_contour)
    if M["m00"] == 0: return None
    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
    
    dists = [np.sqrt((p[0][0]-cx)**2 + (p[0][1]-cy)**2) for p in target_contour]
    mean_dist = np.mean(dists)
    std_dev = np.std(dists)
    balance_score = max(0, 1.0 - (std_dev / mean_dist))

    # 総合得点計算 (甘め補正込)
    total = ((circularity * 0.7) + (balance_score * 0.3)) * 115
    final_score = min(100.0, total)
    
    # 結果画像の描画
    res_img = img_array.copy()
    cv2.drawContours(res_img, [target_contour], -1, (0, 255, 0), 5) # 緑の線
    cv2.circle(res_img, (cx, cy), 8, (255, 0, 0), -1) # 青い中心点
    
    return {
        "score": round(final_score, 1),
        "image": res_img,
        "debug": binary_fixed,
        "metrics": {"circularity": circularity, "balance": balance_score}
    }

# --- UIセクション ---
img_file = st.camera_input("円を撮る")

if img_file:
    raw_img = np.array(Image.open(img_file))
    result = analyze_circle(raw_img)
    
    if result:
        st.subheader(f"スコア: {result['score']} 点")
        
        # 演出
        if result['score'] >= 90:
            st.balloons()
            st.success("完璧です！神の円です。")
        elif result['score'] >= 70:
            st.info("上手ですね！もう少しで完璧です。")
        else:
            st.warning("少し歪んでいるかも？もう一度挑戦！")
            
        st.image(result['image'], caption="解析結果")
        
        with st.expander("詳細データ（デバッグ用）"):
            st.write(f"円形度: {result['metrics']['circularity']:.3f}")
            st.write(f"バランス: {result['metrics']['balance']:.3f}")
            st.image(result['debug'], caption="システムが見ている白黒画像")
    else:
        st.error("円を認識できませんでした。以下の点を確認してください：")
        st.markdown("""
        - **もっとはっきり描く**: 線が細すぎたり薄すぎたりしませんか？
        - **反射を避ける**: ホワイトボードに光が反射して線が消えていませんか？
        - **余計なものを入れない**: 周りの文字や枠が入らないようにズームしてください。
        """)
