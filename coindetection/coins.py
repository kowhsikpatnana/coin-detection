import cv2
import numpy as np

# ---- File paths ----
path = r'C:\vscodeml\coins.jpg'             # Input image
out_dir = r'C:\vscodeml'                    # Folder where you want to save results

# ---- Load image ----
img = cv2.imread(path)
if img is None:
    raise FileNotFoundError(f"Image not found at: {path}")
print("Loaded image shape:", img.shape)

# ---- Convert to grayscale ----
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imwrite(out_dir + '\\debug_gray.jpg', gray)

# ---- Blur to reduce noise ----
blur = cv2.GaussianBlur(gray, (7, 7), 0)
cv2.imwrite(out_dir + '\\debug_blur.jpg', blur)

# optional local preview
cv2.imshow("blur", blur)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ---- Threshold (coins are lighter than dark background, so use normal binary) ----
_, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cv2.imwrite(out_dir + '\\debug_thresh.jpg', th)

# ---- Remove small noise ----
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
clean = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=2)
cv2.imwrite(out_dir + '\\debug_clean.jpg', clean)

# ---- Find contours (robust unpacking for OpenCV versions) ----
cnts = cv2.findContours(clean.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = cnts[0] if len(cnts) == 2 else cnts[1]
print("Total contours found:", len(contours))

coin_count = 0
result = img.copy()

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 300:   # filter small objects (tweak for your image)
        continue

    perim = cv2.arcLength(cnt, True)
    if perim == 0:
        continue

    circularity = 4 * np.pi * (area / (perim * perim))
    if circularity < 0.5:   # roundness check (tweak if needed)
        continue

    coin_count += 1
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(result, f"{coin_count}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

print("Coins found:", coin_count)
cv2.imwrite(out_dir + '\\coins_detected.jpg', result)
print("Saved:", out_dir + '\\coins_detected.jpg')

# optional: show final result
# cv2.imshow("Detected Coins", result)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
 