import cv2
from src.note_detector import detect_note
# Load images
img1 = cv2.imread("reference/500_reference.jpg")
img2 = cv2.imread("dataset/test/test1.jpg")

# Detect the note
img1 = detect_note(img1)
img2 = detect_note(img2)

# Save the detected note
cv2.imwrite("results/10_detected_reference.jpg", img1)
cv2.imwrite("results/11_detected_test.jpg", img2)
# Resize
img1 = cv2.resize(img1, (800,400))
img2 = cv2.resize(img2, (800,400))

# Convert to grayscale
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# ORB detector
orb = cv2.ORB_create(nfeatures=1000)

# Detect features
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

# BF Matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

matches = bf.match(des1, des2)

# Sort matches by distance (smaller is better)
matches = sorted(matches, key=lambda x: x.distance)

# Keep only good matches
good_matches = [m for m in matches if m.distance < 80]

# Sort matches
matches = sorted(matches, key=lambda x: x.distance)
similarity = (len(good_matches) / max(len(kp1), len(kp2))) * 100

print("Reference Features :", len(kp1))
print("Test Features      :", len(kp2))
print("Total Matches      :", len(matches))
print("Similarity Score   : {:.2f}%".format(similarity))

# Decision
if similarity >= 25:
    print("✅ Result : LIKELY GENUINE")
else:
    print("❌ Result : SUSPICIOUS / POSSIBLY FAKE")
# Draw best 50 matches
matched = cv2.drawMatches(
    img1, kp1,
    img2, kp2,
    good_matches[:50],
    None,
    flags=2
)

cv2.imwrite("results/7_matches.jpg", matched)

similarity = (len(matches) / max(len(kp1), len(kp2))) * 100

print("Reference Features :", len(kp1))
print("Test Features      :", len(kp2))
print("Total Matches      :", len(matches))
print("Similarity Score   : {:.2f}%".format(similarity))

if similarity >=25:
    print("Result : LIKELY GENUINE")
else:
    print("Result : SUSPICIOUS / POSSIBLY FAKE")