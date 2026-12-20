
import cv2

image = cv2.imread("visual/samples/test_french.jpg")

if image is None:
    raise FileNotFoundError("Image not found.")

height, width = image.shape[:2]

# Crop the central sign using proportional coordinates
sign = image[
    int(height * 0.22):int(height * 0.87),
    int(width * 0.19):int(width * 0.75)
]

# Enlarge the sign
sign = cv2.resize(
    sign,
    None,
    fx=2,
    fy=2,
    interpolation=cv2.INTER_CUBIC
)

cv2.imwrite(
    "visual/samples/test_french_crop.png",
    sign
)

print("Sign crop created successfully!")
