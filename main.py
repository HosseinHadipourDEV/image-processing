import cv2 as cv
import numpy as np


def reduce_noise(img):
    # # کاهش نویز با استفاده از Non-Local Means
    h = 4
    h_for_color_components = 4
    template_window_size = 4
    searchWindowSize = 5
    # اعمال کاهش نویز
    de_noised_image = cv.fastNlMeansDenoisingColored(img, None, h, h_for_color_components, template_window_size, searchWindowSize)
    return de_noised_image


# def sharp(img):
#     # # تعریف کرنل برای شارپ کردن
#     sharpening_kernel = np.array([[0, -1, 0],
#                                 [-1, 5, -1],
#                                 [0, -1, 0]])
#     # # اعمال فیلتر شارپ کردن
#     sharpened_image = cv.filter2D(img, -1, sharpening_kernel)
#     return sharpened_image

def filter(img):
    bilateral_filtered_image = cv.bilateralFilter(img, 4, 20, 20)
    return bilateral_filtered_image

def clahe(img):
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)

    l, a, b = cv.split(lab)

    clahe = cv.createCLAHE(
        clipLimit=1.0,
        tileGridSize=(16, 16)
    )

    l = clahe.apply(l)

    result = cv.merge((l, a, b))

    result = cv.cvtColor(result, cv.COLOR_LAB2BGR)
    return result

img = cv.imread("2n.png" ,cv.IMREAD_UNCHANGED)
img = cv.cvtColor(img, cv.COLOR_BGRA2BGR)
print(img.shape)
print(img.dtype)


img_filter = filter(img)
reduce = reduce_noise(img_filter)
img_sharp = clahe(reduce)




cv.imshow("org", img)
cv.imshow("sharp", img_sharp)
cv.imwrite("2n_sharpN.png", img_sharp)
cv.waitKey(0)
cv.destroyAllWindows()