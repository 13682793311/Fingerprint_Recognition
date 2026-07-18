import cv2
import numpy as np
from skimage import morphology
import math

from fingerprint.roi import (
    clean_ridge_map,
    estimate_fingerprint_roi,
    safe_feature_mask,
)


def median(img):
    # h, w, c = image.shape
    mean_img = np.zeros(shape=img.shape, dtype=np.float32)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            for k in range(img.shape[2]):
                mean_img[i][j][k] = np.mean(img[i:i+2,j:j+2,k])
    return mean_img


def direction_bw(img):
    # 灰度归一化
    # min = np.min(img)
    # max = np.max(img)
    # normalize_img = 255*((img-min)/(max-min))

    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    m, n = img.shape
    Im = np.zeros((m, n))
    for i in range(5, m-5):
        for j in range(5, n-5):
            sum1 = img[i][j-4] + img[i][j-2] + img[i][j+2] + img[i][j+4]
            sum2 = img[i - 2][j + 4] + img[i - 1][j + 2] + img[i + 1][j - 2] + img[i + 2][j - 4]
            sum3 = img[i - 2][j + 2] + img[i - 4][j + 4] + img[i + 2][j - 2] + img[i + 4][j - 4]
            sum4 = img[i - 2][j + 1] + img[i - 4][j + 2] + img[i + 2][j - 1] + img[i + 4][j - 2]
            sum5 = img[i - 2][j] + img[i - 4][j] + img[i + 2][j] + img[i + 4][j]
            sum6 = img[i - 4][j - 2] + img[i - 2][j - 1] + img[i + 2][j + 1] + img[i + 4][j + 2]
            sum7 = img[i - 4][j - 4] + img[i - 2][j - 2] + img[i + 2][j + 2] + img[i + 4][j + 4]
            sum8 = img[i - 2][j - 4] + img[i - 1][j - 2] + img[i + 1][j + 2] + img[i + 2][j + 4]
            sumi = [sum1, sum2, sum3, sum4, sum5, sum6, sum7, sum8]
            summax = np.max(sumi)
            summin = np.min(sumi)
            summ = np.sum(sumi)
            b = summ/8
            if summax + summin + 4*img[i][j] > 3*b:
                sumf = summin
            else:
                sumf = summax
            if sumf > b:
                Im[i][j] = 0
            else:
                Im[i][j] = 1
    # Im = np.uint8(Im)

    return Im


def feature_detect(img, valid_mask=None):
    feature_img = np.uint8(img)
    feature_img = cv2.cvtColor(feature_img, cv2.COLOR_GRAY2RGB)

    raw_feature_img = np.uint8(img)
    raw_feature_img = cv2.cvtColor(raw_feature_img, cv2.COLOR_GRAY2RGB)

    end_data = np.array([[0, 0, 0]])  # x, y, angle
    cross_data = np.array([[0, 0, 0]])  # x, y, angle

    '''
    终结点0度模板：
    000
    110
    000
    '''
    template_end = np.array([[[255, 255, 255], [0, 0, 255], [255, 255, 255]],  # 0
                             [[255, 255, 255], [255, 0, 255], [0, 255, 255]],  # 45
                             [[255, 255, 255], [255, 0, 255], [255, 0, 255]],  # 90
                             [[255, 255, 255], [255, 0, 255], [255, 255, 0]],  # 135
                             [[255, 255, 255], [255, 0, 0], [255, 255, 255]],  # 180
                             [[255, 255, 0], [255, 0, 255], [255, 255, 255]],  # 225
                             [[255, 0, 255], [255, 0, 255], [255, 255, 255]],  # 270
                             [[0, 255, 255], [255, 0, 255], [255, 255, 255]]]  # 315
                            )
    '''
    分叉点0度模板：
    010    001
    110    110
    010    001
    '''
    template_cross = np.array([[[255, 255, 0], [0, 0, 255], [255, 255, 0]],  # 0
                               [[255, 0, 255], [0, 0, 255], [255, 0, 255]],  # 0
                               [[0, 255, 0], [255, 0, 255], [0, 255, 255]],  # 45
                               [[0, 255, 0], [255, 0, 255], [255, 255, 0]],  # 45
                               [[255, 0, 255], [0, 0, 0], [255, 255, 255]],  # 90
                               [[255, 0, 255], [255, 0, 255], [0, 255, 0]],  # 90
                               [[0, 255, 255], [255, 0, 0], [255, 0, 255]],  # 135
                               [[255, 255, 0], [0, 0, 255], [255, 0, 255]],  # 135
                               [[255, 0, 255], [255, 0, 0], [255, 0, 255]],  # 180
                               [[255, 255, 255], [0, 0, 0], [255, 0, 255]],  # 180
                               [[0, 255, 255], [255, 0, 255], [0, 255, 0]],  # 225
                               [[255, 255, 0], [255, 0, 255], [0, 255, 0]],  # 225
                               [[0, 255, 0], [255, 0, 255], [255, 0, 255]],  # 270
                               [[0, 255, 255], [255, 0, 0], [0, 255, 255]],  # 270
                               [[255, 0, 255], [255, 0, 0], [0, 255, 255]],  # 315
                               [[255, 0, 255], [0, 0, 255], [255, 255, 0]],  # 315
                               ])
    m, n = img.shape
    for k in range(0, template_end.shape[0]):
        for i in range(1,m-1):
            for j in range(1,n-1):
                tempalte_match = abs(img[i-1:i+2, j-1:j+2]-template_end[k])
                tempalte_match = sum(sum(tempalte_match))
                if tempalte_match == 0 and (
                    valid_mask is None or bool(valid_mask[i, j])
                ):
                    if 10<i<m-10 and 10<j<n-10:
                        cv2.circle(feature_img, (j, i), 3, (0,0,255), 0)
                        end_data = np.r_[end_data, [[i,j,45*k]]]

    for k in range(0, template_cross.shape[0]):
        for i in range(1,m-1):
            for j in range(1,n-1):
                tempalte_match = abs(img[i-1:i+2, j-1:j+2]-template_cross[k])
                tempalte_match = sum(sum(tempalte_match))
                if tempalte_match == 0 and (
                    valid_mask is None or bool(valid_mask[i, j])
                ):
                    cv2.circle(feature_img, (j, i), 3, (0,255,0), 0)
                    cross_data = np.r_[cross_data, [[i, j, math.floor((k+1) / 2) * 45]]]

    feature_img = cv2.resize(
        feature_img, (m * 2, n * 2), interpolation=cv2.INTER_NEAREST
    )
    raw_feature_img = cv2.resize(
        raw_feature_img, (m * 2, n * 2), interpolation=cv2.INTER_NEAREST
    )

    end_data = np.delete(end_data, 0, axis=0)
    cross_data = np.delete(cross_data, 0, axis=0)
    return raw_feature_img, feature_img, end_data, cross_data


def process(img):
    img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
    # 均值滤波，滤波器大小为3*3
    median_img = median(img)
    roi = estimate_fingerprint_roi(img)
    processing_roi = safe_feature_mask(roi, margin=4)
    
    # 利用方向场，然后二值化
    dir_img = clean_ridge_map(
        direction_bw(median_img) > 0, processing_roi, min_size=10
    )

    # 提取脊线骨架
    skeleton_img_bw = morphology.skeletonize(dir_img)
    skeleton_img = np.where(skeleton_img_bw, 0, 255).astype(np.uint8)

    # 特征点提取
    # 原始骨架图、二级特征图、端点、分叉点
    valid_mask = safe_feature_mask(roi, margin=8)
    raw, feature_img, end_data, cross_data = feature_detect(
        skeleton_img, valid_mask=valid_mask
    )

    # 均值滤波、方向场与二值化、脊线骨架、二级特征图
    return (
        median_img,
        dir_img.astype(float),
        raw,
        feature_img,
        end_data,
        cross_data,
    )


if __name__ == '__main__':
    img = cv2.imread('img/fp.bmp')
    # feature_img = np.uint8(img)
    # feature_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    # m, n = img.shape
    show_img = cv2.resize(img, (160*2,160*2), interpolation=cv2.INTER_CUBIC)
    
    # 均值滤波、方向场与二值化、脊线骨架、二级特征
    median_img, dir_img, skeleton_img, feature_img, end_data, cross_data = process(img)
    
    # 将均值滤波后的图像由float转为int，再resize，保证显示正常
    median_img = np.uint8(median_img)
    median_img = cv2.resize(median_img, (160*2,160*2), interpolation=cv2.INTER_CUBIC)
    
    # cv2.imshow('img', show_img)
    # cv2.imshow('median_img', median_img)
    # cv2.imshow('dir_img', dir_img)
    # cv2.imshow('skeleton_img', skeleton_img)
    # cv2.imshow('feature_img', feature_img)
    # cv2.imwrite('save_img/img.jpg', show_img)
    # cv2.imwrite('save_img/median_img.jpg', median_img)
    # # cv2.imwrite('save_img/dir_img.bmp', dir_img)

    # cv2.imshow('dir_img', dir_img)
    # cv2.imwrite('save_img/skeleton_img.jpg', skeleton_img)
    # cv2.imwrite('save_img/feature_img.jpg', feature_img)
    print(end_data, cross_data)

    cv2.waitKey(0)
