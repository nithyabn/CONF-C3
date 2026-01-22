
import cv2,os
import warnings,sys,os
if not sys.warnoptions:
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore" # Also affect subprocesses
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').disabled = True
import warnings
warnings.filterwarnings("ignore")
from scipy.signal import wiener
from skimage import color, restoration
from scipy.signal import convolve2d
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pandas as pd, numpy as np
from keras.applications.vgg19 import preprocess_input, VGG19 as CNN
from keras.models import Model
rn=0
from numpy import copy as arr
from numpy import argmax as ar_
from keras.layers import Dense, Conv2D, MaxPooling2D,SimpleRNN
from keras.preprocessing import image
from other.Confusion_matrix import *
import argparse
import numpy as np
# from FCM import FCM
import cv2
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import jaccard_score,accuracy_score
from deep_joint_segmentation import deep_joint_based_image_segmentation,conv_deep_joint_based_image_segmentation

# from shapely.geometry import Polygon
def kmeans_seg(x):
    kmeans = KMeans(n_clusters=4)
    x=x.reshape(-1,1)
    a = kmeans.fit(x)
    centroids = kmeans.cluster_centers_
    labels = kmeans.labels_
    km_ot = labels.reshape(gray.shape[0],gray.shape[0])
    return km_ot

#
#
# # dl_csv = pd.read_csv('Database/DL_info.csv')
# path_gt = dl_csv['File_name'].values
# bc = dl_csv['Measurement_coordinates'].values
# les_type = dl_csv['Coarse_lesion_type'].values
# non_lesion = [i for i, value in enumerate(les_type.flatten()) if value == -1]
# lesion = [i for i, value in enumerate(les_type.flatten()) if value == 4]
#
# path_gt_ = []  # 24203
# path_gt_n = [path_gt[non_lesion[i]] for i in range(len(non_lesion))]
# path_gt_a = [path_gt[lesion[i]] for i in range(len(lesion))]
# path_gt_.extend(path_gt_n)
# path_gt_.extend(path_gt_a)
#
# path_gt_nm, path_gt_png = [], []
# for hh in range(len(path_gt)):
#     path_gt_nm.append('_'.join(path_gt[hh].split('.')[-2].split('_')[:-1]))
#     path_gt_png.append(path_gt[hh])
# path_gt_nm_lst_n, path_gt_png_lst_n, path_gt_nm_lst_a, path_gt_png_lst_a = [], [], [], []
# for u in range(len(lesion)):
#     path_gt_nm_lst_a.append(path_gt_nm[lesion[u]])  # abnormal
#     path_gt_png_lst_a.append(path_gt_png[lesion[u]])  # abnormal
#     # for u in range(len(non_lesion)):
#     path_gt_nm_lst_n.append(path_gt_nm[non_lesion[u]])  # normal
#     path_gt_png_lst_n.append(path_gt_png[non_lesion[u]])  # normal
#
# path_gt_png_fin = np.concatenate((path_gt_png_lst_n, path_gt_png_lst_a))
# path_gt_nm_fin = np.concatenate((path_gt_nm_lst_n, path_gt_nm_lst_a))
# fin_feat = np.zeros([len(path_gt_png_fin), 627])  # 2568*627


def jaccard_dice_acc(db):
    def jagard_coeff(a, b, c, d,e):
        methods = [b, c, d, e]
        gt = a
        methd,methd_ac = [],[]
        for jj, method in enumerate(methods):
            img ,im_ac= [],[]
            for ii, i in enumerate(method):
                true = gt.copy()
                true = true[ii]
                pred = i
                score = jaccard_score(true.flatten(), pred.flatten(), average="micro")
                ac_score = accuracy_score(true.flatten(), pred.flatten())
                img.append(score)
                im_ac.append(ac_score)
            methd.append(img)
            methd_ac.append(im_ac)
        if rn==1:
            np.save('saved data/jaccard',methd)
            np.save('saved data/seg_acc',methd_ac)



    def dice_coeff( a, b, c, d,e):
        methods = [b, c, d,e]
        gt=a
        methd = []
        for jj, method in enumerate(methods):
            img = []
            for ii, i in enumerate(method):
                    true = gt.copy()
                    true=true[ii]
                    pred=i
                    k = 255
                    intersection = np.sum(pred[true == k]) * 2.0
                    dice = intersection / (np.sum(pred) + np.sum(true))
                    img.append(dice)
            methd.append(img)
        if rn==1:np.save('saved data/dice', methd)



    if rn == 1:
        i1, i2, i3, i4, i5 = np.load('saved data/i1.npy'), np.load('saved data/i2.npy'), np.load(
            'saved data/i3.npy'), np.load('saved data/i4.npy'), np.load('saved data/i5.npy')

        dice_coeff(i1,i2,i3,i4,i5)
        jagard_coeff(i1,i2,i3,i4,i5)


    dja = np.load('saved data/seg_ot_dja'+str(db)+'.npy')
    mtd = ['kmeans', 'fcm', 'conventional DJ', 'proposed DJ']
    name2 = ['dice', 'jaccard', 'segmentation accuracy']
    df2 = pd.DataFrame(dja, columns=mtd, index=name2)
    print(df2)



def preprocessing(im):
    #  # apply guassian blur on src image
    pp_img = cv2.GaussianBlur(im,(5,5),cv2.BORDER_DEFAULT)
    return pp_img

def trimmed_mean(data, percent):
    """
    Calculate the trimmed mean of a dataset, given the data and the percentage of observations to trim from each end.
    """
    # Calculate the number of observations to trim from each end
    trim_size = int(len(data) * percent / 100.0)

    # Sort the data
    sorted_data = np.sort(data)

    # Trim the data
    trimmed_data = sorted_data[trim_size:-trim_size]

    # Calculate the mean of the trimmed data
    mean = np.mean(trimmed_data)
    tmdata =data/mean
    return tmdata

def weighted_median(data, weights):
    data,weights=data.flatten()  ,data.flatten()

    """
    Calculate the weighted median of a dataset, given the data and their weights.
    """
    # Sort the data and their weights
    sorted_data, sorted_weights = zip(*sorted(zip(data, weights)))

    # Calculate the cumulative weights
    cumulative_weights = np.cumsum(sorted_weights)

    # Find the index of the median value
    median_index = np.searchsorted(cumulative_weights, 0.5 * cumulative_weights[-1])

    # If the number of observations is odd, return the median value
    if len(data) % 2 == 1:
        return sorted_data[median_index]
    # If the number of observations is even, interpolate between the two median values
    else:
        left_median_index = median_index - 1
        right_median_index = median_index
        left_median_weight = cumulative_weights[left_median_index]
        right_median_weight = cumulative_weights[right_median_index]
        median_weight = 0.5 * cumulative_weights[-1]
        if left_median_weight == median_weight:
            return (sorted_data[left_median_index] + sorted_data[right_median_index]) / 2.0
        else:
            return sorted_data[right_median_index]

def preprocessing_improvedwiener(im):
    def impwiener(im, mysize=None, noise=None):
        from scipy.signal import correlate
        """
        Perform a Wiener filter on an N-dimensional array.

        Apply a Wiener filter to the N-dimensional array `im`.

        Parameters
        ----------
        im : ndarray
            An N-dimensional array.
        mysize : int or array_like, optional
            A scalar or an N-length list giving the size of the Wiener filter
            window in each dimension.  Elements of mysize should be odd.
            If mysize is a scalar, then this scalar is used as the size
            in each dimension.
        noise : float, optional
            The noise-power to use. If None, then noise is estimated as the
            average of the local variance of the input.

        Returns
        -------
        out : ndarray
            Wiener filtered result with the same shape as `im`.

        Examples
        --------


        >>> from scipy.misc import face
        >>> from scipy.signal.signaltools import wiener
        >>> import matplotlib.pyplot as plt
        >>> import numpy as np
        >>> rng = np.random.default_rng()
        >>> img = rng.random((40, 40))    #Create a random image
        >>> filtered_img = wiener(img, (5, 5))  #Filter the image
        >>> f, (plot1, plot2) = plt.subplots(1, 2)
        >>> plot1.imshow(img)
        >>> plot2.imshow(filtered_img)
        >>> plt.show()

        Notes
        -----
        This implementation is similar to wiener2 in Matlab/Octave.
        For more details see [1]_

        References
        ----------
        .. [1] Lim, Jae S., Two-Dimensional Signal and Image Processing,
               Englewood Cliffs, NJ, Prentice Hall, 1990, p. 548.


        """
        im = np.asarray(im)
        Img = im.copy()
        im = color.rgb2gray(Img)
        log = 1
        if mysize is None:
            mysize = [3] * im.ndim
        mysize = np.asarray(mysize)
        if mysize.shape == ():
            mysize = np.repeat(mysize.item(), im.ndim)

        # Estimate the local mean
        lMean = correlate(im, np.ones(mysize), 'same') / np.prod(mysize, axis=0)

        ########  improved weiner filter #########
        # ... compute average mean by trimmed mean  ...#
        wi, _ = np.random.uniform(0, 1, size=im.shape), lMean
        Tmean =trimmed_mean(im,10)
        # Gu = (np.exp(np.sum(wi * np.log(im), axis=0)) / np.sum(wi))
        # Gmean = (np.exp(correlate(wi * log * (im), np.ones(mysize), 'same') / correlate(wi, np.ones(mysize), 'same')))
        # Gmean = Gmean.astype('uint8')
        # Estimate the local variance
        # lVar = (correlate(im ** 2, np.ones(mysize), 'same') / np.prod(mysize, axis=0) - lMean ** 2)

        # ... find variance  ...#
        lVar = (correlate(im ** 2, np.ones(mysize), 'same') /
                np.prod(mysize, axis=0) - Tmean ** 2)

        # ... generate new pixel using median u1 ...#

        # def calmedian(i, j):
        #     return j * np.median(j, axis=0)

        MDn = weighted_median(im, wi) #########
        # Estimate the noise power if needed.
        if noise is None:
            noise = np.mean(np.ravel(lVar), axis=0)
        res = (im - MDn)
        res *= (1 - noise / lVar).astype('uint8')
        res += MDn
        out = np.where(lVar < noise, lMean, res)
        psf = np.ones((3, 3)) / 5
        img = convolve2d(im, psf, 'same')
        img += 0.1 * img.std() * np.random.standard_normal(img.shape)
        out_ = restoration.wiener(img, psf, 5)
        out = (out_ * 255).astype('uint8')
        return out
    # if rn is True:from impscipy.signal import wiener as impwiener
    # im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    pp_img = impwiener(im,(1,1))
    return pp_img

def cpxl(im1, xc, yc):
    seg_im = im1.copy()
    idex = seg_im[int(xc[0]), int(yc[0])]
    seg_im[seg_im == idex] = 1
    seg_im[seg_im != 1] = 0

    if np.mean(seg_im) == 0:
        seg_im = im1.copy()
        seg_im[seg_im == idex] = 0
        seg_im[seg_im != 0] = 1
    return seg_im

# filefullpath='Database//Images_png_01//Images_png//000016_01_01//008.png'
#
# p1='Database//Images_png_01//Images_png//000016_01_01//008.png'
# p2='Database//Images_png_01//Images_png//000016_02_01//253.png'
# p3='Database//Images_png_01//Images_png//000026_05_01//274.png'
# p4='Database//Images_png_01//Images_png//000026_05_02//056.png'
# p5='Database//Images_png_01//Images_png//000046_01_01//044.png'
# abn=[p1,p2,p3,p4,p5]
#
# n1='Database//Images_png_01//Images_png//000003_01_01//016.png'
# n2='Database//Images_png_01//Images_png//000005_01_01//052.png'
# n3='Database//Images_png_01//Images_png//000006_02_01//062.png'
# n4='Database//Images_png_01//Images_png//000007_01_01//173.png'
# n5='Database//Images_png_01//Images_png//000007_02_01//073.png'
# nor=[n1,n2,n3,n4,n5]
#

#
# imgl=[]
# imgl.extend(abn)
# imgl.extend(nor)
def birch_segmentation(pp_im):
    X=cv2.resize(pp_im,(128,128))
    from sklearn.cluster import Birch
    im = X.flatten().reshape(-1, 1)
    model = Birch(n_clusters=3)
    model.fit(im)
    pred_labels = model.predict(im)
    seg = pred_labels.reshape(pp_im.shape[0], pp_im.shape[1])
    return seg

# for p in range(len(abn)):

#     im = cv2.imread(abn[p])
#     imgl.append(im)
# for p in range(len(nor)):
#     im = cv2.imread(nor[p])
#     imgl.append(im)
# np.save('saved data/oimg',imgl)

import sys
import os
from os import listdir
from os.path import isfile, join
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
# from utils import makedirs



import numpy as np
from scipy.linalg import norm
from scipy.spatial.distance import cdist

def reyi_entropy(labels):
    n_labels = len(labels)
    if n_labels <= 1:
        return 0
    counts = np.bincount(labels)
    probs = counts[np.nonzero(counts)] / n_labels
    n_classes = len(probs)
    if n_classes <= 1:
        return 0
    return - np.sum(probs * np.log(probs)) / np.log(n_classes)

class FCM:
    def __init__(self, n_clusters=10, max_iter=150, m=2, error=1e-5, random_state=42):
        self.u, self.centers = None, None
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.m = m
        self.error = error
        self.random_state = random_state

    def fit(self, X):
        N = X.shape[0]
        C = self.n_clusters
        centers = []

        # u = np.random.dirichlet(np.ones(C), size=N)
        r = np.random.RandomState(self.random_state)
        u = r.rand(N,C)

        u = u / np.tile(u.sum(axis=1)[np.newaxis].T,C)

        iteration = 0
        while iteration < self.max_iter:
            u2 = u.copy()

            centers = self.next_centers(X, u)
            u = self.next_u(X, centers)
            iteration += 1

            # Stopping rule
            if norm(u - u2) < self.error:
                break

        self.u = u
        self.centers = centers
        return self

    def next_centers(self, X, u):
        um = u ** self.m
        return (X.T @ um / np.sum(um, axis=0)).T

    def next_u(self, X, centers):
        return self._predict(X, centers)

    def _predict(self, X, centers):
        power = float(2 / (self.m - 1))
        temp = cdist(X, centers) ** power
        # alpha=reyi_entropy(temp)
        denominator_ = temp.reshape((X.shape[0], 1, -1)).repeat(temp.shape[-1], axis=1)
        denominator_ = temp[:, :, np.newaxis] / denominator_

        return 1 / denominator_.sum(2)

    def predict(self, X):
        if len(X.shape) == 1:
            X = np.expand_dims(X, axis=0)

        u = self._predict(X, self.centers)
        return np.argmax(u, axis=-1)

def preprocessing_wienerc(im):
    try:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)  # convert to gray scale image
        pp_img = wiener(im, (3,3))
    except:pp_img = wiener(im,(3,3))
    return pp_img.astype('uint8')

#
# db=1
# DB_path = ['Database//DB'+str(db)]
# casepath = os.path.join(os.path.curdir, DB_path[0])
# cases_all = [f for f in os.listdir(casepath) if ~os.path.isfile(os.path.join(casepath, f))]
# cases_all.sort()
#
# seg_fin,inp_fin=[],[]
# fin_path=[]
# for k in range(len(cases_all)):
#     casepath_1 = os.path.join(os.path.curdir, DB_path[0],cases_all[k])
#     cases_all_1 = [f for f in os.listdir(casepath_1) if ~os.path.isfile(os.path.join(casepath_1, f))]
#
#     for j in range(len(cases_all_1)):
#         print('j >>>',j)
#         casepath_2 = os.path.join(os.path.curdir, DB_path[0], cases_all[k],cases_all_1[j])
#         print('\n',casepath_2)
#         fin_path.append(casepath_2)
# # np.save('saved data/oimg_pth'+str(db)+'.npy',fin_path )

db=2
kkk=np.load('saved data/oimg_pth'+str(db)+'.npy') #path
ii=1
save_to='image_results/'
fl=[]
# im = cv2.imread(filefullpath)
# im=cv2.resize(im,(120,120))
i1,i2,i3,i4,i5=[],[],[],[],[]
for im1 in range(5):
    im = cv2.imread(kkk[im1]) #pth
    # im = kkk[im1]
    img_d = cv2.normalize(src=im, dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    gray =cv2.cvtColor(img_d,cv2.COLOR_BGR2GRAY)
    ret4, th4 = cv2.threshold(gray, 146, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    i1.append(th4)
    plt.figure(1)
    plt.imshow(img_d)
    plt.axis('off')
    # plt.savefig(save_to +'/'+ 'db'+str(db) +'/'+str(ii) + '_input '+ '.png', dpi=800)
    # plt.title('Input Image')


    # ------------------------ STEP1: Pre-procesing: conv filter----------------------#
    # wiener filter #
    iim_c = preprocessing_wienerc(im)
    iim = preprocessing_improvedwiener(im)
    plt.figure(2)
    plt.imshow(iim_c)
    # plt.axis('off')
    # plt.savefig(save_to +'/'+ 'db'+str(db) +'/'+str(ii) + '_wiener preprocess ' + '.png', dpi=800)
    # # plt.title('convPreprocessed Image')
    #
    # plt.figure(3)
    # plt.imshow(iim)
    # plt.axis('off')
    # plt.savefig(save_to +'/'+ 'db'+str(db) +'/'+str(ii) + '_imp wiener preprocess ' + '.png', dpi=800)
    # plt.title('Preprocessed Image')

    ############ kmeans ########
    km_ot= kmeans_seg(img_d[:,:,0])
    plt.figure(4)
    plt.imshow(km_ot)
    plt.axis('off')
    plt.savefig(save_to +'/'+ 'db'+str(db) +'/'+str(ii) + '_kmeans ' + '.png', dpi=800)
    # plt.title('kmeans Image')

    # ------------------------ STEP2: improved deep fuzzy clustering----------------------#
    def conv_dfc(pp_im):
        F1 = FCM(n_clusters=4)
        X = pp_im.flatten()
        X = X.reshape(-1, 1)
        F1.fit(X)
        fcm_centers = F1.centers
        fcm_labels = F1.u.argmax(axis=1)
        fcm_ot = fcm_labels.reshape(pp_im.shape[0], pp_im.shape[1])
        return fcm_ot


    fcm_im = conv_dfc(gray)
    plt.figure(5)
    plt.imshow(fcm_im, cmap='gray')
    plt.axis('off')
    plt.savefig(save_to +'/'+ 'db'+str(db) +'/'+str(ii) + '_fcm ' + '.png', dpi=800)
    # plt.title('fcm Image')
    #
    Cseg = conv_deep_joint_based_image_segmentation(im,iim)
    plt.figure(4)
    plt.imshow(Cseg,cmap='gray')
    plt.axis('off')
    plt.savefig(save_to +'/'+ 'db'+str(db) +'/'+str(ii) +'_conv DJ ' + '.png', dpi=800)
    # # plt.title('conventional Image')

    seg = deep_joint_based_image_segmentation(im,iim)
    # seg[seg > 0] = 1
    # seg_out = seg * gray
    # 128
    plt.figure(5)
    plt.imshow(seg,cmap='gray')
    plt.axis('off')
    plt.savefig(save_to +'/'+ 'db'+str(db) +'/'+str(ii) + '_proposed segmented DJ ' + '.png', dpi=800)
    # plt.title('improved DJ Image')
    plt.close()
    ii+=1

# np.save('saved data/i1',i1)
# np.save('saved data/i2',i2)
# np.save('saved data/i3',i3)
# np.save('saved data/i4',i4)
# np.save('saved data/i5',i5)

for ii in range(1, 7):
    jaccard_dice_acc(ii)
        # plt.title('proposed segmented Image')
        # # Coordinates of rectangle vertices
        # # in clockwise order
        #
        # F1=improved_FCM.FCM(n_clusters=2)
        # X=pp_im.flatten()
        # X= X.reshape(-1,1)
        # F1.fit(X)
        # fcm_centers = F1.centers
        # fcm_labels = F1.u.argmax(axis=1)
        # fcm_ot =fcm_labels.reshape(512,512)
        # i3.append(fcm_ot)
        #
        # plt.figure(4)
        # plt.imshow(fcm_ot,cmap='gray')
        # plt.axis('off')
        # # plt.savefig(save_to + str(ii) + '_conventional segmented ' + '.png', dpi=800)
        # plt.title('conventional segmented Image')
        #
        #
        # def neighbourhood(image, x, y):
        #     # Save the neighbourhood pixel's values in a dictionary
        #     neighbour_region_numbers = {}
        #     for i in range(-1, 2):
        #         for j in range(-1, 2):
        #             if (i == 0 and j == 0):
        #                 continue
        #             if (x + i < 0 or y + j < 0):  # If coordinates out of image range, skip
        #                 continue
        #             if (x + i >= image.shape[0] or y + j >= image.shape[1]):  # If coordinates out of image range, skip
        #                 continue
        #             if (neighbour_region_numbers.get(image[x + i][y + j]) == None):
        #                 neighbour_region_numbers[
        #                     image[x + i][y + j]] = 1  # Create entry in dictionary if not already present
        #             else:
        #                 neighbour_region_numbers[
        #                     image[x + i][y + j]] += 1  # Increase count in dictionary if already present
        #
        #     # Remove the key - 0 if exists
        #     if neighbour_region_numbers.get(0) != None:
        #         del neighbour_region_numbers[0]
        #
        #     # Get the keys of the dictionary
        #     keys = list(neighbour_region_numbers)
        #
        #     # Sort the keys for ease of checking
        #     keys.sort()
        #
        #     if (keys[0] == -1):
        #         if (len(keys) == 1):  # Separate region
        #             return -1
        #         elif (len(keys) == 2):  # Part of another region
        #             return keys[1]
        #         else:  # Watershed
        #             return 0
        #     else:
        #         if (len(keys) == 1):  # Part of another region
        #             return keys[0]
        #         else:  # Watershed
        #             return 0
        # def watershed_segmentation(image):
        #     # Create a list of pixel intensities along with their coordinates
        #     intensity_list = []
        #     for x in range(image.shape[0]):
        #         for y in range(image.shape[1]):
        #             # Append the tuple (pixel_intensity, xy-coord) to the end of the list
        #             intensity_list.append((image[x][y], (x, y)))
        #
        #     # Sort the list with respect to their pixel intensities, in ascending order
        #     intensity_list.sort()
        #
        #     # Create an empty segmented_image numpy ndarray initialized to -1's
        #     segmented_image = np.full(image.shape, -1, dtype=int)
        #
        #     # Iterate the intensity_list in ascending order and update the segmented image
        #     region_number = 0
        #     for i in range(len(intensity_list)):
        #         # Print iteration number in terminal for clarity
        #         sys.stdout.write("\rPixel {} of {}...".format(i, len(intensity_list)))
        #         sys.stdout.flush()
        #
        #         # Get the pixel intensity and the x,y coordinates
        #         intensity = intensity_list[i][0]
        #         x = intensity_list[i][1][0]
        #         y = intensity_list[i][1][1]
        #
        #         # Get the region number of the current pixel's region by checking its neighbouring pixels
        #         region_status = neighbourhood(segmented_image, x, y)
        #
        #         # Assign region number (or) watershed accordingly, at pixel (x, y) of the segmented image
        #         if (region_status == -1):  # Separate region
        #             region_number += 1
        #             segmented_image[x][y] = region_number
        #         elif (region_status == 0):  # Watershed
        #             segmented_image[x][y] = 0
        #         else:  # Part of another region
        #             segmented_image[x][y] = region_status
        #
        #     # Return the segmented image
        #     return segmented_image
        #
        # water_ot = watershed_segmentation(pp_im)
        # i4.append(water_ot)
        # plt.figure(5)
        # plt.imshow(water_ot,cmap='gray')
        # plt.axis('off')
        # # plt.savefig(save_to + str(ii) + '_watershed segmented ' + '.png', dpi=800)
        # plt.title('watershed segmented Image')
        #
        # km_ot= kmeans_seg(pp_im)
        # i5.append(km_ot)
        # plt.figure(6)
        # plt.imshow(km_ot, cmap='gray')
        # plt.axis('off')
        # # plt.savefig(save_to + str(ii) + '_kmeans segmented ' + '.png', dpi=800)
        # plt.title('kmeans segmented Image')

