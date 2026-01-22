import pandas as pd, numpy as np
# from colorama import Fore, init
import matplotlib.pyplot as plt
from other.Confusion_matrix import *
import statistics,cv2
from matplotlib import style
style.use('seaborn-whitegrid')
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc,median_absolute_error
no,rn=(1-0.01685),0




def roc_plot_multi(y_test,y_score1,label,y,clr):
    plt.figure()
    for ii in range(len(y_score1)):
        y_score=y_score1[ii][:len(y_test)]
        # Binarize
        y_test = label_binarize(y_test, classes=[0, 1, 2, 3, 4])
        y_score = label_binarize(y_score, classes=[0, 1, 2, 3, 4])
        n_classes = y_test.shape[1]

        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        # plt.plot(fpr[2], tpr[2], label=label[ii] + '(area = %0.2f)' % roc_auc[2],color=clr[ii])
        plt.plot(fpr[2], tpr[2], label=label[ii] % roc_auc[2],color=clr[ii])

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver operating characteristic')
    plt.legend(loc="lower right")
    plt.savefig('Results/'+str(y)+'_roc.png')
    plt.show(block=False)

# def roc_plot(y_test,y_score1,label,y,clr):
#     plt.figure()
#     for ii in range(len(y_score1)):
#         y_score=y_score1[ii][:len(y_test)]
#
#         # Compute ROC curve and ROC area for each class
#         fpr = dict()
#         tpr = dict()
#         roc_auc = dict()
#         fpr[0], tpr[0], _ = roc_curve(y_test, y_score)
#         roc_auc[0] = auc(fpr[0], tpr[0])
#         # Compute micro-average ROC curve and ROC area
#         fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score)
#         roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
#         plt.plot(fpr[0], tpr[0], label=label[ii] + '(area = %0.2f)' % roc_auc[0],color=clr[ii])
#
#     plt.plot([0, 1], [0, 1], 'k--')
#     plt.xlim([0.0, 1.0])
#     plt.ylim([0.0, 1.05])
#     plt.xlabel('False Positive Rate')
#     plt.ylabel('True Positive Rate')
#     plt.title('Receiver operating characteristic')
#     plt.legend(loc="lower right")
#     plt.savefig('Results/' + str(y) + '/'+str(y)+'_roc.png')
#     plt.show(block=False)



def stat_analysis(xx):
    mn = np.mean(xx, axis=0).reshape(-1, 1)
    mdn = np.median(xx, axis=0).reshape(-1, 1)
    std_dev = np.std(xx, axis=0).reshape(-1, 1)
    min = np.min(xx, axis=0).reshape(-1, 1)
    mx = np.max(xx, axis=0).reshape(-1, 1)
    return np.concatenate((mn, mdn, std_dev, min, mx), axis=1)

def roc_plot(y_test, y_score1, label, db, clr):
    plt.figure()
    for ii in range(len(y_score1)):
        y_score = y_score1[ii][:len(y_test)]

        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        fpr[0], tpr[0], _ = roc_curve(y_test, y_score)
        roc_auc[0] = auc(fpr[0], tpr[0])
        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score)
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        plt.plot(fpr[0], tpr[0], label=label[ii],color=clr[ii])

        # plt.plot(fpr[0], tpr[0], label=label[ii] + '(area = %0.2f)' % roc_auc[0])
        plt.plot(fpr[0], tpr[0],'d')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate',weight='bold')
    plt.ylabel('True Positive Rate',weight='bold')
    plt.title('Receiver operating characteristic')
    plt.legend(loc="lower right")
    plt.savefig('Results/' + '_roc.png')
    plt.show(block=False)

def plotresult(db):
        from colorama import Fore, init
        plt.rc('font', weight='bold')

        # clmn =[ 'DCNN', 'SVM', 'SqueezeNet', 'EfficientNet','LSTM-CNN', 'CRNN-SVM', 'LinkNet','EnLNet-FL']
        lp1 = ['60', '70', '80', '90']
        # custom_colors = ['#a88f32', '#55bd58', '#a959cf', '#55c9e6', '#2c5c28',  '#7963f2','#f2e933', '#f74a5e']

        clmn = ['RNN', 'LeNet', 'LSTM', 'DenseNet', 'Squeeze Net', 'Bi-LSTM', 'Linknet']
        custom_colors = ['#55bd58','#9498a8','#a88f32',  '#a959cf', '#55c9e6','#f2e933', '#f74a5e']


        name1 = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR']

        act = np.load('pre_evaluated/saved/Actual-'  + lp1[2] + str(db) + '.npy')
        pred = np.load('pre_evaluated/saved/Predicted-'  + lp1[2] + str(db) + '.npy')

        val = pd.read_csv('pre_evaluated/saved/Performance-' + str(db) + '.csv', index_col=[0, 1])
        new_ = val.loc[([60, 70, 80, 90], 'accuracy'), :]
        new = new_.values
        aa = stat_analysis(new)






        # comp_tf0 = new.copy()
        # fig = plt.figure()
        # axes = fig.add_subplot(111)
        # ax =sns.boxplot(data=comp_tf0, orient='h', palette=custom_colors)
        # plt.xlabel('Fitness')
        # plt.ylabel('Iteration')
        # handles = [plt.Line2D([0], [0], marker='s', color='w', label=label,
        #                       markerfacecolor=color, markersize=10) for label, color in zip(clmn, custom_colors)]
        #
        # ax.legend(handles=handles, loc='upper right')
        # fig.savefig('Results/boxplot.tif', bbox_inches='tight')

        indx = ['Mean', 'Median', 'Std', 'Min', 'Max']
        d = pd.DataFrame(aa.transpose(), columns=clmn, index=indx)
        d.to_csv('Results/' + 'statistical_test.csv')

        act = np.load('pre_evaluated/saved/Actual-'  + lp1[1] + str(db) + '.npy')
        pred = np.load('pre_evaluated/saved/Predicted-'  + lp1[1] + str(db) + '.npy')
        roc_plot(act, pred, clmn, db, custom_colors)





        def hatching_plot(X, clr=None, index=None, xlabel=None, ylable=None, case=None):
            import matplotlib.pyplot as plt
            from matplotlib.patches import Ellipse, Polygon
            br1 = np.arange(4)
            # plt.style.use('grayscale')
            plt.figure(figsize=[9, 6])
            # plt.figure()
            # hatches = ['//', '..', '\\\\', 'oo', '--', '++', 'xx', 'OO', '||', '**']
            # hatches = ['/o', '\\|', '|*', '-\\', '+o', 'x*', 'o-', 'O|', 'O.', '*-']
            hatches = ['\\|', '|.', '|*', '-\\', '--', 'xo', 'O.', '*-', 'o-', 'O|']
            for i in range(X.shape[1]):
                plt.bar(br1, X[:, i], color=clr[i], width=0.1,
                        edgecolor='k', linewidth=1.2, label=index[i], hatch=hatches[i], zorder=3)

                br1 = [x + 0.105 for x in br1]
            plt.subplots_adjust(bottom=0.3)
            # plt.grid(color='g', linestyle=':', linewidth=1.2)
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.5), fontsize=12, ncol=3,
                       frameon=True, framealpha=1, edgecolor='black', fancybox=True)
            plt.xlabel(xlabel, weight='bold', size=14)
            plt.ylabel(ylable, weight='bold', size=14)
            plt.xticks([r + 0.3 for r in range(len(br1))],
                       ['60', '70', '80', '90'], size=14)
            plt.yticks(size=14)
            # plt.grid(True, which='major', color='k', axis='both', linestyle='-', linewidth=0.75, zorder=0)
            # plt.grid(True, which='minor', color='r', axis='both', linestyle=':', linewidth=0.5, zorder=0)
            for spine in plt.gca().spines.values():
                spine.set_linewidth(2)
            # Enable minor ticks
            plt.minorticks_on()
            plt.savefig(f'Results/{ylable}.png', dpi=800)

        # training % varied results #
        indx = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f_measure', 'mcc', 'npv', 'fpr', 'fnr']
        plot_result = pd.read_csv('pre_evaluated/saved/Performance-' + str(db) + '.csv', index_col=[0, 1])
        plot_result.columns = clmn
        for i in range(60, 91, 10):
            avg = plot_result.loc[i, :]
            avg.reset_index(drop=True, level=0)
            # avg.to_csv(f'Results/' + str(i) +'-' +cond+ '.csv')
            if db == 1:
                print('\n\t', Fore.RED + str(i))
            else:
                print('\n\t', Fore.RED + str(i))
            print(avg.to_markdown())

        if db == 1:
            print('\n\t', Fore.MAGENTA + 'Statistical Analysis')
        else:
            print('\n\t', Fore.BLUE + 'Statistical Analysis')
        print(pd.read_csv('Results/'+'statistical_test.csv', header=0).to_markdown())
        # custom_colors = ['#33FF57', '#5733FF', '#33FFFF', 'deeppink', 'tan', 'green', 'y', 'r']
        for idx, jj in enumerate(indx):
            new_ = plot_result.loc[([60, 70, 80, 90], [jj]), :]
            new_.reset_index(drop=True, level=1, inplace=True)
            print('\n',new_.to_markdown())
            new_.to_csv('Results/' + jj + 'Graph.csv')
            plt.rc('font', weight='bold')
            hatching_plot(new_.values, custom_colors, clmn, 'Training Data(%)', name1[idx])

            # ax = new_.plot(figsize=(10, 6), kind='bar', width=0.8, use_index=True, rot=0, color=custom_colors,  edgecolor='black')
            # ax.set_facecolor('lightgray')
            # plt.grid(True, linestyle='--', color='gray', alpha=0.7)
            plt.subplots_adjust(bottom=0.2)
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.3), ncol=4,fontsize=14)
            plt.grid(color='k', linestyle=':', linewidth=1)
            for spine in plt.gca().spines.values():spine.set_linewidth(3)
            plt.savefig('Results/'+ jj + '.png')
            plt.show(block=False)
        plt.show()








