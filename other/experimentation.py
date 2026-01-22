
import cv2,os,pickle,numpy as np,matplotlib.pyplot as plt,librosa
rn=0
vall=100000
save_to = 'image_results/'


def read_signal():
    #### 1:read eeg-signal #####
    eeg_sgl_path = 'Database//data_preprocessed_EEG//data_preprocessed_python'
    lt_db = os.listdir(eeg_sgl_path)
    nv = 4

    fin_siglab, fin_inputsig = [], []
    # Load .mat file
    for ii in range(int(len(lt_db) / nv)):
        filename_eeg = eeg_sgl_path + '//' + lt_db[ii]
        with open(filename_eeg, 'rb') as f:
            x = pickle.load(f, encoding='latin1')
        data = x['data']
        # Relaxed,happy,Angry,sad
        lab = x['labels']  # 40 x 4  % labels	40 x 4	signal/trial x label (valence, arousal, dominance, liking)

        # % data	40 x 40 x 8064	signal/trial x channel x data
        #         % Relaxed, Calm State: (arousal < 4.5) ∩ ( valence >4.5) ===> label '0'
        #         % happy ,Low Stress State: (arousal > 4.5) ∩ (valence > 4.5)   ===> label '1'
        #         % Angry, Medium Stress State: (arousal > 4.5) ∩ (valence < 4.5)   ===> label '2'
        #         % sad, High Stress State: (arousal < 4.5) ∩ (valence < 4.5)   ===> label '3'
        for j in range(len(data)):
            valence = lab[j, 0]
            arousal = lab[j, 1]
            if (arousal < 4.5) & (valence > 4.5):
                lbl_val = 0
                fin_inputsig.extend(data[j][:nv])
                fin_siglab.extend([lbl_val] * nv)


            elif (arousal > 4.5) & (valence > 4.5):
                lbl_val = 1
                fin_inputsig.extend(data[j][:nv])
                fin_siglab.extend([lbl_val] * nv)

            elif (arousal > 4.5) & (valence < 4.5):
                lbl_val = 2
                fin_inputsig.extend(data[j][:nv])
                fin_siglab.extend([lbl_val] * nv)

            else:
                lbl_val = 3
                fin_inputsig.extend(data[j][:nv])
                fin_siglab.extend([lbl_val] * nv)
    if rn == 1:
        np.save('saved data/EEG_signal', fin_inputsig)
        np.save('saved data/lab_signal', fin_siglab)

def read_face():
    #### 2:read face video #####
    db_face = []
    face_path = 'Database//data_facevideo'
    lt_db_ = os.listdir(face_path)
    for j1 in range(len(lt_db_)):
        filename_face = face_path + '//' + lt_db_[j1]
        print(filename_face)
        lt_db = os.listdir(filename_face)
        frame_count = 0
        # for j2 in range(len(lt_db)):
        j2=-1
        file_face = filename_face + '//' + lt_db[j2]
        cap = cv2.VideoCapture(file_face)
        leth = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for jj in range(2):
            ret, frame = cap.read()
            if ret == True:
                # Increment frame count
                frame_count += 1
                # gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                input = cv2.resize(frame, (256, 256))
                db_face.append(input)
                cv2.imshow('frame', input)

                plt.figure()
                plt.imshow(cv2.cvtColor(input, cv2.COLOR_BGR2RGB))
                plt.axis('off')
                plt.savefig(save_to + str(j1) + '_input_frame ' + '.png', dpi=800)

                pp_im = cv2.GaussianBlur(input, (3, 3), 0)
                cv2.imshow('Gaussian Blurring', pp_im)

                plt.figure()
                plt.imshow(cv2.cvtColor(pp_im, cv2.COLOR_BGR2RGB))
                plt.axis('off')
                plt.savefig(save_to + str(j1) + '_preprocessed_frame ' + '.png', dpi=800)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
            else:
                break
        cap.release()
        cv2.destroyAllWindows()
    if rn == 1: np.save('saved data/Face_frame', db_face)

from scipy.signal import butter, lfilter
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y
def read_audio():
    #### 2:read face video #####
    db_audio,freq = [],[]
    face_path = 'Database//data_audio_metadata_xls/Audio'
    lt_db_ = os.listdir(face_path)
    for j1 in range(len(lt_db_)):
        filename_face = face_path + '//' + lt_db_[j1]
        print(filename_face)
        lt_db = os.listdir(filename_face)
        frame_count = 0
        ii=1
        for j2 in range(len(lt_db)):
            file_audio = filename_face + '//' + lt_db[j2]
            audio_sig,sr = librosa.load(file_audio)
            audio_sig=audio_sig[:vall]
            plt.figure(1)
            plt.plot(audio_sig, color='blue')
            # plt.axis('off')
            plt.xlabel('Sample')
            plt.xlabel('Amplitude')
            plt.savefig(save_to + str(ii) + 'input_audio' + '.png', dpi=800)

            # fs = 5000.0
            fs=sr
            lowcut = 500.0
            highcut = 1250.0
            filtered_audio =butter_bandpass_filter(audio_sig, lowcut, highcut, fs, order=6)
            plt.figure(2)
            plt.plot(filtered_audio, color='green')
            # plt.axis('off')
            plt.xlabel('Sample')
            plt.xlabel('Amplitude')
            plt.savefig(save_to + str(ii) + '_preprocessed_audio' + '.png', dpi=800)

            # db_audio.append(audio_sig[:vall])
            freq.append(sr)
            ii+=1
    if rn == 1:
        np.save('saved data/audio_signal', db_audio)
        np.save('saved data/audio_freq', freq)


# read_face()
read_audio()