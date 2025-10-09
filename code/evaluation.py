from imports import *

def signal_to_noise_ratio(y_true, y_pred):
    """
    Compute the Signal-to-Noise Ratio (SNR) in decibels between prediction and ground truth.
    
    Args:
        y_true (tensor): Ground truth signal.
        y_pred (tensor): Predicted signal.
    
    Returns:
        tensor: SNR value in dB.
    """
    signal_power = K.mean(K.square(y_true))  # Power of the true signal
    noise_power = K.mean(K.square(y_true - y_pred))  # Power of the error (noise)
    return 10 * K.log(signal_power / noise_power) / K.log(10.0)


def peak_signal_to_noise_ratio(y_true, y_pred):
    """
    Compute the Peak Signal-to-Noise Ratio (PSNR) in decibels.
    
    Args:
        y_true (tensor): Ground truth signal.
        y_pred (tensor): Predicted signal.
    
    Returns:
        tensor: PSNR value in dB.
    """
    max_true = K.max(K.square(y_true))  # Peak value of the signal
    mse = K.mean(K.square(y_true - y_pred))  # Mean Squared Error
    return 10 * K.log(max_true / mse) / K.log(10.0)


def root_mean_squared_logarithmic_error(y_true, y_pred):
    """
    Compute Root Mean Squared Logarithmic Error (RMSLE) in decibels.
    
    Args:
        y_true (tensor): Ground truth.
        y_pred (tensor): Prediction.
    
    Returns:
        tensor: RMSLE in dB.
    """
    return 20 * K.log(K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))) / K.log(10.0)


def logarithmic_mse(y_true, y_pred):
    """
    Compute the logarithm of Mean Squared Error (MSE) in dB.
    
    Args:
        y_true (tensor): Ground truth.
        y_pred (tensor): Prediction.
    
    Returns:
        tensor: log(MSE) in dB.
    """
    mse = K.mean(K.square(y_true - y_pred))
    return 10 * K.log(mse) / K.log(10.0)


def logarithmic_mae(y_true, y_pred):
    """
    Compute the logarithm of Mean Absolute Error (MAE) in dB.
    
    Args:
        y_true (tensor): Ground truth.
        y_pred (tensor): Prediction.
    
    Returns:
        tensor: log(MAE) in dB.
    """
    mae = K.mean(K.abs(y_true - y_pred))
    return 10 * K.log(mae) / K.log(10.0)


def compute_LSD_tf(y_true, y_pred, fft_size=1024):
    """
    Compute the Log-Spectral Distance (LSD) between two signals using FFT.
    
    Args:
        y_true (tensor): Ground truth waveform.
        y_pred (tensor): Predicted waveform.
        fft_size (int): Size of FFT to apply.
    
    Returns:
        tensor: Log-spectral distance.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Compute FFT of true and predicted signals
    Y_true = tf.signal.rfft(y_true, fft_length=[fft_size])
    Y_pred = tf.signal.rfft(y_pred, fft_length=[fft_size])

    # Get magnitude spectra
    mag_Y_true = tf.abs(Y_true)
    mag_Y_pred = tf.abs(Y_pred)

    # Avoid division by zero
    mag_Y_pred = tf.where(mag_Y_pred == 0, tf.constant(1e-10, dtype=mag_Y_pred.dtype), mag_Y_pred)

    # Compute log-spectral distance
    log_diff = 20 * tf.math.log(mag_Y_true / mag_Y_pred) / tf.math.log(10.0)
    lsd = tf.sqrt(tf.reduce_mean(tf.square(log_diff)))

    return lsd


def loss_combined(y_true, y_pred):
    """
    Custom loss combining RMSLE and LSD.
    
    Returns:
        tensor: Weighted sum of RMSLE and LSD.
    """
    return 0.95 * root_mean_squared_logarithmic_error(y_true, y_pred) + 0.05 * compute_LSD_tf(y_true, y_pred)


def compare_hrtfs_time_domain(hrtf_test, hrtf_source):
    """
    Plot the time-domain impulse responses of predicted and measured HRTFs.
    
    Args:
        hrtf_test (ndarray): Predicted HRTF impulse response.
        hrtf_source (ndarray): Measured (true) HRTF impulse response.
    """
    plt.figure(figsize=(10, 4))
    plt.plot(hrtf_test, label='Predicted HRTF')
    plt.plot(hrtf_source, label='Measured HRTF')
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    plt.title("Impulse Response (HRTF)")
    plt.legend()
    plt.grid()
    plt.show()


def compare_hrtfs_frequency_domain(hrtf_test, hrtf_source):
    """
    Plot the frequency-domain magnitude responses of predicted and measured HRTFs.
    
    Args:
        hrtf_test (ndarray): Predicted impulse response.
        hrtf_source (ndarray): Measured impulse response.
    """
    sampling_rate = 44100
    length = len(hrtf_test)

    # Compute FFT of both signals
    fft1 = fft(hrtf_test)
    fft2 = fft(hrtf_source)
    freqs = fftfreq(length, d=1/sampling_rate)

    # Take only positive frequencies
    half = length // 2
    freqs = freqs[:half]
    mag1 = np.abs(fft1[:half])
    mag2 = np.abs(fft2[:half])

    # Plot frequency spectra
    plt.figure(figsize=(10, 5))
    plt.plot(freqs, mag1, label='Predicted HRTF')
    plt.plot(freqs, mag2, label='Measured HRTF', linestyle='--')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.title('Frequency Response (HRTF)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Naming fix for some frameworks (e.g., Keras) that rely on function.__name__
peak_signal_to_noise_ratio.__name__ = 'peak_signal_to_noise_ratio'
signal_to_noise_ratio.__name__ = 'signal_to_noise_ratio'
root_mean_squared_logarithmic_error.__name__ = 'root_mean_squared_logarithmic_error'
loss_combined.__name__ = 'loss_combined'