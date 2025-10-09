from imports import *
from data_engineering import *

def prepare_training_data_CNN_DNN_1ear(generate_missing=False):
    """
    Prepares training data for the CNN-DNN model that predicts the HRTF of one ear.
    Uses spatial features (elevation, azimuth), anthropometric data, and a grayscale ear image.
    Can optionally generate synthetic mirrored data for missing ears.

    Args:
        generate_missing (bool): If True, generates mirrored ears and corresponding HRTFs for missing sides.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: 
            - X_values: Numeric features (elevation, azimuth + anthropometry)
            - X_photos: Grayscale ear image (32x32)
            - Y: HRTF target vector (shape: [200])
    """
    df = load_database_with_hrtfs_and_generate_missing() if generate_missing else load_database_with_hrtfs()
    X_values = []
    X_photos = []
    Y = []

    elevation_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).elevations
    azimuth_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).azimuths

    for i in range(len(df)):
        if not np.isnan(np.array(df['body'][i])).any():
            # Use right ear data if available
            if df['right ear'][i] is not None and df['right ear hrtfs'][i] is not None:
                for j in range(len(azimuth_vals)):
                    hrtf_impulse = df['right ear hrtfs'][i][j]
                    if len(hrtf_impulse) >= 200:
                        X_values.append([elevation_vals[j], azimuth_vals[j]] + df['body'][i])
                        X_photos.append(prepare_photo(df['right ear'][i]))
                        Y.append(hrtf_impulse[:200])
            # Use left ear data if available
            if df['left ear'][i] is not None and df['left ear hrtfs'][i] is not None:
                for j in range(len(azimuth_vals)):
                    hrtf_impulse = df['left ear hrtfs'][i][j]
                    if len(hrtf_impulse) >= 200:
                        X_values.append([elevation_vals[j], azimuth_vals[j]] + df['body'][i])
                        X_photos.append(prepare_photo(df['left ear'][i]))
                        Y.append(hrtf_impulse[:200])
    
    return np.array(X_values), np.array(X_photos), np.array(Y)


def prepare_training_data_CNN_DNN_2ear(generate_missing=False):
    """
    Prepares training data for the CNN-DNN model that predicts HRTFs for both ears.
    Combines spatial features, anthropometric features, and both ear images.
    Can optionally generate mirrored ears for missing sides.

    Args:
        generate_missing (bool): Whether to generate mirrored data for missing ears.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: 
            - X_values: Numeric features (elevation, azimuth + anthropometry)
            - X_photos_left: Left ear images (32x32)
            - X_photos_right: Right ear images (32x32)
            - Y: Concatenated HRTF target vector (shape: [400])
    """
    df = load_database_with_hrtfs_and_generate_missing() if generate_missing else load_database_with_hrtfs()
    X_values = []
    X_photos_left = []
    X_photos_right = []
    Y = []

    elevation_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).elevations
    azimuth_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).azimuths

    for i in range(len(df)):
        if not np.isnan(np.array(df['body'][i])).any():
            if df['left ear'][i] is not None and df['right ear'][i] is not None:
                for j in range(len(azimuth_vals)):
                    X_values.append([elevation_vals[j], azimuth_vals[j]] + df['body'][i])
                    X_photos_left.append(prepare_photo(df['left ear'][i]))
                    X_photos_right.append(prepare_photo(df['right ear'][i]))
                    Y.append(np.concatenate((df['right ear hrtfs'][i][j], df['left ear hrtfs'][i][j])))
    
    return np.array(X_values), np.array(X_photos_left), np.array(X_photos_right), np.array(Y)


def prepare_training_data_DNN_1ear(generate_missing=False):
    """
    Prepares training data for the DNN model that predicts HRTF for one ear.
    Combines spatial features, body shape, pinna features, and theta angles.
    Can optionally use generated synthetic ears to enrich training.

    Args:
        generate_missing (bool): Whether to generate missing ears and their features.

    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            - X_values: Full feature vector (elevation + azimuth + body + pinna + theta) = 29
            - Y: HRTF target vector (shape: [200])
    """
    df = load_database_with_hrtfs_and_generate_missing() if generate_missing else load_database_with_hrtfs()
    X_values = []
    Y = []

    elevation_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).elevations
    azimuth_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).azimuths

    for i in range(len(df)):
        if not np.isnan(np.array(df['body'][i])).any():
            # Right ear (if all features are present)
            if not np.isnan(np.array(df['pinnas_right_ear'][i])).any() and not np.isnan(np.array(df['theta_right_ear'][i])).any():
                for j in range(len(azimuth_vals)):
                    X_values.append(
                        [elevation_vals[j], azimuth_vals[j]] +
                        df['body'][i] +
                        df['pinnas_right_ear'][i] +
                        df['theta_right_ear'][i]
                    )
                    Y.append(df['right ear hrtfs'][i][j])
            # Left ear (if all features are present)
            if not np.isnan(np.array(df['pinnas_left_ear'][i])).any() and not np.isnan(np.array(df['theta_left_ear'][i])).any():
                for j in range(len(azimuth_vals)):
                    X_values.append(
                        [elevation_vals[j], azimuth_vals[j]] +
                        df['body'][i] +
                        df['pinnas_left_ear'][i] +
                        df['theta_left_ear'][i]
                    )
                    Y.append(df['left ear hrtfs'][i][j])
    
    return np.array(X_values), np.array(Y)


def prepare_training_data_DNN_2ear():
    """
    Prepares training data for the DNN model that predicts HRTFs for both ears.
    Combines spatial information (azimuth, elevation), body, and both ears' pinna and theta data.
    Does not use images, and does not include generation of synthetic entries.

    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            - X_values: Full feature vector (19 + 2×(8 + 2) = 39)
            - Y: Concatenated HRTF target vector (shape: [400])
    """
    df = load_database_with_hrtfs()
    X_values = []
    Y = []

    elevation_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).elevations
    azimuth_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).azimuths

    for i in range(len(df)):
        if not np.isnan(np.array(df['body'][i])).any():
            if not np.isnan(np.array(df['pinnas_right_ear'][i])).any() and \
               not np.isnan(np.array(df['theta_right_ear'][i])).any() and \
               not np.isnan(np.array(df['pinnas_left_ear'][i])).any() and \
               not np.isnan(np.array(df['theta_left_ear'][i])).any():
                for j in range(len(azimuth_vals)):
                    X_values.append(
                        [elevation_vals[j], azimuth_vals[j]] +
                        df['body'][i] +
                        df['pinnas_right_ear'][i] + df['theta_right_ear'][i] +
                        df['pinnas_left_ear'][i] + df['theta_left_ear'][i]
                    )
                    Y.append(np.concatenate((df['right ear hrtfs'][i][j], df['left ear hrtfs'][i][j])))

    return np.array(X_values), np.array(Y)