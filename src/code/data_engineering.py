from imports import *

def load_database():
    """
    Load anthropometric data from the CIPIC HRTF database.
    
    Returns:
        pd.DataFrame: A dataframe containing subject IDs, body measurements,
                      pinna data, and theta angles for both ears.
    """
    mat = scipy.io.loadmat('./data/CIPIC_hrtf_database/anthropometry/anthro.mat')
    data = {
        "subject": np.array(mat['id']).flatten(),
        "body": mat['X'].tolist(),
        "pinnas_left_ear": mat['D'][:, :8].tolist(),
        "pinnas_right_ear": mat['D'][:, 8:].tolist(),
        "theta_left_ear": mat['theta'][:, :2].tolist(),
        "theta_right_ear": mat['theta'][:, 2:].tolist()
    }
    return pd.DataFrame(data)


def load_database_with_images():
    """
    Load the anthropometric database and add left/right ear images to each subject.
    
    Returns:
        pd.DataFrame: Extended dataframe with 'left ear' and 'right ear' image arrays.
    """
    df = load_database()
    df['right ear'] = None
    df['right ear'] = df['right ear'].astype(object)
    df['left ear'] = None
    df['left ear'] = df['left ear'].astype(object)

    ear_photos_path = 'data/ear_photos/'

    for folder_name in os.listdir(ear_photos_path):
        folder_path = os.path.join(ear_photos_path, folder_name)
        if os.path.isdir(folder_path):
            if folder_name == '.DS_Store':
                continue
            subject_id = int(folder_name.split('_')[1])
            if subject_id not in df['subject'].values:
                continue

            for image_name in os.listdir(folder_path):
                image_path = os.path.join(folder_path, image_name)
                if "right" in image_name:
                    df.at[df.index[df['subject'] == subject_id][0], 'right ear'] = plt.imread(image_path)
                elif "left" in image_name:
                    df.at[df.index[df['subject'] == subject_id][0], 'left ear'] = plt.imread(image_path)

    return df


def flip_ear_image(img):
    """
    Flip an ear image horizontally to simulate the opposite ear.
    
    Args:
        img (ndarray): Original ear image.
    
    Returns:
        ndarray: Flipped ear image.
    """
    return cv2.flip(img, 1)


def get_opposite_hrtf(hrtf_array, azimuth_vals):
    """
    Estimate the opposite ear's HRTF by flipping azimuth directions.
    
    Args:
        hrtf_array (np.ndarray): Original HRTF array.
        azimuth_vals (List[float]): List of azimuth angles.
    
    Returns:
        np.ndarray: HRTF array for the opposite ear.
    """
    az2idx = {az: i for i, az in enumerate(azimuth_vals)}
    hrtf_opposite = []
    for az in azimuth_vals:
        sym_az = -az
        if sym_az in az2idx:
            hrtf_opposite.append(hrtf_array[az2idx[sym_az]])
        else:
            hrtf_opposite.append(np.zeros_like(hrtf_array[0]))
    return np.stack(hrtf_opposite, axis=0)


def load_database_with_hrtfs_and_generate_missing():
    """
    Load the database including ear images and HRTFs.
    If one ear is missing, simulate the other using image and HRTF flipping.
    
    Returns:
        pd.DataFrame: Extended dataframe with generated samples if needed.
    """
    df = load_database_with_images()
    df['left ear hrtfs'] = None
    df['left ear hrtfs'] = df['left ear hrtfs'].astype(object)
    df['right ear hrtfs'] = None
    df['right ear hrtfs'] = df['right ear hrtfs'].astype(object)
    df['is_generated'] = False

    azimuth_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).azimuths

    # Load existing HRTFs
    for s in df['subject']:
        hrtf = get_hrtf_sofa('data/cipic_hrtf_sofa/', s)
        df.at[df.index[df['subject'] == s][0], 'left ear hrtfs'] = hrtf.impulses[:, 0, :]
        df.at[df.index[df['subject'] == s][0], 'right ear hrtfs'] = hrtf.impulses[:, 1, :]

    # Generate synthetic entries for missing ears
    generated_rows = []
    next_subject_id = df['subject'].max() + 1

    for i in range(len(df)):
        row = df.iloc[i]

        if row['left ear'] is None and row['right ear'] is not None:
            new_row = row.copy()
            new_row['subject'] = next_subject_id
            new_row['left ear'] = flip_ear_image(row['right ear'])
            new_row['left ear hrtfs'] = get_opposite_hrtf(row['right ear hrtfs'], azimuth_vals)
            new_row['is_generated'] = True
            generated_rows.append(new_row)
            next_subject_id += 1

        elif row['right ear'] is None and row['left ear'] is not None:
            new_row = row.copy()
            new_row['subject'] = next_subject_id
            new_row['right ear'] = flip_ear_image(row['left ear'])
            new_row['right ear hrtfs'] = get_opposite_hrtf(row['left ear hrtfs'], azimuth_vals)
            new_row['is_generated'] = True
            generated_rows.append(new_row)
            next_subject_id += 1

    # Merge synthetic rows
    if generated_rows:
        df = pd.concat([df, pd.DataFrame(generated_rows)], ignore_index=True)

    return df


def load_database_with_hrtfs():
    """
    Load the database and add HRTFs for both ears.
    
    Returns:
        pd.DataFrame: Dataframe with HRTF information.
    """
    df = load_database_with_images()
    df['left ear hrtfs'] = None
    df['left ear hrtfs'] = df['left ear hrtfs'].astype(object)
    df['right ear hrtfs'] = None
    df['right ear hrtfs'] = df['right ear hrtfs'].astype(object)

    for s in df['subject']:
        hrtf = get_hrtf_sofa('data/cipic_hrtf_sofa/', s)
        df.at[df.index[df['subject'] == s][0], 'left ear hrtfs'] = hrtf.impulses[:, 0, :]
        df.at[df.index[df['subject'] == s][0], 'right ear hrtfs'] = hrtf.impulses[:, 1, :]

    return df


def prepare_training_data(generate_missing=False):
    """
    Prepare training data with photo and body features as input and HRTFs as target.
    
    Args:
        generate_missing (bool): Whether to generate data for missing ears.
    
    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Inputs and targets for training.
    """
    df = load_database_with_hrtfs_and_generate_missing() if generate_missing else load_database_with_hrtfs()

    X_values = []
    X_photos = []
    Y = []

    elevation_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).elevations
    azimuth_vals = get_hrtf_sofa('data/cipic_hrtf_sofa/', 3).azimuths

    for i in range(len(df)):
        if not np.isnan(np.array(df['body'][i])).any():
            if df['right ear'][i] is not None:
                for j in range(len(azimuth_vals)):
                    X_values.append([elevation_vals[j], azimuth_vals[j]] + df['body'][i])
                    X_photos.append(prepare_photo(df['right ear'][i]))
                    Y.append(df['right ear hrtfs'][i][j])
            if df['left ear'][i] is not None:
                for j in range(len(azimuth_vals)):
                    X_values.append([elevation_vals[j], azimuth_vals[j]] + df['body'][i])
                    X_photos.append(prepare_photo(df['left ear'][i]))
                    Y.append(df['left ear hrtfs'][i][j])
    
    return np.array(X_values), np.array(X_photos), np.array(Y)