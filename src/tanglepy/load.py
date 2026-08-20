import numpy as np
import skimage as ski

def load_image(file_path, grey_scale = True) -> np.ndarray:
    """
    Load an image, resize it to a square canvas, apply a circular mask, and invert the colors.

    Args:
        file_path (str): Path to the image file.
        grey_scale (bool): Whether to convert the image to grayscale.
    Returns:
        np.ndarray: Processed image as a 2D numpy array.
    """

    # Load image
    img = ski.io.imread(file_path, as_gray=grey_scale)

    return img


def preprocess_image_greedy(img, rescale_dim = 600) -> np.ndarray:
    """
    Preprocess the image by normalizing it to the range [0, 1].

    Args:
        img (np.ndarray): Input image as a 2D numpy array.
        rescale_dim (int): Dimension to resize the image to.
    Returns:
        np.ndarray: Processed image.
    """
    # Resize

    img = ski.transform.resize(
        img,
        (rescale_dim, rescale_dim),
        order=3,              # bicubic interpolation
        anti_aliasing=True,
        preserve_range=True,
    )

    # Convert to uint8
    img = ski.util.img_as_ubyte(img)

    # Circular mask
    M = rescale_dim
    center = (M-1) // 2.0
    radius = center
    y, x = np.ogrid[:M, :M]
    mask = (x - center) ** 2 + (y - center) ** 2 < radius ** 2

    img[~mask] = 255.0

    # Invert
    return 255.0 - img

def preprocess_image_radon(img, rescale_factor = 0.5) -> np.ndarray:
    """
    Preprocess the image for Radon transform by resizing and applying edge detection.

    Args:
        img (np.ndarray): Input image as a 2D numpy array.
        rescale_factor (float): Factor to resize the image by.
    Returns:
        np.ndarray: Processed image.
    """

    img = ski.transform.rescale(img, rescale_factor, anti_aliasing=True)
    img = ski.filters.roberts(img)

    # Circular mask
    Y, X = np.ogrid[:img.shape[0], :img.shape[1]]
    center = img.shape[0] / 2.0
    mask = (X - center)**2 + (Y - center)**2 >= (img.shape[0] / 2.0)**2
    img[mask] = 0.0

    return img