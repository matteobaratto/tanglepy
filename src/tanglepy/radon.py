import numpy as np
import skimage as ski


class Sinogram:
    def __init__(self, img):
        self.img = img
        self.R = img.shape[0] / 2.0
        self.alpha = np.linspace(0., np.pi, 256)
        self.s = np.linspace(-self.R, self.R, img.shape[0]+2)[1:-1]
        self.sinogram = ski.transform.radon(img, theta=np.rad2deg(self.alpha), circle=True, preserve_range=True)
        self.sinogram_buffer = self.sinogram.copy()
        self.L = 2.0 * np.sqrt(self.R*self.R - self.s*self.s)
        self.phi_points = []

    def __array__(self):
        # Usefull to plot as an image
        return self.sinogram

    def normalize_sinogram(self):
        """
        Normalize the sinogram by the length of the line.

        Returns:
            np.ndarray: Normalized sinogram.
        """
        sinogram_normalized = self.sinogram / self.L[:, None]
        self.sinogram = sinogram_normalized
        self.sinogram_buffer = sinogram_normalized.copy()
        return self

    def remove_line_contribution(self):
        """
        Remove the contribution of a line from the sinogram buffer.

        Returns:
            None
        """
        phi1, phi2, alpha_max, s_max, index_max = find_best_line(self)
        line_contribution = get_radon_of_a_line(alpha_max, s_max, self.alpha, self.s, self.R)
        line_contribution /= self.L[:, None]
        line_contribution /= np.max(line_contribution)

        self.sinogram_buffer -= line_contribution
        self.sinogram_buffer[self.sinogram_buffer < 0] = 0.0
        self.sinogram_buffer[index_max] = 0.0

        self.phi_points.append((phi1, phi2))

    def get_string_art(self, resolution):
        img_final = np.ones((resolution, resolution))
        R_new = img_final.shape[0] / 2.0

        phi_points = np.array(self.phi_points)
        p_start = phi_points[:, 0]
        x_start = R_new - R_new * np.cos(np.pi - p_start)
        y_start = R_new - R_new * np.sin(np.pi - p_start)
        p_end = phi_points[:, 1]
        x_end = R_new - R_new * np.cos(np.pi - p_end)
        y_end = R_new - R_new * np.sin(np.pi - p_end)

        for x_0, y_0, x_f, y_f in zip(x_start, y_start, x_end, y_end):
            xx, yy = ski.draw.line(int(x_0), int(y_0), int(x_f), int(y_f))
            xx = np.clip(xx, 0, img_final.shape[1] - 1)
            yy = np.clip(yy, 0, img_final.shape[0] - 1)
            img_final[yy, xx] = 0
        return img_final

def find_best_line(sinogram):
    """
    Find the best line in the sinogram by locating the maximum value.
    """
    index_max = np.unravel_index(np.argmax(sinogram.sinogram_buffer, axis=None), sinogram.sinogram_buffer.shape)
    alpha_max = sinogram.alpha[index_max[1]]
    s_max = sinogram.s[index_max[0]]

    s_ratio = np.clip(s_max / sinogram.R, -1.0, 1.0)
    phi1 = alpha_max - np.arccos(s_ratio)
    phi2 = alpha_max + np.arccos(s_ratio)

    return phi1, phi2, alpha_max, s_max, index_max

def get_radon_of_a_line(alpha_0, s_0, alpha, s, R):
    """
    Computes the sinogram of a line at a given angle and distance from the center.

    Args:
        alpha_0 (float): Angle of the line in radians.
        s_0 (float): Distance of the line from the center.
        alpha (numpy.ndarray): Array of angles in radians.
        s (numpy.ndarray): Array of distances from the center.
        R (float): Radius of the circle.
    """
    sinogram_line = np.zeros((len(s), len(alpha)))
    alpha_mesh, s_mesh = np.meshgrid(alpha, s)
    delta_alpha = alpha_mesh - alpha_0

    threshold = s_mesh*s_mesh + s_0*s_0 - 2*s_mesh*s_0*np.cos(delta_alpha)
    
    mask = threshold <= R*R * np.sin(delta_alpha)**2 
    sinogram_line[mask] = 1.0 / np.sqrt(np.sin(delta_alpha[mask])**2 + 1e-10)
    
    return sinogram_line