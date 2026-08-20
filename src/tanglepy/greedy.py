import numpy as np
import skimage as ski

def get_pins_positions(n_pins, M):
    """
    Calculate the positions of pins evenly distributed around a circle of radius M/2.

    Args:
        pins (int): The number of pins to distribute around the circle.
        M (int): The size of the grid (image) in one dimension.
    Returns:
        np.ndarray: An array of shape (pins, 2) containing the (x, y) coordinates of each pin.
    """

    radius = (M - 1) // 2

    angles = np.linspace(0, 2 * np.pi, n_pins, endpoint=False)
    x = (radius + radius * np.cos(angles)).astype(int)
    y = (radius + radius * np.sin(angles)).astype(int)

    return np.column_stack((x, y))

def get_line_bresenham(x0, y0, x1, y1, M):
    """
    Use the Bresenham's algorithm to find all the pixels (1D indices)
    traversed by a line within an M x M grid representing the image.

    Args:
        x0 (int): The x-coordinate of the starting point of the line.
        y0 (int): The y-coordinate of the starting point of the line.
        x1 (int): The x-coordinate of the ending point of the line.
        y1 (int): The y-coordinate of the ending point of the line.
        M (int): The size of the grid (image) in one dimension.
    Returns:
        np.ndarray: array of indices of the pixels traversed by the line.
    """
    pixels = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    while True:
        # Check if the current pixel is within the bounds of the image
        if 0 <= x0 < M and 0 <= y0 < M:
            pixel_idx = y0 * M + x0
            pixels.append(pixel_idx)
        
        if x0 == x1 and y0 == y1:
            break
        
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
            
    return np.unravel_index(pixels, (M, M))

def precompute_strings(pins, M, n_pins_to_skip) -> dict:
    """
    Precompute all strings between pins.

    Args:
        pins (np.ndarray): Array of pin coordinates.
        M (int): Size of the image.
        n_pins_to_skip (int): Number of pins to skip when computing strings.
    Returns:
        dict: A dictionary with keys as tuples of pin indices and values as the corresponding line coordinates
    """
    n_pins = len(pins)
    strings = {}

    for i, p1 in enumerate(pins):
        for j in range(i + n_pins_to_skip, min(n_pins, i + n_pins - n_pins_to_skip)):
            line = get_line_bresenham(*p1, *pins[j], M)
            strings[i, j] = line
            strings[j, i] = line

    return strings

def find_best_string(
        string_path, 
        img_residual, 
        n_pins, 
        pin_current, 
        strings
    ):
    """
    Find the best string given a starting point to draw from the current pin based on the residual image.

    Args:
        string_path (list): The current path of strings drawn.
        img_residual (np.ndarray): The residual image after previous strings have been drawn.
        pins (np.ndarray): Array of pin coordinates.
        pin_current (int): The index of the current pin.
        strings (dict): A dictionary containing precomputed strings between pins.
    Returns:
        tuple: The index of the best destination pin and the corresponding string coordinates.

    """
    best_score = -np.inf
    best_destination = None
    best_string = None

    previous_pin = string_path[-2] if len(string_path) > 1 else None

    for pin_destination in range(n_pins):
        if pin_destination == previous_pin:
            continue

        key = (pin_current, pin_destination)

        if key not in strings:
            continue

        y_coords, x_coords = strings[key]
        score = np.median(img_residual[y_coords, x_coords])

        if score > best_score:
            best_score = score
            best_destination = pin_destination
            best_string = (y_coords, x_coords)

    return best_destination, best_string

def find_all_strings(img, pins, strings, strings_n, strings_weight):
    """
    Find the best strings to draw on the image.
    
    Args:
        img (np.ndarray): The input image.
        pins (np.ndarray): Array of pin coordinates.
        strings (dict): A dictionary containing precomputed strings between pins.
        strings_n (int): The number of strings to draw.
        strings_weight (float): The weight to subtract from the residual image for each string drawn.
    Returns:
        list: The path of pins representing the best strings to draw.
    """
    n_pins = len(pins)
    pin_current = 0
    string_path = [pin_current]
    img_residual = img.copy()

    for step in range(strings_n):
        pin_destination, best_string = find_best_string(
            string_path,
            img_residual,
            n_pins,
            pin_current,
            strings,
        )

        if best_string is None:
            print("No useful string found. Stopping early.")
            break

        # pop the best string and update the current pin
        strings.pop((pin_current, pin_destination), None)

        string_path.append(pin_destination)
        pin_current = pin_destination

        y_coords, x_coords = best_string
        img_residual[y_coords, x_coords] = np.clip(img_residual[y_coords, x_coords] - strings_weight, 0, 255)

        if (step + 1) % 500 == 0:
            print(f"-> Evaluated strings: {step + 1} / {strings_n}")

    return string_path

def get_string_art(string_path, resolution, n_pins):
    """
    Create the final image representing the string art.
    
    Args:
        string_path (list): The path of pins representing the strings to draw.
        resolution (int): The resolution of the final image.
        n_pins (int): The number of pins.

    Returns:
        np.ndarray: The final string art image.
    """

    canvas_size = (resolution, resolution)

    img_final = np.ones(canvas_size, dtype=np.uint8)

    pins_hr = get_pins_positions(n_pins, resolution)

    for i in range(len(string_path) - 1):
        p1 = pins_hr[string_path[i]-1]
        p2 = pins_hr[string_path[i+1]-1]
        xx, yy = ski.draw.line(*p1, *p2)
        img_final[yy, xx] = 0.0
    
    return img_final