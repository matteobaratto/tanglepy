import argparse
import configparser
import os

import matplotlib.pyplot as plt

from tanglepy.greedy import (
    find_all_strings,
    get_pins_positions,
    get_string_art,
    precompute_strings,
)
from tanglepy.load import load_image, preprocess_image_greedy, preprocess_image_radon
from tanglepy.radon import Sinogram


def check_config_default(config: configparser.ConfigParser) -> None:
    required_options = [
        "path_to_image",
        "path_to_output",
        "output_resolution",
        "output_format",
        "greyscale",
    ]
    for option in required_options:
        if not config["DEFAULT"].has_option(option):
            raise ValueError(f"Missing required option in DEFAULT section: {option}")


def check_config_greedy(config: configparser.ConfigParser) -> None:
    required_options = [
        "n_pins",
        "n_adjacent_pins_to_skip",
        "preprocess_rescale_dim",
        "n_strings",
        "strings_weight",
    ]
    for option in required_options:
        if not config["greedy_settings"].has_option(option):
            raise ValueError(
                f"Missing required option in greedy_settings section: {option}"
            )


def check_config_radon(config: configparser.ConfigParser) -> None:
    required_options = ["preprocess_rescale_factor", "n_strings"]
    for option in required_options:
        if not config["radon_settings"].has_option(option):
            raise ValueError(
                f"Missing required option in radon_settings section: {option}"
            )


def pipeline_greedy(config: configparser.ConfigParser) -> None:
    path_to_image = config["DEFAULT"].get("path_to_image")
    path_to_output = config["DEFAULT"].get("path_to_output")
    n_pins = config["greedy_settings"].getint("n_pins")
    n_pins_to_skip = config["greedy_settings"].getint("n_adjacent_pins_to_skip")
    preprocess_rescale_dims = config["greedy_settings"].getint("preprocess_rescale_dim")
    preprocess_grayscale = config["DEFAULT"].getboolean("greyscale")

    strings_n = config["greedy_settings"].getint("n_strings")
    strings_weight = config["greedy_settings"].getint("strings_weight")
    final_output_resolution = config["DEFAULT"].getint("output_resolution")

    img = load_image(path_to_image, grey_scale=preprocess_grayscale)
    img_processed = preprocess_image_greedy(img, rescale_dim=preprocess_rescale_dims)

    M = img_processed.shape[0]
    pins = get_pins_positions(n_pins, M)
    strings = precompute_strings(pins, M, n_pins_to_skip)
    string_path = find_all_strings(
        img_processed, pins, strings, strings_n, strings_weight
    )
    img_final = get_string_art(string_path, final_output_resolution, n_pins)

    if not os.path.exists(path_to_output):
        os.makedirs(path_to_output)

    plt.imshow(img_final, cmap="gray")
    plt.axis("off")
    plt.savefig(
        os.path.join(path_to_output, "greedy.png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0,
    )


def pipeline_radon(config: configparser.ConfigParser) -> None:
    path_to_image = config["DEFAULT"].get("path_to_image")
    path_to_output = config["DEFAULT"].get("path_to_output")
    rescale_factor = config["radon_settings"].getfloat("preprocess_rescale_factor")
    n_strings = config["radon_settings"].getint("n_strings")
    output_resolution = config["DEFAULT"].getint("output_resolution")

    img = load_image(path_to_image)
    img = preprocess_image_radon(img, rescale_factor=rescale_factor)
    sinogram = Sinogram(img)
    sinogram.normalize_sinogram()

    for _ in range(n_strings):
        sinogram.remove_line_contribution()

    img_final = sinogram.get_string_art(resolution=output_resolution)

    if not os.path.exists(path_to_output):
        os.makedirs(path_to_output)

    plt.imshow(img_final, cmap="gray")
    plt.axis("off")
    plt.savefig(
        os.path.join(path_to_output, "radon.png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0,
    )


def main(*args, **kwargs) -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Generate string art from an input image using the greedy and/or "
            "Radon transform-based reconstruction methods. "
            "The pipelines and their parameters are specified in a configuration file."
        )
    )

    parser.add_argument(
        "path_to_config",
        help="Path to the configuration file specifying the input, output, and pipeline settings.",
    )
    args = parser.parse_args()

    config = configparser.ConfigParser()
    config.read(args.path_to_config)

    if not config.sections():
        raise ValueError("No sections found in the config file.")

    check_config_default(config)

    for section in config.sections():
        if section not in ["greedy_settings", "radon_settings"]:
            raise ValueError(f"Unknown section: {section}")

        if section == "greedy_settings":
            check_config_greedy(config)
            pipeline_greedy(config)
        elif section == "radon_settings":
            check_config_radon(config)
            pipeline_radon(config)
        else:
            raise ValueError(f"Unknown pipeline: {section}")
