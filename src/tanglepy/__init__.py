import argparse
import configparser

def main(*args, **kwargs) -> None:

    parser = argparse.ArgumentParser(description="TBD")
    parser.add_argument("path_to_config", help="Path to the config file.")
    args = parser.parse_args()

    config = configparser.ConfigParser()
    config.read(args.path_to_config)

    pass
