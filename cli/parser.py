import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Animals10 CNN (VGG16)")
    parser.add_argument("-d", "--download", action="store_true", help="Download dataset only")
    parser.add_argument("-t", "--train", action="store_true", help="Train model")
    parser.add_argument("-p", "--predict", type=str, metavar="IMAGE_PATH", help="Predict image")
    return parser.parse_args()
