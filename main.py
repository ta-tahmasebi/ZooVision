import sys

from cli import parse_args
from data_module import download_dataset
from inference import predict_image
from training import train_model

if __name__ == "__main__":
    args = parse_args()

    if args.download:
        download_dataset()
        sys.exit(0)

    if args.predict:
        predict_image(args.predict)
        sys.exit(0)

    if not args.train:
        print("No action specified. Use -d, -t or -p")
        sys.exit(1)

    train_model()
