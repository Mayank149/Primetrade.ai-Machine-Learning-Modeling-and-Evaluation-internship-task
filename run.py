import argparse
import logging
import yaml
import numpy as np
import json
import sys
import pandas as pd
import time

def parse_arguments():
    parser = argparse.ArgumentParser(description="Minimal MLOps Batch Job")

    parser.add_argument(
        "--input",
        required = True,
        help = "Path to input csv file"
    )

    parser.add_argument(
        "--config",
        required = True,
        help = "Path to yaml config file"
    )

    parser.add_argument(
        "--output",
        required = True,
        help = "Path to output metrics JSON file"
    )

    parser.add_argument(
        "--log-file",
        required = True,
        help = "Path to log file"
    )

    return parser.parse_args()

def setup_logging(log_file):
    logging.basicConfig(
        level = logging.INFO,
        format = "%(asctime)s | %(levelname)s | %(message)s",
        handlers = [
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def load_and_validate_config(config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    
    required_fields = ["seed", "window", "version"]

    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing required config field: {field}")
        
    logging.info("Config loaded successfully")

    logging.info(f"Seed: {config['seed']}")
    logging.info(f"Window: {config['window']}")
    logging.info(f"Version: {config['version']}")

    return config

def write_metrics(output_path, metrics):
    with open(output_path, "w") as file:
        json.dump(metrics, file, indent=4)

def load_and_validate_dataset(input_path):
    try:
        df = pd.read_csv("data.csv", header=None)
        df = df[0].str.split(",", expand=True)
        df.columns = df.iloc[0]
        df = df[1:].reset_index(drop=True)

    except pd.errors.EmptyDataError:
        raise ValueError("CSV file is empty")

    except pd.errors.ParserError:
        raise ValueError("Invalid CSV format")

    if df.empty:
        raise ValueError("Dataset contains no rows")

    if "close" not in df.columns:
        raise ValueError("Missing required column: close")

    logging.info(f"Dataset loaded successfully")
    logging.info(f"Rows loaded: {len(df)}")

    return df

def process_data(df, window):
    logging.info("Computing rolling mean")

    df["close"] = pd.to_numeric(df["close"])

    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    logging.info("Generating trading signals")

    df["signal"] = (
        df["close"] > df["rolling_mean"]
    ).astype(int)

    return df

def main():
    args = parse_arguments()

    setup_logging(args.log_file)

    logging.info("Job started")

    try:
        config = load_and_validate_config(args.config)

        np.random.seed(config["seed"])

        logging.info("Random seed set successfully")
        df = load_and_validate_dataset(args.input)
        df = process_data(df, config["window"])

        metrics = {
            "version": config["version"],
            "rows_processed": 0,
            "metric": "signal_rate",
            "value": 0.0,
            "latency_ms": 0,
            "seed": config["seed"],
            "status": "success"
        }

        write_metrics(args.output, metrics)

        logging.info("Metrics file written successfully")

        print(json.dumps(metrics, indent=4))

        logging.info("Job completed successfully")

        sys.exit(0)

    except Exception as e:
        logging.exception("Job failed")

        error_metrics = {
            "version": "v1",
            "status": "error",
            "error_message": str(e)
        }

        write_metrics(args.output, error_metrics)

        print(json.dumps(error_metrics, indent=4))

        sys.exit(1)


if __name__ == "__main__":
    main()