import argparse
import configparser
import os
import sys

# Ensure the current directory is in the Python path for module imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import refactored functions
from get_bitcoin_data import get_bitcoin_data_workflow
from preprocess_data import preprocess_data_workflow
from train_model import train_model_workflow
from predict_realtime import predict_realtime_workflow


def run_get_bitcoin_data(config):
    print("Running get_bitcoin_data workflow...")
    get_bitcoin_data_workflow(config)

def run_preprocess_data(config):
    print("Running preprocess_data workflow...")
    preprocess_data_workflow(config)

def run_train_model(config):
    print("Running train_model workflow...")
    train_model_workflow(config)

def run_predict_realtime(config):
    print("Running predict_realtime workflow... (Press Ctrl+C to stop)")
    predict_realtime_workflow(config)

def main():
    parser = argparse.ArgumentParser(description="Bitcoin Price Prediction Workflow Orchestrator")
    parser.add_argument('action', choices=['all', 'get_data', 'preprocess', 'train', 'predict'],
                        help="Action to perform: 'all' (run full workflow), 'get_data', 'preprocess', 'train', or 'predict'.")
    
    args = parser.parse_args()

    config = configparser.ConfigParser()
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.ini')
    
    if not os.path.exists(config_path):
        print(f"Error: config.ini not found at {config_path}")
        sys.exit(1)
        
    config.read(config_path)

    if args.action == 'get_data' or args.action == 'all':
        run_get_bitcoin_data(config)
    
    if args.action == 'preprocess' or args.action == 'all':
        run_preprocess_data(config)
        
    if args.action == 'train' or args.action == 'all':
        run_train_model(config)
        
    if args.action == 'predict' or args.action == 'all':
        run_predict_realtime(config)

if __name__ == "__main__":
    main()
