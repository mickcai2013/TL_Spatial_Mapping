import argparse
import os
from config import var_in
parser = argparse.ArgumentParser()
parser.add_argument('--dir_data', type=str, default='/scratch/kf59/mc1486/SOCdata')
parser.add_argument('--train_file', type=str, default='scaled_backbone.csv')
parser.add_argument('--transfer_file', type=str, default='scaled_Edgeroi_NSW.csv')
parser.add_argument('--prediction_file', type=str, default='scaled_Edgeroi_prediction_covariates.csv', help='none: use transfer_file split; else predict this file')
BASE = os.getcwd()
parser.add_argument('--save_model', type=str, default=f'{BASE}/experiment/backbone.keras')

parser.add_argument('--lr1', type=float, default=0.001)
parser.add_argument('--lr2', type=float, default=0.0001)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--epsilon', type=float, default=1e-5)
parser.add_argument('--type', type=str, default='all', choices=['train','transfer','all'])
parser.add_argument('--seed', type=int, default=11)
parser.add_argument('--depths', type=int, default=3)
parser.add_argument('--epochs1', type=int, default=150)
parser.add_argument('--epochs2', type=int, default=30)
parser.add_argument('--patience', type=int, default=20)

parser.add_argument('--transfer_lr1', type=float, default=0.001)
parser.add_argument('--transfer_epochs1', type=int, default=200)
parser.add_argument('--transfer_patience', type=int, default=50)
parser.add_argument('--transfer_batch_size', type=int, default=128)
parser.add_argument('--transfer_freeze_layers', type=str, default='0:-3')
parser.add_argument('--transfer_region', type=str, default='edgeroi_nsw')
parser.add_argument('--transfer_runs', type=int, default=1)

args = parser.parse_args()
args.train_file = f"{args.dir_data}/{args.train_file}"
args.transfer_file = f"{args.dir_data}/{args.transfer_file}"
args.var_in = var_in